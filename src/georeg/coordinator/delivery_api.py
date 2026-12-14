"""The MCP client-mode routes (SRS 11.1): set up, change, test and remove targets, send a
job's results to one, and see each image's transfers.

A user sees and changes their own targets; an administrator sees and changes every one,
and alone may set a target for every user's jobs. Another user's target is not found, so
its id is not confirmed. The token is never shown: it comes back as hidden, and sending
the hidden value on a change keeps it, unless the address moves to another server.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Path, Request, status
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from georeg.audit import AuditLog
from georeg.coordinator.delivery import (
    HIDDEN,
    DeliveryError,
    DeliveryService,
    Target,
    TargetIn,
    new_target,
    seal_target,
    token_of,
)
from georeg.jobs.model import ImageState, JobStatus

TargetId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


class SendIn(BaseModel):
    """What to send: one image of the job, or (None) each one that has results."""

    model_config = ConfigDict(extra="forbid")

    job_id: Annotated[str, Field(pattern=r"^[0-9a-fA-F]{32}$")]
    unit: Annotated[str, Field(min_length=1, max_length=300)] | None = None


def _origin(url: str) -> tuple[str, str | None, int | None]:
    p = urlsplit(url)
    return p.scheme, p.hostname, p.port


def mount_delivery(  # noqa: PLR0915 (the routes, a few statements each)
    app: FastAPI,
    service: DeliveryService,
    log: AuditLog,
    *,
    owner_of: Callable[[Request], str | None],
    actor: Callable[[Request], str],
    mine: Callable[[Request, str], JobStatus],
) -> None:
    """Add the routes. ``owner_of`` is the user whose targets a request may touch (None: an
    administrator, or no sign-in: every target); ``actor`` names who acts; ``mine``
    (request, job id) is the job when the user may see it, else not found."""
    store = service.store

    def target(request: Request, tid: str) -> Target:
        t = store.target(tid)
        who = owner_of(request)
        if t is None or (who is not None and t.owner != who):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no target {tid}")
        return t

    def checked(spec: TargetIn, request: Request) -> None:
        if spec.scope == "all" and owner_of(request) is not None:
            why = "only an administrator sets a target for every user's jobs"
            raise HTTPException(status.HTTP_403_FORBIDDEN, why)
        try:
            service.check(str(spec.url))
        except DeliveryError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    def stored(fn: Callable[[], object]) -> None:
        try:
            fn()
        except ValueError as exc:  # a name taken, or the store full
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    def described(t: Target) -> dict[str, Any]:
        return {"name": t.name, "url": t.spec["url"], "tool": t.spec["tool"],
                "mode": t.spec["mode"], "scope": t.spec["scope"],
                "results": sorted(t.spec["results"])}  # fmt: skip

    @app.get("/mcp-targets")
    def targets(request: Request) -> dict[str, Any]:
        who = owner_of(request)
        shown = [t.view() for t in store.targets() if who is None or t.owner == who]
        return {"on": service.on, "targets": shown}

    @app.post("/mcp-targets", status_code=status.HTTP_201_CREATED)
    def add(spec: TargetIn, request: Request) -> dict[str, Any]:
        if spec.token is not None and spec.token.get_secret_value() == HIDDEN:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "enter the token")
        checked(spec, request)
        by = actor(request)
        t = new_target(spec, by, service.vault, service.wall())
        stored(lambda: store.add_target(t))
        log.record(by, "mcc.target.add", subject={"target": t.id}, detail=described(t))
        test = service.test(t)
        return {**target(request, t.id).view(), "test": test}

    @app.put("/mcp-targets/{tid}")
    def change(tid: TargetId, spec: TargetIn, request: Request) -> dict[str, Any]:
        old = target(request, tid)
        checked(spec, request)
        if spec.token is not None and spec.token.get_secret_value() == HIDDEN:
            if _origin(str(spec.url)) != _origin(old.spec["url"]):  # never to another server
                why = "the address moved to another server: enter the token"
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, why)
            kept = token_of(old, service.vault)
            spec = spec.model_copy(update={"token": None if kept is None else SecretStr(kept)})
        new = old.changed(seal_target(spec, service.vault, old.id), service.wall())
        stored(lambda: store.change_target(new))
        log.record(actor(request), "mcc.target.change", subject={"target": tid},
                   detail=described(new))  # fmt: skip
        return target(request, tid).view()

    @app.delete("/mcp-targets/{tid}", status_code=status.HTTP_204_NO_CONTENT)
    def remove(tid: TargetId, request: Request) -> None:
        t = target(request, tid)
        store.remove_target(tid)
        log.record(actor(request), "mcc.target.remove", subject={"target": tid},
                   detail=described(t))  # fmt: skip

    @app.post("/mcp-targets/{tid}/test")
    def test(tid: TargetId, request: Request) -> dict[str, Any]:
        return service.test(target(request, tid))

    @app.post("/mcp-targets/{tid}/send", status_code=status.HTTP_202_ACCEPTED)
    def send(tid: TargetId, body: SendIn, request: Request) -> dict[str, Any]:
        """Send a job's results now (on demand, FR-MCC-005); also sends again what failed."""
        t = target(request, tid)
        if not service.on:
            raise HTTPException(status.HTTP_409_CONFLICT, "MCP client mode is off")
        if not t.spec.get("enabled"):
            raise HTTPException(status.HTTP_409_CONFLICT, "the target is switched off")
        job = mine(request, body.job_id.lower())
        if not service.receives(t, job):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                "the target does not receive this user's jobs")  # fmt: skip
        done = [i.name for i in job.images if i.state is ImageState.SUCCEEDED]
        if body.unit is not None:
            if body.unit not in {i.name for i in job.images}:
                raise HTTPException(status.HTTP_404_NOT_FOUND, f"the job has no image {body.unit}")
            done = [body.unit]
        if not done:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                "the job has no finished image yet")  # fmt: skip
        by = actor(request)
        try:
            queued = [service.queue(t, job.job_id, unit, by).view() for unit in done]
        except DeliveryError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        log.record(by, "mcc.queue", subject={"job_id": job.job_id, "target": tid},
                   detail={"units": done[:50]})  # fmt: skip
        return {"deliveries": queued}

    @app.get("/jobs/{job_id}/deliveries")
    def deliveries(job_id: str, request: Request) -> dict[str, Any]:
        """Each image's transfers to each target (FR-MCC-006)."""
        job = mine(request, job_id.lower())
        names = {t.id: t.name for t in store.targets()}
        return {"deliveries": [{**d.view(), "target": names.get(d.target_id)}
                               for d in store.deliveries(job.job_id)]}  # fmt: skip


__all__ = ["SendIn", "mount_delivery"]
