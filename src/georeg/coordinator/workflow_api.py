"""The mission workflow routes (:mod:`georeg.workflow`): define, pause, resume, stop and
delete workflows, see what each found and what became of it, and try a failed item again.

A user sees and changes their own workflows; an administrator, every one. Another user's
workflow is not found, so its id is not confirmed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, Final, Literal

from fastapi import FastAPI, HTTPException, Request, status

from georeg.audit import AuditLog
from georeg.watch import profile_inputs
from georeg.workflow import State, Workflow, WorkflowIn, WorkflowService, new_workflow

_STATES: Final[dict[str, State]] = {"pause": "paused", "resume": "active", "stop": "stopped"}
#: The counts of a workflow that has found nothing yet.
_NONE: Final = {"unseen": 0}


def mount_workflows(  # noqa: PLR0915 (the routes, a few statements each)
    app: FastAPI,
    service: WorkflowService,
    log: AuditLog,
    *,
    owner_of: Callable[[Request], str | None],
    actor: Callable[..., str],
    readable: Callable[..., None],
) -> None:
    """Add the routes. ``owner_of`` is the user whose workflows a request may touch (None:
    every one); ``actor`` names who acts; ``readable`` (request, stored paths...) refuses
    files in another user's job folder."""
    store = service.store

    def view(w: Workflow) -> dict[str, Any]:
        return {**w.view(), "counts": store.counts(w.id).get(w.id, _NONE)}

    def mine(request: Request, wid: str) -> Workflow:
        w, who = store.get(wid), owner_of(request)
        if w is None or (who is not None and w.owner != who):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no workflow {wid}")
        return w

    @app.get("/workflows")
    def workflows(request: Request) -> list[dict[str, Any]]:
        who = owner_of(request)
        counts = store.counts()
        return [{**w.view(), "counts": counts.get(w.id, _NONE)}
                for w in store.all() if who is None or w.owner == who]  # fmt: skip

    @app.post("/workflows", status_code=status.HTTP_201_CREATED)
    def add(spec: WorkflowIn, request: Request, by: str = "local") -> dict[str, Any]:
        """``by``: who owns it where there is no sign-in."""
        readable(request, spec.folder, *profile_inputs(spec.profile))
        try:
            if spec.folder is not None and not service.base(spec.folder).is_dir():
                raise ValueError(f"{spec.folder} is not a folder")
            who = actor(request, by)
            w = new_workflow(spec, who, service.wall())
            service.probe(w)
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        try:
            store.add(w)
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        log.record(who, "workflow.add", subject={"workflow": w.id},
                   detail={"name": spec.name, "mode": spec.mode, "folder": spec.folder,
                           "interval_s": spec.interval_s})  # fmt: skip
        return view(w)

    @app.post("/workflows/{wid}/seen", status_code=status.HTTP_204_NO_CONTENT)
    def seen(wid: str, request: Request) -> None:
        """The results so far were opened by their owner: they raise no more alerts. An
        administrator who looks in leaves them new."""
        w = mine(request, wid)
        if actor(request, w.owner) == w.owner:
            store.mark_seen(wid)

    @app.post("/workflows/{wid}/{action}")
    def act(
        wid: str, action: Literal["pause", "resume", "stop"], request: Request
    ) -> dict[str, Any]:
        def change(w: Workflow) -> Workflow:
            if w.state == "done":
                raise ValueError("the workflow has ended")
            return replace(w, state=_STATES[action])

        mine(request, wid)
        try:
            w = store.update(wid, change)
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        if w is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no workflow {wid}")
        log.record(actor(request), f"workflow.{action}", subject={"workflow": wid})
        return view(w)

    @app.delete("/workflows/{wid}", status_code=status.HTTP_204_NO_CONTENT)
    def remove(wid: str, request: Request) -> None:
        """Delete the workflow and its list of results; its jobs and files stay."""
        store.remove(mine(request, wid).id)
        log.record(actor(request), "workflow.delete", subject={"workflow": wid})

    @app.get("/workflows/{wid}/items")
    def items(wid: str, request: Request) -> list[dict[str, Any]]:
        return [i.view() for i in store.items(mine(request, wid).id)]

    @app.post("/workflows/{wid}/items/{iid}/retry")
    def retry(wid: str, iid: str, request: Request) -> dict[str, Any]:
        mine(request, wid)
        found = store.item(iid)
        if found is None or found.workflow_id != wid:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no item {iid}")
        try:
            again = service.retry(iid)
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        log.record(actor(request), "workflow.retry", subject={"workflow": wid, "item": iid})
        return (again or found).view()
