"""The watch-folder routes (SRS 4.1): define, change, pause, resume, stop and delete watch
folders, see what each found, submit a waiting product, and read the owner's notices.

A user sees and changes their own folders; an administrator sees and changes every one.
Another user's folder is not found, so its id is not confirmed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from georeg.audit import AuditLog
from georeg.jobs.mission import MissionAoi
from georeg.watch import (
    WatchFolder,
    WatchFolderIn,
    WatchService,
    new_folder,
    notices,
    profile_inputs,
)


class SubmitIn(BaseModel):
    """A waiting product's submission: an area, or None for the whole image."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    aoi: MissionAoi | None = None


def mount_watch(  # noqa: PLR0915 (the routes, a few statements each)
    app: FastAPI,
    service: WatchService,
    log: AuditLog,
    *,
    owner_of: Callable[[Request], str | None],
    actor: Callable[[Request], str],
    readable: Callable[..., None],
) -> None:
    """Add the routes. ``owner_of`` is the user whose folders a request may touch (None: an
    administrator, or no sign-in: every folder); ``actor`` names who acts; ``readable``
    (request, stored paths...) refuses files in another user's job folder."""
    store = service.store

    def view(f: WatchFolder) -> dict[str, Any]:
        counts = Counter(p.state for p in store.products(f.id))
        return {**f.view(), "products": {"found": sum(counts.values()), **counts}}

    def mine(request: Request, fid: str) -> WatchFolder:
        f = store.folder(fid)
        who = owner_of(request)
        if f is None or (who is not None and f.owner != who):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no watch folder {fid}")
        return f

    def checked(spec: WatchFolderIn, request: Request) -> None:
        profile = profile_inputs(spec.profile) if spec.profile is not None else []
        readable(request, spec.folder, *profile)
        try:
            base = service.roots.resolve(spec.folder)
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        if not base.is_dir():
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"{spec.folder} is not a folder")  # fmt: skip

    @app.get("/watch-folders")
    def folders(request: Request) -> list[dict[str, Any]]:
        who = owner_of(request)
        return [view(f) for f in store.folders() if who is None or f.owner == who]

    @app.post("/watch-folders", status_code=status.HTTP_201_CREATED)
    def add(spec: WatchFolderIn, request: Request) -> dict[str, Any]:
        checked(spec, request)
        by = actor(request)
        f = new_folder(spec, by, service.wall())
        try:
            store.add_folder(f)
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        log.record(by, "watch.add", subject={"folder": f.id}, detail=_detail(spec))
        return view(f)

    @app.get("/watch-folders/{fid}")
    def one(fid: str, request: Request) -> dict[str, Any]:
        return view(mine(request, fid))

    @app.put("/watch-folders/{fid}")
    def change(fid: str, spec: WatchFolderIn, request: Request) -> dict[str, Any]:
        f = mine(request, fid)
        checked(spec, request)
        new = replace(f, spec=spec)
        try:
            if not store.change_folder(new):
                raise HTTPException(status.HTTP_404_NOT_FOUND, f"no watch folder {fid}")
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        if spec.folder != f.spec.folder:
            service.forget(fid)
        log.record(actor(request), "watch.change", subject={"folder": fid}, detail=_detail(spec))
        return view(new)

    @app.post("/watch-folders/{fid}/{action}")
    def act(
        fid: str, action: Literal["pause", "resume", "stop"], request: Request
    ) -> dict[str, Any]:
        f = mine(request, fid)
        state = {"pause": "paused", "resume": "watching", "stop": "stopped"}[action]
        new = replace(f, state=state)  # type: ignore[arg-type]
        store.change_folder(new)
        if action == "stop":
            service.forget(fid)
        log.record(actor(request), f"watch.{action}", subject={"folder": fid})
        return view(new)

    @app.delete("/watch-folders/{fid}", status_code=status.HTTP_204_NO_CONTENT)
    def remove(fid: str, request: Request) -> None:
        mine(request, fid)
        store.remove_folder(fid)
        service.forget(fid)
        log.record(actor(request), "watch.delete", subject={"folder": fid})

    @app.get("/watch-folders/{fid}/products")
    def products(fid: str, request: Request) -> list[dict[str, Any]]:
        return [p.view() for p in store.products(mine(request, fid).id)]

    @app.post("/watch-folders/{fid}/products/{pid}/submit")
    def submit(fid: str, pid: str, body: SubmitIn, request: Request) -> dict[str, Any]:
        f = mine(request, fid)
        p = store.product(pid)
        if p is None or p.folder_id != f.id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no product {pid}")
        if p.state not in {"ready", "failed"}:
            raise HTTPException(status.HTTP_409_CONFLICT, f"product {pid} is {p.state}")
        if f.spec.profile is None:
            raise HTTPException(status.HTTP_409_CONFLICT,
                                "give the folder a job profile before submitting")  # fmt: skip
        readable(request, p.path)
        try:
            done = service.send(f, p, aoi=body.aoi, by=actor(request))
        except ValueError as exc:  # submitted meanwhile
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        if done.state == "failed":
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, done.reason or "refused")
        return done.view()

    @app.get("/watch-notices")
    def owner_notices(request: Request) -> list[dict[str, Any]]:
        return [vars_of(n) for n in notices(store, owner_of(request))]


def _detail(spec: WatchFolderIn) -> dict[str, Any]:
    return {"name": spec.name, "folder": spec.folder, "mode": spec.mode}


def vars_of(n: object) -> dict[str, Any]:
    return {k: getattr(n, k) for k in n.__slots__}  # type: ignore[attr-defined]
