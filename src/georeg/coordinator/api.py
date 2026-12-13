"""The coordinator's job API (FR-JOB-001, FR-JOB-006, FR-PRG-001 to 004; plan, Phase 2).

An HTTP front to one :class:`~georeg.jobs.orchestrator.Orchestrator`: submit a mission
(:mod:`georeg.jobs.mission`) or a bare job, list
jobs and read one, pause, resume or stop a job or one of its images, re-run and delete. The
API holds no state of its own; everything lives in the queue, so several coordinators can
serve one PostgreSQL queue.

Protection (decided by Lior, 12 Dec 2026): until AD sign-in arrives in Phase 3 the API has
no authentication and listens only on the machine itself (:func:`serve` refuses any other
address). The job's owner is therefore taken from the request as given. So that a web page
open in a browser on that machine cannot drive it either, a request must name a local host
(no DNS rebinding) and, if it comes from a page, a local origin (no cross-site requests).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Concatenate, Final, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi import Path as PathParam
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field
from rasterio.errors import RasterioError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from georeg.aoi_library import Aoi, AoiLibrary, MemoryAoiLibrary
from georeg.audit import MAX_READ, AuditLog, MemoryAuditLog, Outcome
from georeg.coordinator import chips, gcp_files, review
from georeg.coordinator.browse import list_folder
from georeg.coordinator.footprints import MAX_FOOTPRINTS, footprints
from georeg.coordinator.web import mount_web
from georeg.gcp import Use
from georeg.gcp_library import (
    AREA_PATTERN,
    MAX_ADD,
    Box,
    GcpLibrary,
    LibraryPoint,
    MemoryGcpLibrary,
)
from georeg.gcp_proposals import image_proposals, proposals_csv
from georeg.jobs.mission import (
    IMAGE_NAME_PATTERN,
    MAX_DEM_TILES,
    NAME_PATTERN,
    Mission,
    MissionModel,
)
from georeg.jobs.model import (
    MAX_IMAGES,
    MAX_OPTION,
    MAX_STAGES,
    ImageSpec,
    JobSpec,
    JobState,
    JobStatus,
    Question,
    Resource,
    StageSpec,
)
from georeg.jobs.orchestrator import JobStateError, Orchestrator, UnknownJobError
from georeg.jobs.storage import MAX_STORED, StorageError, StorageRoots, split
from georeg.qa import pdf
from georeg.settings import ChangedBy, MemorySettings, Settings, SettingsStore

#: Host names a request may carry (TrustedHostMiddleware compares them without the port).
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "[::1]")
_NAME = NAME_PATTERN
_Model = MissionModel
#: Who a request comes from until sign-in (Phase 3), when it names no one.
ANYONE: Final = "local"
#: How often the live job list (``/jobs/stream``) reads the queue, in seconds; how long one
#: stream lasts before the browser opens another (EventSource reconnects by itself); and
#: how long a quiet stream waits before a comment that keeps proxies from closing it.
STREAM_POLL_S = 1.0
STREAM_S = 300.0
STREAM_KEEPALIVE_S = 15.0
#: A folder holding this many of a mission's files is listed instead of looked up file by file.
_LIST_FROM = 8


# The request's shape and its names only: the job's rules and limits are the model's
# (georeg.jobs.model), checked when the spec is built. The list lengths are capped here too,
# so an oversized request is refused before it is turned into a spec.


class StageIn(_Model):
    kind: Annotated[str, Field(pattern=_NAME)]
    resource: Resource
    tasks: int = 1


class ImageIn(_Model):
    name: Annotated[str, Field(pattern=_NAME)]
    stages: Annotated[list[StageIn], Field(max_length=MAX_STAGES)]


class SettingsIn(_Model):
    settings: Settings
    by: ChangedBy = "local"


AreaPath = PathParam(pattern=AREA_PATTERN)


#: The id of a library point, a saved AOI or a question: 32 hex digits.
HexId = PathParam(pattern=r"^[0-9a-f]{32}$")
PointId = AoiId = QuestionId = HexId


class PointsIn(_Model):
    points: Annotated[list[LibraryPoint], Field(min_length=1, max_length=MAX_ADD)]
    by: ChangedBy = "local"


class AoiIn(_Model):
    aoi: Aoi
    by: ChangedBy = "local"


class AnswerIn(_Model):
    answer: Annotated[str, Field(min_length=1, max_length=MAX_OPTION)]
    by: ChangedBy = "local"


class GcpFileIn(_Model):
    rows: Annotated[list[gcp_files.GcpRow], Field(max_length=gcp_files.MAX_EDITOR_ROWS)]
    by: ChangedBy = "local"


StoredQuery = Annotated[str, Query(description="a file, as root:path", max_length=MAX_STORED)]
OptionalStored = Annotated[str | None, Query(max_length=MAX_STORED)]
DemQuery = Annotated[list[str], Query(max_length=MAX_DEM_TILES)]
TileZ = Annotated[int, PathParam(ge=0, le=review.MAX_ZOOM)]
TileXY = Annotated[int, PathParam(ge=0)]
#: Tiles are drawn from files a re-run may write again: a browser keeps them a short while.
_TILE_HEADERS: Final = {"cache-control": "private, max-age=300"}
Coord = Annotated[float, Query(ge=-1e7, le=1e7, allow_inf_nan=False)]
Lon = Annotated[float, Query(ge=-180, le=180, allow_inf_nan=False)]
Lat = Annotated[float, Query(ge=-90, le=90, allow_inf_nan=False)]
ChipSize = Annotated[int, Query(ge=chips.MIN_SIZE, le=chips.MAX_SIZE)]
ChipZoom = Annotated[float, Query(ge=chips.MIN_ZOOM, le=chips.MAX_ZOOM, allow_inf_nan=False)]


class JobIn(_Model):
    owner: Annotated[str, Field(pattern=_NAME)]
    images: Annotated[list[ImageIn], Field(max_length=MAX_IMAGES)]

    def spec(self) -> JobSpec:
        return JobSpec(self.owner, tuple(
            ImageSpec(i.name, tuple(StageSpec(s.kind, s.resource, s.tasks) for s in i.stages))
            for i in self.images))  # fmt: skip


def _question(q: Question) -> dict[str, Any]:
    a = q.ask
    return {"id": q.id, "job_id": q.job_id, "owner": q.owner, "image": q.image,
            "key": a.key, "text": a.text, "options": list(a.options),
            "suggestion": a.suggestion, "evidence": a.evidence, "free": a.free,
            "asked_at": q.asked_at,
            "state": q.state, "answer": q.answer, "answered_by": q.answered_by}  # fmt: skip


def _status(s: JobStatus) -> dict[str, Any]:
    # By hand: dataclasses.asdict deep-copies every value (1.5 ms against 0.4 ms on a full
    # queue's list, the most polled request).
    return {"job_id": s.job_id, "owner": s.owner, "state": s.state,
            "submitted_at": s.submitted_at, "position": s.position, "progress": s.progress,
            "images": [{"name": i.name, "state": i.state, "stage": i.stage,
                        "tasks_done": i.tasks_done, "tasks_total": i.tasks_total,
                        "progress": i.progress, "message": i.message} for i in s.images],
            "events": list(s.events)}  # fmt: skip


class _LocalOrigin:
    """Refuses a request sent by a page from another site (its Origin header). A plain
    ASGI layer: Starlette's decorator middleware costs about 1 ms on every request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            origin = Headers(scope=scope).get("origin")
            if origin is not None and urlsplit(origin).hostname not in LOCAL_HOSTS:
                response = JSONResponse({"detail": "cross-site requests are refused"}, 403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _dumps(value: object) -> str:
    # Serialized here rather than by FastAPI's encoder, which walks every value again
    # (coordinator.list_jobs: 57 to 64 requests/s on a full queue of 500 images).
    return json.dumps(value, separators=(",", ":"))


def _json(value: object) -> Response:
    return Response(_dumps(value), media_type="application/json")


class _JobFeed:
    """The job list, read from the queue once for every open screen (FR-PRG-002: pushed,
    not polled by each page). While at least one stream listens, one task reads the queue
    every :data:`STREAM_POLL_S` and wakes the streams when the list has changed; with none
    listening, nothing reads it. Lives on the server's event loop."""

    def __init__(self, orchestrator: Orchestrator) -> None:
        self.orchestrator = orchestrator
        self.event, self.body, self.version = "jobs", "[]", 0
        self.frame = ""  # the last list as one server-sent event, shared by the streams
        self.listeners = 0
        self._changed: asyncio.Condition | None = None
        self._task: asyncio.Task[None] | None = None

    def _read(self) -> tuple[str, str]:
        try:
            return "jobs", _dumps([_status(s) for s in self.orchestrator.jobs()])
        except Exception as exc:  # the screens say so, and the feed keeps trying
            return "unavailable", _dumps({"detail": f"the queue cannot be read: "
                                                    f"{type(exc).__name__}"})  # fmt: skip

    async def _poll(self, changed: asyncio.Condition) -> None:
        while self.listeners:
            event, body = await run_in_threadpool(self._read)
            if (event, body) != (self.event, self.body) or not self.version:
                async with changed:
                    self.event, self.body = event, body
                    self.frame = f"event: {event}\ndata: {body}\n\n"
                    self.version += 1
                    changed.notify_all()
            await asyncio.sleep(STREAM_POLL_S)
        self._task = None

    def _newer(self, seen: int) -> bool:
        return self.version > seen

    async def stream(self, request: Request) -> AsyncIterator[str]:
        """Server-sent events: the list now, then each change, until the stream's time
        is up or the page goes."""
        if self._changed is None:
            self._changed = asyncio.Condition()
        changed = self._changed
        self.listeners += 1
        if self._task is None or self._task.done():  # nobody listened, or it ended: old
            self.version = 0
            self._task = asyncio.create_task(self._poll(changed))
        seen, ends = 0, time.monotonic() + STREAM_S
        try:
            yield "retry: 2000\n\n"
            while time.monotonic() < ends and not await request.is_disconnected():
                async with changed:
                    with contextlib.suppress(TimeoutError):
                        wait = min(STREAM_KEEPALIVE_S, max(ends - time.monotonic(), 0))
                        await asyncio.wait_for(changed.wait_for(partial(self._newer, seen)), wait)
                    frame, now = self.frame, self.version
                if now > seen:
                    seen = now
                    yield frame
                else:
                    yield ": still here\n\n"
        finally:
            self.listeners -= 1


def missing_files(mission: Mission, roots: StorageRoots) -> list[str]:
    """What the mission names that this machine cannot find: unknown roots, missing input
    files, a missing output root. The coordinator sees the same shared storage as the
    workers, so a mistyped path is refused at submission, not found by a worker later.

    A folder holding many of the files is listed once rather than each file looked up: on
    a network share every look-up is a round trip."""
    problems: list[str] = []
    by_folder: dict[Path, list[tuple[str, Path]]] = defaultdict(list)
    for stored in mission.inputs():
        try:
            path = roots.resolve(stored)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        by_folder[path.parent].append((stored, path))
    for folder, files in by_folder.items():
        listed: set[str] = set()
        if len(files) >= _LIST_FROM:
            with contextlib.suppress(OSError), os.scandir(folder) as entries:
                listed = {e.name for e in entries if e.is_file()}
        # Not listed (a few files, or another case on a case-blind share): look it up.
        problems += [f"{stored}: no such file" for stored, path in files
                     if path.name not in listed and not path.is_file()]  # fmt: skip
    root = split(mission.output)[0]
    try:
        if not roots.folder(root).is_dir():
            problems.append(f"output root {root}: no such folder")
    except ValueError as exc:
        problems.append(str(exc))
    return problems


def _route(scope: Scope) -> str:
    """The route a request matched, as written (``jobs/{job_id}``, without the leading
    slash the log would take for a folder's), not the values it carried; for one that
    matched none (or never reached the router), its first part."""
    route = scope.get("route")
    if route is not None and isinstance(path := getattr(route, "path", None), str):
        return path.lstrip("/")
    first = str(scope.get("path", "")).lstrip("/").split("/", 1)[0][:40]
    return f"{first}/..." if first else ""


class _AuditRefusals:
    """Records every request the API refuses (4xx) or fails on (5xx): which route (not the
    values in it, which may be anything), and how.
    A plain ASGI layer, as :class:`_LocalOrigin`."""

    def __init__(self, app: ASGIApp, log: AuditLog) -> None:
        self.app, self.log = app, log

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        code = 500

        async def note(message: Message) -> None:
            nonlocal code
            if message["type"] == "http.response.start":
                code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, note)
        finally:
            # A web-app file that is missing (an old chunk after an update, a browser's
            # guess) or not built is no refusal of the API's.
            page = str(scope.get("path", "")).startswith("/app/") and code in (404, 503)
            if code >= 400 and not page:  # written off the event loop: the DB may be slow
                outcome: Outcome = "refused" if code < 500 else "failed"
                await run_in_threadpool(
                    self.log.record, ANYONE, f"request.{outcome}", outcome,
                    subject={"method": scope["method"], "route": _route(scope)},
                    detail={"status": code},
                    duration_ms=(time.perf_counter() - started) * 1e3,
                )  # fmt: skip


def create_app(  # noqa: PLR0915 (the routes, one statement or two each)
    orchestrator: Orchestrator,
    roots: StorageRoots | None = None,
    settings: SettingsStore | None = None,
    *,
    library: GcpLibrary | None = None,
    audit: AuditLog | None = None,
    basemaps: bool = True,
    aois: AoiLibrary | None = None,
) -> FastAPI:
    """The API over ``orchestrator``; missions are checked against ``roots``, this
    machine's storage roots, and take the system's ``settings`` where they set nothing;
    ``library`` keeps the GCPs of each area; ``audit`` records every change made through
    the API and every request it refuses; ``basemaps`` lets the map use online basemaps;
    ``aois`` keeps the saved AOIs."""
    roots = roots or StorageRoots()
    store: SettingsStore = settings or MemorySettings()
    gcps: GcpLibrary = library or MemoryGcpLibrary()
    log: AuditLog = audit or MemoryAuditLog()
    areas: AoiLibrary = aois or MemoryAoiLibrary()
    app = FastAPI(title="georeg coordinator", version="1", docs_url=None, redoc_url=None)
    app.add_middleware(_LocalOrigin)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL_HOSTS))
    app.add_middleware(_AuditRefusals, log=log)  # outermost: it sees the others' refusals

    @app.exception_handler(UnknownJobError)
    def _unknown(_: Request, exc: UnknownJobError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status.HTTP_404_NOT_FOUND)

    @app.exception_handler(JobStateError)
    def _conflict(_: Request, exc: JobStateError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status.HTTP_409_CONFLICT)

    # Routes are plain functions: FastAPI runs them in its thread pool, so a queue call
    # that waits on the database does not hold up the others.

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/jobs", status_code=status.HTTP_201_CREATED)
    def submit(job: JobIn) -> dict[str, str]:
        try:
            spec = job.spec()
        except ValueError as exc:  # the model's rules (limits, unique image names)
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        job_id = orchestrator.submit(spec)
        log.record(job.owner, "job.submit", subject={"job_id": job_id},
                   detail={"images": [i.name for i in job.images]})  # fmt: skip
        return {"job_id": job_id}

    @app.post("/missions", status_code=status.HTTP_201_CREATED)
    def submit_mission(mission: Mission) -> dict[str, str]:
        if problems := missing_files(mission, roots):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, problems[:50])
        try:
            spec = mission.with_settings(store.get()).job_spec()
        except ValueError as exc:  # the model's rules (limits)
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        job_id = orchestrator.submit(spec)
        log.record(mission.owner, "mission.submit", subject={"job_id": job_id},
                   detail={"images": [i.name for i in mission.images],
                           "adjustment": mission.adjustment,
                           "orthophoto": mission.ortho is not None,
                           "gcps": mission.gcps.mode if mission.gcps else None})  # fmt: skip
        return {"job_id": job_id}

    @app.get("/jobs")
    def jobs() -> Response:
        return _json([_status(s) for s in orchestrator.jobs()])

    feed = _JobFeed(orchestrator)

    @app.get("/jobs/stream")
    async def jobs_stream(request: Request) -> StreamingResponse:
        """The job list as server-sent events: now, then on every change."""
        return StreamingResponse(feed.stream(request), media_type="text/event-stream",
                                 headers={"cache-control": "no-store",
                                          "x-accel-buffering": "no"})  # fmt: skip

    @app.get("/jobs/{job_id}")
    def job(job_id: str) -> Response:
        return _json(_status(orchestrator.status(job_id)))

    @app.post("/jobs/{job_id}/{action}", status_code=status.HTTP_204_NO_CONTENT)
    def control(
        job_id: str,
        action: Literal["pause", "resume", "stop", "rerun"],
        image: Annotated[str | None, Query()] = None,
    ) -> None:
        if action == "rerun":
            if image is not None:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                    "a re-run applies to the whole job")  # fmt: skip
            orchestrator.rerun(job_id)
        else:
            getattr(orchestrator, action)(job_id, image)
        log.record(ANYONE, f"job.{action}", subject={"job_id": job_id, "image": image})

    # Ask, don't guess (FR-ASK-001 to 005): the "needs your input" inbox and its answers.
    # Each user sees the questions of their own jobs (FR-ASK-004): until sign-in (Phase 3)
    # the owner and who answers are taken from the request, as a job's owner is, and
    # anyone on this machine may answer; sign-in will tie both to the signed-in user.

    @app.get("/questions")
    def questions(
        owner: Annotated[str | None, Query(pattern=_NAME)] = None,
        job_id: Annotated[str | None, Query(max_length=64)] = None,
        include_closed: bool = False,
    ) -> Response:
        """Open questions, oldest first; with ``include_closed``, answered and withdrawn
        ones too."""
        found = orchestrator.questions(job_id, open_only=not include_closed)
        return _json([_question(q) for q in found if owner is None or q.owner == owner])

    @app.post("/jobs/{job_id}/questions/{question_id}", status_code=status.HTTP_204_NO_CONTENT)
    def answer(job_id: str, question_id: Annotated[str, QuestionId], body: AnswerIn) -> None:
        try:
            orchestrator.answer(job_id, question_id, body.answer, body.by)
        except ValueError as exc:  # not one of the options
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        log.record(body.by, "job.answer", subject={"job_id": job_id},
                   detail={"question": question_id})  # fmt: skip

    @app.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete(job_id: str) -> None:
        orchestrator.delete(job_id)
        log.record(ANYONE, "job.delete", subject={"job_id": job_id})

    # The settings screen (Phase 3): the values now and their defaults; a change, noted
    # with who made it (anyone on this machine until sign-in, then administrators only).

    @app.get("/settings")
    def settings_now() -> dict[str, Settings]:
        return {"settings": store.get(), "defaults": Settings()}

    @app.put("/settings")
    def change_settings(change: SettingsIn) -> dict[str, Settings]:
        old, new = store.get().model_dump(mode="json"), change.settings.model_dump(mode="json")
        store.put(change.settings, change.by)
        log.record(change.by, "settings.change",
                   detail={k: {"from": old.get(k), "to": v} for k, v in new.items()
                           if old.get(k) != v})  # fmt: skip
        return {"settings": change.settings, "defaults": Settings()}

    @app.get("/settings/history")
    def settings_history(limit: Annotated[int, Query(ge=1, le=1000)] = 100) -> Response:
        return _json([{"at": c.at, "by": c.by, "settings": c.settings.model_dump()}
                      for c in store.history(limit)])  # fmt: skip

    # The folder browser of the submission screen: the storage roots and their folders.

    @app.get("/storage")
    def storage_roots() -> dict[str, list[str]]:
        return {"roots": list(roots.names)}

    @app.get("/storage/{root}")
    def storage_folder(
        root: str, path: Annotated[str, Query(max_length=MAX_STORED)] = ""
    ) -> Response:
        try:
            return _json(list_folder(roots, root, path))
        except StorageError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        except OSError as exc:  # missing, or unreadable: the message would name the folder
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"no folder {root}:{path}") from exc  # fmt: skip

    @app.get("/footprints")
    def file_footprints(
        path: Annotated[list[str], Query(max_length=MAX_FOOTPRINTS)],
    ) -> Response:
        """Where each file (root:path) lies, for the map: its outline in WGS 84, or why it
        has none."""
        files: dict[str, Path] = {}
        for stored in path:
            try:
                files[stored] = roots.resolve(stored)
            except StorageError as exc:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        found = footprints(files)
        return _json({k: {"ring": v} if isinstance(v, list) else {"error": v}
                      for k, v in found.items()})  # fmt: skip

    # The point editor (FR-REV-002, FR-REV-003): views of an image and of the orthophoto
    # around a point, where an image sees a ground point, and the mission's GCP file.

    @app.get("/chips/image")
    def image_chip(path: StoredQuery, line: Coord, sample: Coord, size: ChipSize = 256,
                   zoom: ChipZoom = 1.0) -> Response:  # fmt: skip
        chip = _read_file(roots, path, chips.image_chip, line, sample, size, zoom)
        line0, sample0, z = chip.origin or (0.0, 0.0, zoom)
        return Response(chip.png, media_type="image/png",
                        headers={"X-Chip-Origin": f"{line0!r},{sample0!r},{z!r}"})  # fmt: skip

    @app.get("/chips/ortho")
    def ortho_chip(path: StoredQuery, lon: Lon, lat: Lat, size: ChipSize = 256,
                   zoom: ChipZoom = 1.0) -> Response:  # fmt: skip
        chip = _read_file(roots, path, chips.ortho_chip, lon, lat, size, zoom)
        corners = ";".join(f"{x!r},{y!r}" for x, y in chip.corners or ())
        return Response(chip.png, media_type="image/png", headers={"X-Chip-Corners": corners})

    @app.get("/locate")
    def locate(path: StoredQuery, lon: Lon, lat: Lat) -> dict[str, float]:
        line, sample = _read_file(roots, path, chips.locate, lon, lat)
        return {"line": line, "sample": sample}

    @app.get("/gcp-file")
    def gcp_file(path: StoredQuery) -> Response:
        return _json(_read_file(roots, path, gcp_files.load))

    @app.put("/gcp-file", status_code=status.HTTP_204_NO_CONTENT)
    def gcp_file_save(path: StoredQuery, body: GcpFileIn) -> None:
        try:
            target = roots.resolve(path)
            gcp_files.save(target, body.rows)
        except (StorageError, ValueError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        except OSError as exc:  # its message names this machine's folders
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"{path} cannot be written") from exc  # fmt: skip
        log.record(body.by, "gcp.file", subject={"path": path},
                   detail={"points": len(body.rows),
                           "off": sum(r.use is Use.OFF for r in body.rows)})  # fmt: skip

    @app.get("/qa")
    def qa_report(path: StoredQuery) -> Response:
        """An image's QA JSON from a run (``<image>_qa.json``): its grade and its GCPs'
        residuals and outlier flags, for the point editor."""
        return _json(_read_file(roots, path, _qa_summary))

    # The before/after review (FR-REV-002): a finished image through the supplier's RPC
    # and through the corrected one, over the orthophoto, as web-map tiles.

    @app.get("/jobs/{job_id}/review")
    def job_review(job_id: str, unit: Annotated[str, Query(max_length=300)]) -> Response:
        """What the review of one image (or ``<image>@<area>``) of the job shows."""
        try:
            mission = Mission.model_validate_json(orchestrator.payload(job_id))
        except ValueError as exc:  # a job submitted as tasks, not as a mission
            why = "the job is not a mission: it has nothing to review"
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, why) from exc
        try:
            image = mission.unit(unit).image
        except KeyError:
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"the job has no image {unit}") from None  # fmt: skip
        try:
            output = roots.resolve(mission.output)
            return _json(review.review(output, job_id, unit, roots.store, rpc=image.rpc))
        except (StorageError, ValueError, UnicodeDecodeError) as exc:
            # A StorageError's message can name this machine's folders.
            readable = isinstance(exc, ValueError) and not isinstance(exc, StorageError)
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"{unit}: {exc}" if readable
                                else f"{unit}'s results cannot be read") from exc  # fmt: skip
        except OSError as exc:  # its message names this machine's folders
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"{unit}'s results cannot be read") from exc  # fmt: skip

    @app.get("/jobs/{job_id}/report")
    def job_report(job_id: str, unit: Annotated[str, Query(max_length=300)]) -> Response:
        """One finished image's PDF report (FR-OUT-007): ``<image>_report.pdf`` beside its
        QA JSON, made now when the run did not make it or its QA JSON is newer."""
        try:
            mission = Mission.model_validate_json(orchestrator.payload(job_id))
        except ValueError as exc:
            why = "the job is not a mission: it has no report"
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, why) from exc
        try:
            found = mission.unit(unit)
        except KeyError:
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"the job has no image {unit}") from None  # fmt: skip
        try:
            qa = roots.resolve(mission.output) / job_id / unit / f"{unit}_qa.json"
            if not qa.is_file():
                raise ValueError("it has no results yet")
            path = pdf.report_path(qa)
            job = orchestrator.status(job_id)
            # Made again while the job still runs, so its log is the latest, and once more
            # if it was made before the log's end (the copy the run wrote); kept after.
            ended = job.state in {JobState.DONE, JobState.STOPPED}
            current = (ended and path.is_file()
                       and path.stat().st_mtime_ns >= qa.stat().st_mtime_ns)  # fmt: skip
            data = path.read_bytes() if current else b""
            if not current or pdf.logged(data) != len(job.events):
                path = pdf.write_report(qa, roots.resolve, supplier_rpc=found.image.rpc,
                                        area=None if found.area is None else found.area.geometry,
                                        events=job.events)  # fmt: skip
                data = path.read_bytes()
        except (StorageError, ValueError, KeyError, UnicodeDecodeError) as exc:
            readable = isinstance(exc, ValueError) and not isinstance(exc, StorageError)
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"{unit}: {exc}" if readable
                                else f"{unit}'s report cannot be made") from exc  # fmt: skip
        except OSError as exc:  # its message names this machine's folders
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"{unit}'s report cannot be made") from exc  # fmt: skip
        # A header is Latin-1: a name in another script goes in filename* (RFC 6266).
        name = path.name
        plain = name.encode("ascii", "replace").decode("ascii").replace('"', "_")
        disposition = f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(name)}"
        return Response(data, media_type="application/pdf",
                        headers={"content-disposition": disposition,
                                 "cache-control": "private, no-cache"})  # fmt: skip

    @app.get("/tiles/image/{z}/{x}/{y}.png")
    def image_tile(z: TileZ, x: TileXY, y: TileXY, *, image: StoredQuery, dem: DemQuery,
                   rpc: OptionalStored = None, geoid: OptionalStored = None,
                   whole: OptionalStored = None) -> Response:  # fmt: skip
        """A tile of ``image`` orthorectified through ``rpc`` (its own RPC if not given) over
        the DEM; ``whole``, the image a clip was cut from, sets its stretch."""
        if not dem:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "give the DEM tiles")
        files = {"rpc": rpc, "geoid": geoid, "whole": whole}
        found = {k: _file(roots, v) if v else None for k, v in files.items()}
        tiles = [_file(roots, d) for d in dem]
        png = _read_file(roots, image, review.image_tile, z, x, y, rpc=found["rpc"], dem=tiles,
                         geoid=found["geoid"], whole=found["whole"])  # fmt: skip
        return _tile(png)

    @app.get("/tiles/geo/{z}/{x}/{y}.png")
    def geo_tile(z: TileZ, x: TileXY, y: TileXY, path: StoredQuery) -> Response:
        """A tile of a georeferenced file: the orthophoto."""
        return _tile(_read_file(roots, path, review.geo_tile, z, x, y))

    # The AOI library (FR-AOI-013): areas of interest saved for anyone to pick again.

    @app.get("/aois")
    def aoi_list() -> Response:
        text = ",".join(k.json_text for k in areas.aois())
        return Response(f"[{text}]", media_type="application/json")

    @app.post("/aois", status_code=status.HTTP_201_CREATED)
    def aoi_add(body: AoiIn) -> dict[str, str]:
        try:
            aoi_id = areas.add(body.aoi, body.by)
        except ValueError as exc:  # the library is full
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        log.record(body.by, "aoi.add", subject={"aoi_id": aoi_id},
                   detail={"name": body.aoi.name, "polygons": len(body.aoi.polygons)})  # fmt: skip
        return {"id": aoi_id}

    @app.delete("/aois/{aoi_id}", status_code=status.HTTP_204_NO_CONTENT)
    def aoi_remove(aoi_id: Annotated[str, AoiId]) -> None:
        if not areas.remove(aoi_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no AOI {aoi_id}")
        log.record(ANYONE, "aoi.remove", subject={"aoi_id": aoi_id})

    # The GCP library: each area's points, kept for later images (Lior, 12 Dec).

    @app.get("/gcp-library")
    def gcp_areas() -> dict[str, int]:
        return gcps.areas()

    @app.get("/gcp-library/{area}")
    def gcp_points(
        area: Annotated[str, AreaPath],
        box: Annotated[str | None, Query(description="west,south,east,north")] = None,
    ) -> Response:
        kept = gcps.points(area, _box(box) if box else None)
        return _json([{"id": k.id, **k.point.model_dump(mode="json"), "added_at": k.added_at,
                       "added_by": k.added_by} for k in kept])  # fmt: skip

    @app.post("/gcp-library/{area}", status_code=status.HTTP_201_CREATED)
    def gcp_add(area: Annotated[str, AreaPath], body: PointsIn) -> dict[str, list[str]]:
        try:
            ids = gcps.add(area, body.points, body.by)
        except ValueError as exc:  # the area is full
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        names = [p.name for p in body.points][:100]
        log.record(body.by, "gcp.add", subject={"area": area},
                   detail={"points": len(ids), "names": names})  # fmt: skip
        return {"ids": ids}

    @app.get("/gcp-library/{area}/proposals")
    def gcp_proposals(
        area: Annotated[str, AreaPath],
        image: Annotated[str, Query(description="the image, as root:path", max_length=MAX_STORED)],
        csv_as: Annotated[
            str | None,
            Query(
                alias="csv",
                pattern=IMAGE_NAME_PATTERN,
                description="a GCP file for the mission's image of this name",
            ),
        ] = None,
        dem: Annotated[list[str] | None, Query(description="DEM tiles, as root:path")] = None,
        geoid: Annotated[str | None, Query(max_length=MAX_STORED)] = None,
    ) -> Response:
        response, found = _proposals(gcps, roots, area, image, csv_as=csv_as, dem=dem or [],
                                     geoid=geoid)  # fmt: skip
        log.record(ANYONE, "gcp.propose", subject={"area": area, "image": image.rsplit("/", 1)[-1]},
                   detail={"points": found, "as": "csv" if csv_as else "json"})  # fmt: skip
        return response

    @app.delete("/gcp-library/{area}/{point_id}", status_code=status.HTTP_204_NO_CONTENT)
    def gcp_remove(area: Annotated[str, AreaPath], point_id: Annotated[str, PointId]) -> None:
        if not gcps.remove(area, point_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no point {point_id} in {area}")
        log.record(ANYONE, "gcp.remove", subject={"area": area, "point_id": point_id})

    # The audit log (an administrator's screen after sign-in, Phase 3).

    @app.get("/audit")
    def audit_entries(
        limit: Annotated[int, Query(ge=1, le=MAX_READ)] = 100,
        action: Annotated[str | None, Query(max_length=100)] = None,
        since: Annotated[float | None, Query(description="seconds since the epoch")] = None,
    ) -> Response:
        return _json([e.as_json() for e in log.entries(limit, action, since)])

    @app.get("/audit/verify")
    def audit_verify() -> dict[str, object]:
        """Whether the log's hash chain is whole, and where it first breaks if not."""
        check = log.verify()
        log.record(ANYONE, "audit.verify", "ok" if check.intact else "failed",
                   detail={"entries": check.entries, "intact": check.intact,
                           "broken_at": check.broken_at,
                           "anchors": check.anchors})  # fmt: skip
        return dataclasses.asdict(check)

    mount_web(app, basemaps=basemaps)
    return app


def _tile(png: bytes | None) -> Response:
    """A tile; a clear one where the file has nothing to show (a map takes an empty answer
    as a failed tile and keeps drawing the coarser one under it)."""
    return Response(png or review.EMPTY_TILE, media_type="image/png", headers=_TILE_HEADERS)


def _file(roots: StorageRoots, stored: str) -> Path:
    """The file ``stored`` (root:path) names: 422 for a bad path, 404 for a missing file."""
    try:
        path = roots.resolve(stored)
    except StorageError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no file {stored}")
    return path


def _proposals(
    library: GcpLibrary, roots: StorageRoots, area: str, image: str, *,
    csv_as: str | None, dem: list[str], geoid: str | None,
) -> tuple[Response, int]:  # fmt: skip
    """The library points ``image`` (root:path) sees: JSON, or a GCP file for ``csv_as``;
    ``dem`` and ``geoid`` (root:path) give the heights the library lacks."""
    if len(dem) > MAX_DEM_TILES:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"at most {MAX_DEM_TILES} DEM tiles")  # fmt: skip
    path = _file(roots, image)
    tiles = [_file(roots, t) for t in dem]
    geoid_path = _file(roots, geoid) if geoid else None
    try:
        found = image_proposals(library, area, path, tiles, geoid_path)
    except ValueError as exc:  # no usable RPC, no DEM (messages name files, not folders)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"{image}: {exc}") from exc
    except (RasterioError, OSError) as exc:  # their messages carry this machine's folders
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"{image} or its DEM cannot be read") from exc  # fmt: skip
    if csv_as is not None:
        return Response(proposals_csv(found, csv_as), media_type="text/csv"), len(found)
    return _json([{"id": p.kept.id, **p.kept.point.model_dump(mode="json"), "line": p.line,
                   "sample": p.sample, "height_used": p.height, "own_height": p.own_height}
                  for p in found]), len(found)  # fmt: skip


def _read_file[**P, T](roots: StorageRoots, stored: str, read: Callable[Concatenate[Path, P], T],
                       *args: P.args, **kwargs: P.kwargs) -> T:  # fmt: skip
    """``read`` the file ``stored`` (root:path); its errors as 422s that name the file and
    never this machine's folders."""
    path = _file(roots, stored)
    name = stored.rsplit("/", 1)[-1]
    try:
        return read(path, *args, **kwargs)
    except ValueError as exc:  # messages name files, not folders
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except (RasterioError, OSError, UnicodeDecodeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"{name} cannot be read") from exc  # fmt: skip


def _qa_summary(path: Path) -> dict[str, object]:
    qa = review.load_qa(path)
    return {k: qa.get(k) for k in ("image", "grade", "reasons", "review", "gcps")}


def _box(text: str) -> Box:
    """``west,south,east,north`` in degrees."""
    try:
        w, s, e, n = (float(v) for v in text.split(","))
        if not (-180 <= w <= e <= 180 and -90 <= s <= n <= 90):
            raise ValueError
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            "box is west,south,east,north in degrees") from None  # fmt: skip
    return w, s, e, n


def check_local(host: str) -> None:
    """Refuse any address but the machine's own (the API has no sign-in until Phase 3):
    one of the host names a request may carry (:data:`LOCAL_HOSTS`), so that every request
    to the address it listens on is accepted."""
    if host not in LOCAL_HOSTS or host == "[::1]":
        raise ValueError(
            f"the job API has no sign-in until Phase 3, so it listens only on this machine "
            f"(127.0.0.1, ::1 or localhost), not on {host!r}"
        )


def serve(
    orchestrator: Orchestrator,
    host: str = "127.0.0.1",
    port: int = 8000,
    roots: StorageRoots | None = None,
    *,
    settings: SettingsStore | None = None,
    library: GcpLibrary | None = None,
    audit: AuditLog | None = None,
    basemaps: bool = True,
    aois: AoiLibrary | None = None,
) -> None:
    """Run the API until interrupted."""
    check_local(host)
    import uvicorn  # noqa: PLC0415 (only the server needs it)

    app = create_app(orchestrator, roots, settings, library=library, audit=audit,
                     basemaps=basemaps, aois=aois)  # fmt: skip
    uvicorn.run(app, host=host, port=port, log_level="info")
