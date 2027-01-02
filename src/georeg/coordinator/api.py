"""The coordinator's job API (FR-JOB-001, FR-JOB-006, FR-PRG-001 to 004; plan, Phase 2).

An HTTP front to one :class:`~georeg.jobs.orchestrator.Orchestrator`: submit a mission
(:mod:`georeg.jobs.mission`) or a bare job, list
jobs and read one, pause, resume or stop a job or one of its images, re-run and delete. The
API holds no state of its own; everything lives in the queue, so several coordinators can
serve one PostgreSQL queue.

Protection. Without sign-in (decided by Lior, 12 Dec 2026) the API listens only on the
machine itself (:func:`serve` refuses any other address) and takes the job's owner from the
request as given. With sign-in (:class:`Access`; SRS NFR-SEC-001/002) every request but the
sign-in itself and the web app's files needs a session; the owner is the signed-in user;
users see and change only their own jobs, and others' jobs only as anonymous rows of the
queue (Lior, 13 Dec 2026); settings and the audit log are for administrators. Either way a
request must name a host the server answers to (no DNS rebinding) and, if it comes from a
page, an origin among them (no cross-site requests).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import ipaddress
import json
import os
import re
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Concatenate, Final, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi import Path as PathParam
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field, TypeAdapter
from rasterio.errors import RasterioError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from georeg.aoi_library import Aoi, AoiLibrary, MemoryAoiLibrary
from georeg.audit import MAX_READ, AuditLog, MemoryAuditLog, Outcome
from georeg.connectors.inside import Networks, local_or_in, networks
from georeg.connectors.library import ConnectionStore, MemoryConnectionStore
from georeg.connectors.online_heights import HeightsError, OnlineHeights
from georeg.connectors.vault import Vault
from georeg.coordinator import chips, gcp_files, review
from georeg.coordinator.accounts import LocalAccounts, mount_accounts
from georeg.coordinator.auth import COOKIE, MAX_S, LocalAdmin, Sessions, Throttle, User
from georeg.coordinator.browse import list_folder
from georeg.coordinator.connections import mount_connections, user_view
from georeg.coordinator.delivery import DeliveryService, DeliveryStore, MemoryDeliveryStore
from georeg.coordinator.delivery_api import mount_delivery
from georeg.coordinator.fetching import MissionFetcher
from georeg.coordinator.find_images import find_images, previews_among
from georeg.coordinator.footprints import MAX_FOOTPRINTS, footprints
from georeg.coordinator.height_source import fetch_heights, image_area, mount_height_source
from georeg.coordinator.image_search import DownloadsFolder, mount_image_search
from georeg.coordinator.leader import AlwaysLeads, Leader
from georeg.coordinator.mcp_jobs import JobSources, RefusedError
from georeg.coordinator.mcp_server import PATH as MCP_PATH
from georeg.coordinator.mcp_server import Sources, build_server, mount_mcp, mount_tokens
from georeg.coordinator.nodes_api import mount_nodes
from georeg.coordinator.references import (
    Bounds,
    OrthoRefusedError,
    References,
    images_bounds,
)
from georeg.coordinator.service_tiles import ServiceTiles, mount_service_tiles
from georeg.coordinator.tokens import McpToken, MemoryTokenStore, Tokens, TokenStore
from georeg.coordinator.watch_api import mount_watch
from georeg.coordinator.web import mount_web
from georeg.coordinator.worker_tokens import (
    MemoryWorkerTokenStore,
    WorkerTokens,
    mount_worker_tokens,
)
from georeg.coordinator.workflow_api import mount_workflows
from georeg.gcp import Use
from georeg.gcp_library import (
    AREA_PATTERN,
    MAX_ADD,
    Box,
    GcpLibrary,
    LibraryPoint,
    MemoryGcpLibrary,
)
from georeg.gcp_proposals import NeedsDemError, image_proposals, proposals_csv
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.mission import (
    IMAGE_NAME_PATTERN,
    MAX_DEM_TILES,
    MAX_MATCH_BATCHES,
    NAME_PATTERN,
    Ground,
    LicenceText,
    Mission,
    MissionModel,
    Unit,
)
from georeg.jobs.model import (
    IMAGE_ENDED,
    JOB_ACTIVE,
    MAX_IMAGES,
    MAX_OPTION,
    MAX_STAGES,
    ImageSpec,
    ImageState,
    JobFullError,
    JobSpec,
    JobState,
    JobStatus,
    Question,
    Resource,
    StageSpec,
)
from georeg.jobs.nodes import MemoryNodeStore, NodeStore
from georeg.jobs.orchestrator import JobStateError, Orchestrator, UnknownJobError
from georeg.jobs.storage import MAX_STORED, StorageError, StorageRoots, split
from georeg.own_folders import OwnFolders, PickBusyError, PickError, What
from georeg.qa import pdf
from georeg.settings import ChangedBy, MemorySettings, Settings, SettingsStore
from georeg.transforms import HeightShare, NoHeightsError, TransformError
from georeg.watch import MemoryWatchStore, WatchService, WatchStore
from georeg.workflow import MemoryWorkflowStore, WorkflowService, WorkflowStore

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


class LoginIn(_Model):
    name: Annotated[str, Field(min_length=1, max_length=256)]
    password: Annotated[str, Field(min_length=1, max_length=256)]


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


#: A job's folder under a mission's output (its id), and what splits a stored path.
_JOB_DIR: Final = re.compile(r"[0-9a-f]{32}", re.IGNORECASE)
_PARTS: Final = re.compile(r"[\\/:]")

StoredQuery = Annotated[str, Query(description="a file, as root:path", max_length=MAX_STORED)]
OptionalStored = Annotated[str | None, Query(max_length=MAX_STORED)]
DemQuery = Annotated[list[str], Query(max_length=MAX_DEM_TILES)]
#: Tiles are drawn from files a re-run may write again: a browser keeps them a short while.
_TILE_HEADERS: Final = {"cache-control": "private, max-age=300"}
Coord = Annotated[float, Query(ge=-1e7, le=1e7, allow_inf_nan=False)]
Lon = Annotated[float, Query(ge=-180, le=180, allow_inf_nan=False)]
Lat = Annotated[float, Query(ge=-90, le=90, allow_inf_nan=False)]
ChipSize = Annotated[int, Query(ge=chips.MIN_SIZE, le=chips.MAX_SIZE)]
ChipZoom = Annotated[float, Query(ge=chips.MIN_ZOOM, le=chips.MAX_ZOOM, allow_inf_nan=False)]


class PickIn(_Model):
    what: What
    start: Annotated[str, Field(max_length=MAX_STORED)] | None = None  # root: or root:a/b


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


@functools.lru_cache(maxsize=4096)
def _stand_in(job_id: str) -> str:
    """Another user's job id as the queue shows it: the same each time, not the real one."""
    return "other-" + hashlib.sha256(job_id.encode()).hexdigest()[:16]


def _anonymous(s: JobStatus) -> dict[str, Any]:
    """Another user's job as the queue shows it to a user (Lior, 13 Dec 2026): its place,
    state and progress, no owner, files or log. Its id is a stand-in, the same each time."""
    return {"job_id": _stand_in(s.job_id), "owner": None, "anonymous": True, "state": s.state,
            "submitted_at": s.submitted_at, "position": s.position, "progress": s.progress,
            "images": [{"name": f"{k + 1}", "state": i.state, "stage": i.stage,
                        "tasks_done": i.tasks_done, "tasks_total": i.tasks_total,
                        "progress": i.progress, "message": ""}
                       for k, i in enumerate(s.images)],
            "events": []}  # fmt: skip


def _status(s: JobStatus) -> dict[str, Any]:
    # By hand: dataclasses.asdict deep-copies every value (1.5 ms against 0.4 ms on a full
    # queue's list, the most polled request).
    return {"job_id": s.job_id, "owner": s.owner, "state": s.state,
            "submitted_at": s.submitted_at, "position": s.position, "progress": s.progress,
            "images": [{"name": i.name, "state": i.state, "stage": i.stage,
                        "tasks_done": i.tasks_done, "tasks_total": i.tasks_total,
                        "progress": i.progress, "message": i.message} for i in s.images],
            "events": list(s.events), "paused": s.paused}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Access:
    """Sign-in: ``sign_in`` checks a name and password, ``sessions`` keeps who is signed in,
    ``hosts`` are the names the server is reached by besides this machine's (the site's
    NGINX), ``secure`` marks the cookie HTTPS-only (off only for a test on this machine),
    ``by_address`` accepts requests to any IP address of this server (it has TLS itself, and
    its addresses may change while it runs),
    ``proxies`` the addresses or networks of the NGINX servers in front of it: when given,
    a connection from any other machine is refused, so nobody goes round the proxy.
    ``accounts`` are georeg's own user accounts, with their ``local_admin``, when users are
    kept here and not in a company directory."""

    sign_in: Callable[[str, str], User | None]
    sessions: Sessions
    hosts: tuple[str, ...] = ()
    secure: bool = True
    proxies: tuple[str, ...] = ()
    by_address: bool = False
    throttle: Throttle = dataclasses.field(default_factory=Throttle)
    accounts: LocalAccounts | None = None
    local_admin: LocalAdmin = dataclasses.field(default_factory=lambda: LocalAdmin(None))


class _FromProxies:
    """Refuses a connection from neither this machine nor one of ``proxies`` (addresses or
    networks, as ``10.0.0.5`` or ``10.0.0.0/24``). A plain ASGI layer, as
    :class:`_LocalOrigin`."""

    def __init__(self, app: ASGIApp, proxies: tuple[str, ...]) -> None:
        self.app = app
        self.networks = networks(proxies)

    def allowed(self, client: str) -> bool:
        return local_or_in(client, self.networks)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in {"http", "websocket"}:
            client = scope.get("client")
            if client is None or not self.allowed(client[0]):
                response = JSONResponse({"detail": "reach georeg through its proxy"}, 403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


#: What answers without a session: the sign-in, the web app's files and what they need.
#: Whole paths, so that a route added later (say /messages) is not open by its prefix;
#: the web app's files are the one open folder.
_OPEN: Final = frozenset({"/health", "/login", "/logout", "/me", "/web-config", "/favicon.ico"})
_OPEN_FOLDER: Final = "/app/"
#: Also without a session, but read as data: / (it redirects to the web app) and /mcp,
#: which checks its own (bearer) tokens.
_SELF_GUARDED: Final = frozenset({"", MCP_PATH})


def _open(path: str) -> bool:
    """Whether ``path`` answers without a session."""
    return path.rstrip("/") in _OPEN or path.startswith(_OPEN_FOLDER)


class _SignedIn:
    """Refuses a request without an open session (401), and puts the session's user in the
    request's state. A plain ASGI layer, as :class:`_LocalOrigin`."""

    def __init__(self, app: ASGIApp, sessions: Sessions) -> None:
        self.app = app
        self.sessions = sessions

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path: str = scope["path"]
            cookies = Request(scope).cookies
            # the live job list's reconnects are not the user at work: no idle reset
            user = self.sessions.user(cookies.get(COOKIE), touch=path != "/jobs/stream")
            scope.setdefault("state", {})["user"] = user
            if user is None and not _open(path) and path.rstrip("/") not in _SELF_GUARDED:
                response = JSONResponse({"detail": "sign in first"}, 401)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _is_address(host: str | None) -> bool:
    if not host or not host[0].isdigit():  # most are names: no exception for each request
        return False
    try:
        return bool(ipaddress.IPv4Address(host))
    except ValueError:
        return False


def _asked_host(scope: Scope) -> str:
    """The Host header, without the port."""
    return Headers(scope=scope).get("host", "").split(":")[0]


class _KnownHost(TrustedHostMiddleware):
    """Starlette's check of the Host header, which also takes an IPv4 address: no other
    site's name can be pointed at this server by one, which is what the check is for."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        known = scope["type"] == "http" and _is_address(_asked_host(scope))
        layer = self.app if known else super().__call__
        await layer(scope, receive, send)


class _LocalOrigin:
    """Refuses a request sent by a page from another site (its Origin header). A plain
    ASGI layer: Starlette's decorator middleware costs about 1 ms on every request."""

    def __init__(self, app: ASGIApp, hosts: tuple[str, ...] = LOCAL_HOSTS, *,
                 by_address: bool = False) -> None:  # fmt: skip
        self.app = app
        self.hosts = hosts
        self.by_address = by_address

    def _ours(self, site: str | None, scope: Scope) -> bool:
        return site in self.hosts or (
            self.by_address and site == _asked_host(scope) and _is_address(site))  # fmt: skip

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            origin = Headers(scope=scope).get("origin")
            if origin is not None and not self._ours(urlsplit(origin).hostname, scope):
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
        self.statuses: list[JobStatus] = []  # the list the body was made from
        self._changed: asyncio.Condition | None = None
        self._task: asyncio.Task[None] | None = None
        self._views: dict[str, tuple[int, str]] = {}  # per user: (version, frame)

    def _read(self) -> tuple[str, str, list[JobStatus] | None]:
        try:
            found = self.orchestrator.jobs()
            return "jobs", _dumps([_status(s) for s in found]), found
        except Exception as exc:  # the screens say so, and the feed keeps trying
            return "unavailable", _dumps({"detail": f"the queue cannot be read: "
                                                    f"{type(exc).__name__}"}), None  # fmt: skip

    async def _poll(self, changed: asyncio.Condition) -> None:
        while self.listeners:
            event, body, found = await run_in_threadpool(self._read)
            if (event, body) != (self.event, self.body) or not self.version:
                async with changed:
                    self.event, self.body = event, body
                    if found is not None:
                        self.statuses = found
                    self._views.clear()
                    self.frame = f"event: {event}\ndata: {body}\n\n"
                    self.version += 1
                    changed.notify_all()
            await asyncio.sleep(STREAM_POLL_S)
        self._task = None

    def _newer(self, seen: int) -> bool:
        return self.version > seen

    def _view(self, key: str, view: Callable[[list[JobStatus]], str]) -> str:
        """The list as ``key``'s listeners see it, made once per change for all of them."""
        made = self._views.get(key)
        if made is None or made[0] != self.version:
            made = self.version, f"event: jobs\ndata: {view(self.statuses)}\n\n"
            self._views[key] = made
        return made[1]

    async def stream(
        self,
        request: Request,
        view: tuple[str, Callable[[list[JobStatus]], str]] | None = None,
        alive: Callable[[], bool] | None = None,
    ) -> AsyncIterator[str]:
        """Server-sent events: the list now, then each change, until the stream's time
        is up, the page goes or (``alive``) its session ends. ``view``: who listens and
        the list as they may see it; without, the list as it is."""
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
                if alive is not None and not alive():
                    return  # signed out or timed out: no more of their list
                async with changed:
                    with contextlib.suppress(TimeoutError):
                        wait = min(STREAM_KEEPALIVE_S, max(ends - time.monotonic(), 0))
                        await asyncio.wait_for(changed.wait_for(partial(self._newer, seen)), wait)
                    frame, now = self.frame, self.version
                    if view is not None and self.event == "jobs" and now > seen:
                        frame = self._view(*view)
                if now > seen:
                    seen = now
                    yield frame
                else:
                    yield ": still here\n\n"
        finally:
            self.listeners -= 1


class MissionRefusedError(ValueError):
    """A mission that is not queued: its missing files, or the rule it breaks."""

    def __init__(self, detail: str | list[str]) -> None:
        super().__init__(detail if isinstance(detail, str) else "\n".join(detail))
        self.detail = detail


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


@dataclass(frozen=True, slots=True)
class Restricted:
    """The restricted security mode (NFR-SEC-005): ``marking`` on every output and page,
    every data read in the audit log, and map services only on the ``site`` networks (no
    outbound connections)."""

    marking: str
    site: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        TypeAdapter(LicenceText).validate_python(self.marking)  # one line of text
        self.networks()  # ValueError names a wrong network

    def networks(self) -> Networks:
        return networks(self.site)


class _AuditReads:
    """Restricted mode: records every request that reads data and succeeds (a full audit
    trail of data access): who, the route, and the path and query it asked for. The web
    app's own files and the sign-in routes are not data; MCP calls are each audited by
    the MCP server. A plain ASGI layer, as :class:`_AuditRefusals`."""

    def __init__(self, app: ASGIApp, log: AuditLog) -> None:
        self.app, self.log = app, log

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return
        code = 500

        async def note(message: Message) -> None:
            nonlocal code
            if message["type"] == "http.response.start":
                code = message["status"]
            await send(message)

        await self.app(scope, receive, note)
        path = str(scope.get("path", ""))
        if code >= 400 or path == "/" or _open(path):  # not data
            return
        user = (scope.get("state") or {}).get("user")
        query = bytes(scope.get("query_string", b"")).decode("latin-1")[:2000]
        await run_in_threadpool(
            self.log.record, ANYONE if user is None else user.name, "data.read",
            subject={"route": _route(scope)}, detail={"path": path[:1000], "query": query},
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
    access: Access | None = None,
    connections: tuple[ConnectionStore, Vault] | None = None,
    watch: WatchStore | None = None,
    workflows: WorkflowStore | None = None,
    tokens: TokenStore | None = None,
    heights: HeightShare | None = None,
    mcp_allow: tuple[str, ...] = (),
    deliveries: DeliveryStore | None = None,
    mcc_allow: tuple[str, ...] = (),
    reference_cache: str | None = None,
    restricted: Restricted | None = None,
    downloads: DownloadsFolder | None = None,
    worker_tokens: WorkerTokens | None = None,
    nodes: NodeStore | None = None,
    match_batches: int = 1,
    own_folders: OwnFolders | None = None,
) -> FastAPI:
    """The API over ``orchestrator``; missions are checked against ``roots``, this
    machine's storage roots, and take the system's ``settings`` where they set nothing;
    ``library`` keeps the GCPs of each area; ``audit`` records every change made through
    the API and every request it refuses; ``basemaps`` lets the map use online basemaps;
    ``aois`` keeps the saved AOIs; ``access``, sign-in (None: this machine only, no
    sign-in); ``connections``, the saved map-service connections and the vault that
    seals their secrets (None: in memory); ``watch``, the watch folders (None: in memory),
    scanned by ``app.state.watch`` once it is started (:func:`serve` starts it);
    ``workflows``, the mission workflows (None: in memory), run by ``app.state.workflows``
    once it is started;
    ``tokens``, agents' MCP tokens (None: in memory); ``heights``, the height share the
    MCP point transforms read the terrain from (None: heights only from the caller);
    ``mcp_allow``, the networks agents may reach ``/mcp`` from (this machine always);
    ``deliveries``, the MCP client mode's targets and transfers (None: in memory), sent by
    ``app.state.delivery`` once it is started, to targets on the ``mcc_allow`` networks
    only (none: client mode off); ``reference_cache``, the stored folder that orthophotos
    fetched from saved connections go in (None: missions cannot name a connection);
    ``restricted``, the restricted security mode (None: the standard mode); ``downloads``,
    where held products found by image search are downloaded (None: search only);
    ``worker_tokens``, the worker machines' tokens for the queue's gRPC service (None: in
    memory), at ``app.state.worker_tokens``; ``nodes``, the worker machines' latest
    reports (None: in memory), at ``app.state.nodes``; ``match_batches``, the tile
    batches each image's matching is split into, for workers to share (1: none);
    ``own_folders``, on one person's own PC, adds storage roots picked on its screen (None:
    the storage roots are as given)."""
    if own_folders is not None and access is not None:
        raise ValueError("folders are picked on one person's own PC, not on a server with "
                         "sign-in")  # fmt: skip
    if not 1 <= match_batches <= MAX_MATCH_BATCHES:
        raise ValueError(f"match_batches: from 1 to {MAX_MATCH_BATCHES}")
    roots = roots or StorageRoots()
    store: SettingsStore = settings or MemorySettings()
    gcps: GcpLibrary = library or MemoryGcpLibrary()
    log: AuditLog = audit or MemoryAuditLog()
    areas: AoiLibrary = aois or MemoryAoiLibrary()
    app = FastAPI(title="georeg coordinator", version="1", docs_url=None, redoc_url=None)
    hosts = LOCAL_HOSTS + (access.hosts if access else ())
    if access is not None:
        app.add_middleware(_SignedIn, sessions=access.sessions)
    by_address = access is not None and access.by_address
    app.add_middleware(_LocalOrigin, hosts=hosts, by_address=by_address)
    app.add_middleware(_KnownHost if by_address else TrustedHostMiddleware,
                       allowed_hosts=list(hosts))  # fmt: skip
    if access is not None and access.proxies:
        app.add_middleware(_FromProxies, proxies=access.proxies)
    if restricted is not None:  # outside the sign-in, which names the user
        app.add_middleware(_AuditReads, log=log)
    app.add_middleware(_AuditRefusals, log=log)  # outermost: it sees the others' refusals

    @app.exception_handler(UnknownJobError)
    def _unknown(_: Request, exc: UnknownJobError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status.HTTP_404_NOT_FOUND)

    @app.exception_handler(JobStateError)
    def _conflict(_: Request, exc: JobStateError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status.HTTP_409_CONFLICT)

    # Routes are plain functions: FastAPI runs them in its thread pool, so a queue call
    # that waits on the database does not hold up the others.

    app.state.leader = AlwaysLeads(lambda: None, lambda: None)  # serve() names the real one

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        """Up; and whether this coordinator leads the site's background work, or stands
        by to take it over (Phase 5)."""
        return {"status": "ok", "role": "leader" if request.app.state.leader.leading else "standby"}

    # Sign-in (NFR-SEC-001). Without it every request is the machine's own user.

    def user_of(request: Request) -> User | None:
        user: User | None = getattr(request.state, "user", None)
        return user

    def actor(request: Request, given: str = ANYONE) -> str:
        """Who the audit log names: the signed-in user, else what the request says."""
        user = user_of(request)
        return given if user is None else user.name

    def sees_all(user: User | None) -> bool:
        """Whether every job is theirs to see and change: an administrator, or anyone
        without sign-in."""
        return access is None or (user is not None and user.admin)

    def admin_only(request: Request) -> None:
        if not sees_all(user_of(request)):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "for administrators only")

    def mine(request: Request, job_id: str) -> JobStatus:
        """The job, when the user may see it: their own, or any for an administrator. Not
        found otherwise, so that another user's job ids are not confirmed."""
        found = orchestrator.status(job_id)
        user = user_of(request)
        if not sees_all(user) and (user is None or found.owner != user.name):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no job {job_id}")
        return found

    owners: dict[str, str] = {}  # job id: its owner, which never changes

    def readable(request: Request, *stored: str | None) -> None:
        """Refuse a file in another user's job folder (``<output>/<job id>/``) as not found:
        a user opens only their own results (Lior, 14 Dec 2026). Input data stays open to
        everyone, and so does a folder whose job is gone."""
        user = user_of(request)
        if sees_all(user):
            return
        if (path := foreign(None if user is None else user.name, *stored)) is not None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no file {path}")

    def foreign(name: str | None, *stored: str | None) -> str | None:
        """The first of ``stored`` in a job folder that is not ``name``'s, or None."""
        for path in stored:
            for part in _PARTS.split(path or ""):
                if not _JOB_DIR.fullmatch(part):
                    continue
                job_id = part.lower()
                owner = owners.get(job_id)
                if owner is None:
                    try:
                        owner = owners[job_id] = orchestrator.status(job_id).owner
                    except UnknownJobError:
                        continue
                if name is None or owner != name:
                    return path
        return None

    def visible(user: User | None, statuses: list[JobStatus]) -> str:
        if sees_all(user):
            return _dumps([_status(s) for s in statuses])
        name = None if user is None else user.name
        return _dumps([_status(s) if s.owner == name else _anonymous(s) for s in statuses])

    @app.get("/me")
    def me(request: Request) -> dict[str, object]:
        """Whether sign-in is on, with georeg's own accounts or not, and who is signed in."""
        user = user_of(request)
        return {"sign_in": access is not None,
                "accounts": access is not None and access.accounts is not None,
                "user": None if user is None else {"name": user.name, "display": user.display,
                                                   "admin": user.admin}}  # fmt: skip

    @app.post("/login")
    def login(body: LoginIn, request: Request, response: Response) -> dict[str, object]:
        if access is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "sign-in is not on")
        throttle = access.throttle
        if throttle.blocked(body.name):
            log.record(body.name, "auth.signin", "refused", detail={"why": "too many failures"})
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                "too many failed sign-ins: try again in 15 minutes")  # fmt: skip
        if not throttle.checks.acquire(timeout=10):
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "busy: try again")
        ended = access.sessions.ended(body.name.lower())
        try:
            user = access.sign_in(body.name, body.password)
        finally:
            throttle.checks.release()
        token = None if user is None else access.sessions.open(user, ended)
        # The name tried is logged, never the password; a failure says nothing more.
        log.record(body.name if user is None else user.name, "auth.signin",
                   "ok" if token is not None else "refused")  # fmt: skip
        if user is None or token is None:
            throttle.failed(body.name)
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong name or password")
        throttle.passed(body.name)
        access.sessions.close(request.cookies.get(COOKIE))  # a new session, never the old
        response.set_cookie(COOKIE, token, httponly=True,
                            secure=access.secure, samesite="strict", path="/",
                            max_age=MAX_S)  # fmt: skip
        return {"name": user.name, "display": user.display, "admin": user.admin}

    @app.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
    def logout(request: Request, response: Response) -> None:
        if access is not None:
            user = user_of(request)
            access.sessions.close(request.cookies.get(COOKIE))
            if user is not None:
                log.record(user.name, "auth.signout")
        response.delete_cookie(COOKIE, path="/")

    @app.post("/jobs", status_code=status.HTTP_201_CREATED)
    def submit(job: JobIn, request: Request) -> dict[str, str]:
        job = job.model_copy(update={"owner": actor(request, job.owner)})
        try:
            spec = job.spec()
        except ValueError as exc:  # the model's rules (limits, unique image names)
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        job_id = orchestrator.submit(spec)
        log.record(job.owner, "job.submit", subject={"job_id": job_id},
                   detail={"images": [i.name for i in job.images]})  # fmt: skip
        return {"job_id": job_id}

    share = heights or HeightShare(None, roots, None)
    links, vault = connections or (MemoryConnectionStore(), Vault.ephemeral())
    site = None if restricted is None else restricted.networks()  # map services: only there

    def past_folders() -> set[str]:
        """The folders for fetched orthophotos chosen in the app until now."""
        kept = (c.settings.reference_folder for c in store.history(1000))
        return {f for f in kept if f is not None}

    refs = References(links, vault, roots, reference_cache, site=site, past=past_folders,
                      chosen=lambda: store.get().reference_folder,
                      basemaps=basemaps and restricted is None,
                      own_jobs_only=isinstance(orchestrator, MemoryOrchestrator))  # fmt: skip
    online = OnlineHeights(roots, lambda: refs.folder)

    def online_heights_on() -> bool:
        return site is None and store.get().height_source is not None

    def with_heights(mission: Mission, bounds: Callable[[], Bounds]) -> Mission:
        """``mission`` with DEM tiles and their geoid from the height share over its
        images (``bounds``), when it names none (FR-DEM: the share is the site's
        terrain); or as it is when they come from the online source, which its job asks
        first (:mod:`georeg.coordinator.fetching`)."""
        if mission.dem:
            return mission
        if mission.geoid is not None:
            raise MissionRefusedError("a geoid is named without DEM tiles: name both, or "
                                      "neither to take them from the height share")  # fmt: skip
        if (found := share_heights(bounds)) is None:
            online.plan([image_area(i.path, i.rpc, roots) for i in mission.images])
            return mission
        tiles, geoid = found
        if len(tiles) > MAX_DEM_TILES:
            raise MissionRefusedError(f"the height share has {len(tiles)} tiles over the "
                                      f"images, more than a mission takes ({MAX_DEM_TILES}): "
                                      "name the DEM tiles")  # fmt: skip
        return mission.model_copy(update={"dem": tiles, "geoid": geoid})

    def share_heights(bounds: Callable[[], Bounds]) -> tuple[tuple[str, ...], str | None] | None:
        """The height share's DEM tiles and geoid over ``bounds``; None when an
        administrator turned the online heights on and there is no share, or none of it is
        there (a share that covers a part is never bypassed). MissionRefusedError when
        neither has them."""
        use_online = online_heights_on()
        if not share.terrain and use_online:
            return None
        try:
            return share.mission_dem(bounds())
        except NoHeightsError as exc:
            if use_online:
                return None
            raise MissionRefusedError(str(exc)) from None
        except TransformError as exc:
            raise MissionRefusedError(str(exc)) from None

    def site_heights(
        owner: str, images: Sequence[tuple[str, str | None]], bounds: Callable[[], Bounds]
    ) -> tuple[tuple[str, ...], str | None]:
        """The DEM tiles and geoid over ``images`` (each its stored path and its RPC's, if
        apart) that no user named: the height share's over ``bounds``, or the online ones,
        fetched now. MissionRefusedError when neither has them."""
        if (found := share_heights(bounds)) is not None:
            return found
        try:
            got = fetch_heights(online, roots, log, owner, images)
        except HeightsError as exc:
            raise MissionRefusedError(str(exc)) from None
        return got.tiles, got.geoid

    app.state.fetcher = MissionFetcher(orchestrator, roots, refs, online, log,
                                       heights_on=online_heights_on)  # fmt: skip

    def queue_mission(
        mission: Mission, job_id: str | None = None, *, grows: bool = False, join: bool = False
    ) -> str:
        """Check ``mission``'s files and limits, queue it and log it; returns its job id
        (``job_id``, if given). What it needs from a map service or the online heights is
        checked here as far as it can be without them, and downloaded by its job.
        ``grows``: more images will join its job. ``join``: its images join the job
        ``job_id``; UnknownJobError when there is none, JobFullError when it holds no more."""
        images_in = tuple(i if i.ground is None else i.model_copy(update={"ground": None})
                          for i in mission.images)  # fmt: skip
        mission = mission.model_copy(update={"marking": restricted and restricted.marking,
                                             "match_batches": match_batches,
                                             "images": images_in})  # fmt: skip
        own_heights = not mission.dem
        if not mission.dem or mission.ortho_connection:  # the images are read for them:
            images = mission.model_copy(update={"dem": (), "geoid": None, "ortho": None,
                                                "gcps": None})  # fmt: skip
            if problems := missing_files(images, roots):  # a missing image, said so first
                raise MissionRefusedError(problems[:50])

        bounds = functools.cache(lambda: images_bounds(mission.images, roots))  # read once
        try:
            mission = with_heights(mission, bounds)
            if (cid := mission.ortho_connection) is not None:
                if mission.ortho is not None:
                    raise MissionRefusedError("name an orthophoto file or a saved connection, "
                                              "not both")  # fmt: skip
                refs.plan(cid, mission.images, bounds)
        except (HeightsError, OrthoRefusedError, StorageError) as exc:
            raise MissionRefusedError(str(exc)) from None
        if problems := missing_files(mission, roots):
            raise MissionRefusedError(problems[:50])

        def more(payload: str) -> JobSpec:
            whole = Mission.model_validate_json(payload)
            if whole.marking != mission.marking:  # its results keep theirs
                raise JobFullError("the job carries another marking")
            return whole.joined(mission.images)

        try:
            if grows:
                own = Ground(dem=mission.dem, geoid=mission.geoid)
                mission = mission.growing(own if own_heights else None)
            if join and job_id is not None:
                orchestrator.extend(job_id, more)
            else:
                spec = mission.with_settings(store.get()).job_spec(fetch=True)
                job_id = orchestrator.submit(spec, job_id)
        except ValueError as exc:  # the model's rules (limits)
            if join and isinstance(exc, JobFullError):
                raise
            raise MissionRefusedError(str(exc)) from exc
        log.record(mission.owner, "mission.submit", subject={"job_id": job_id},
                   detail={"images": [i.name for i in mission.images],
                           "adjustment": mission.adjustment,
                           "orthophoto": mission.has_ortho,
                           "gcps": mission.gcps.mode if mission.gcps else None})  # fmt: skip
        return job_id

    @app.post("/missions", status_code=status.HTTP_201_CREATED)
    def submit_mission(
        mission: Mission,
        request: Request,
        idempotency_key: Annotated[str | None, Header(pattern=r"^[\w-]{16,64}$")] = None,
    ) -> dict[str, str]:
        """Queue a mission. With an ``Idempotency-Key`` header, the same mission sent again
        with the same key (its answer was lost) gives the job it made, and makes no other."""
        readable(request, *mission.inputs())
        if (user := user_of(request)) is not None:
            mission = mission.model_copy(update={"owner": user.name})
        job_id = None
        if idempotency_key is not None:
            # The id is made from the mission, its owner in it, and the key: no user's key
            # finds another's job, nor another mission's.
            sent = f"{idempotency_key}\n{mission.model_dump_json()}"
            job_id = hashlib.sha256(sent.encode()).hexdigest()[:32]
            with contextlib.suppress(UnknownJobError):
                return {"job_id": orchestrator.status(job_id).job_id}
        try:
            return {"job_id": queue_mission(mission, job_id)}
        except MissionRefusedError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, exc.detail) from exc

    @app.get("/jobs")
    def jobs(request: Request) -> Response:
        return Response(visible(user_of(request), orchestrator.jobs()),
                        media_type="application/json")  # fmt: skip

    feed = _JobFeed(orchestrator)

    @app.get("/jobs/stream")
    async def jobs_stream(request: Request) -> StreamingResponse:
        """The job list as server-sent events: now, then on every change."""
        view: tuple[str, Callable[[list[JobStatus]], str]] | None = None
        alive: Callable[[], bool] | None = None
        if access is not None:
            user = user_of(request)
            if not sees_all(user):  # an administrator's list is everyone's: shared
                view = ("" if user is None else user.name, partial(visible, user))
            token, sessions = request.cookies.get(COOKIE), access.sessions
            alive = lambda: sessions.user(token, touch=False) is not None  # noqa: E731
        return StreamingResponse(feed.stream(request, view, alive),
                                 media_type="text/event-stream",
                                 headers={"cache-control": "no-store",
                                          "x-accel-buffering": "no"})  # fmt: skip

    @app.get("/jobs/{job_id}")
    def job(job_id: str, request: Request) -> Response:
        return _json(_status(mine(request, job_id)))

    @app.post("/jobs/{job_id}/{action}", status_code=status.HTTP_204_NO_CONTENT)
    def control(
        job_id: str,
        action: Literal["pause", "resume", "stop", "rerun"],
        request: Request,
        image: Annotated[str | None, Query()] = None,
    ) -> None:
        mine(request, job_id)
        if action == "rerun":
            if image is not None:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                    "a re-run applies to the whole job")  # fmt: skip
            orchestrator.rerun(job_id)
            app.state.workflows.rerun(job_id)
        else:
            getattr(orchestrator, action)(job_id, image)
        log.record(actor(request), f"job.{action}", subject={"job_id": job_id, "image": image})

    # Ask, don't guess (FR-ASK-001 to 005): the "needs your input" inbox and its answers.
    # Each user sees and answers the questions of their own jobs (FR-ASK-004), an
    # administrator any; without sign-in the owner and who answers are the request's.

    @app.get("/questions")
    def questions(
        request: Request,
        owner: Annotated[str | None, Query(pattern=_NAME)] = None,
        job_id: Annotated[str | None, Query(max_length=64)] = None,
        include_closed: bool = False,
    ) -> Response:
        """Open questions, oldest first; with ``include_closed``, answered and withdrawn
        ones too."""
        user = user_of(request)
        if not sees_all(user):
            owner = None if user is None else user.name  # only their own
        found = orchestrator.questions(job_id, open_only=not include_closed)
        return _json([_question(q) for q in found if owner is None or q.owner == owner])

    @app.post("/jobs/{job_id}/questions/{question_id}", status_code=status.HTTP_204_NO_CONTENT)
    def answer(job_id: str, question_id: Annotated[str, QuestionId], body: AnswerIn,
               request: Request) -> None:  # fmt: skip
        mine(request, job_id)
        by = actor(request, body.by)
        try:
            orchestrator.answer(job_id, question_id, body.answer, by)
        except ValueError as exc:  # not one of the options
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        log.record(by, "job.answer", subject={"job_id": job_id},
                   detail={"question": question_id})  # fmt: skip

    @app.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete(job_id: str, request: Request) -> None:
        mine(request, job_id)
        orchestrator.delete(job_id)
        log.record(actor(request), "job.delete", subject={"job_id": job_id})
        # An orthophoto its connection's terms let no one keep goes with its job.
        refs.sweep(lambda j: ended(j) == "gone")

    # The settings screen (Phase 3): the values now and their defaults; a change, noted
    # with who made it (anyone on this machine until sign-in, then administrators only).

    @app.get("/settings")
    def settings_now() -> dict[str, Settings]:
        return {"settings": store.get(), "defaults": Settings()}

    @app.put("/settings")
    def change_settings(change: SettingsIn, request: Request) -> dict[str, Settings]:
        admin_only(request)
        change = change.model_copy(update={"by": actor(request, change.by)})
        old, new = store.get().model_dump(mode="json"), change.settings.model_dump(mode="json")
        folder = change.settings.reference_folder
        if folder is not None and folder != old["reference_folder"]:
            try:
                refs.check_folder(folder)
            except OrthoRefusedError as exc:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        store.put(change.settings, change.by)
        log.record(change.by, "settings.change",
                   detail={k: {"from": old.get(k), "to": new.get(k)} for k in old | new
                           if old.get(k) != new.get(k)})  # fmt: skip
        return {"settings": change.settings, "defaults": Settings()}

    @app.get("/settings/history")
    def settings_history(
        request: Request, limit: Annotated[int, Query(ge=1, le=1000)] = 100
    ) -> Response:
        admin_only(request)
        return _json([{"at": c.at, "by": c.by, "settings": c.settings.model_dump()}
                      for c in store.history(limit)])  # fmt: skip

    # The folder browser of the submission screen: the storage roots and their folders.

    @app.get("/storage")
    def storage_roots() -> dict[str, Any]:
        """The storage roots' names; on one's own PC also their folders."""
        return {"roots": list(roots.names),
                "folders": None if own_folders is None else own_folders.folders()}  # fmt: skip

    @app.post("/storage/pick")
    def pick(body: PickIn) -> dict[str, list[str]]:
        """Opens the system's file window on this PC, and answers once the user has picked:
        stored paths, none when they cancelled. Of images, only full-size ones are paths;
        the others are ``previews`` (Lior, 22 Dec 2026)."""
        if own_folders is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "this server's folders are its "
                                "administrator's to add")  # fmt: skip
        before = roots.names
        try:
            paths = own_folders.pick(body.what, body.start)
            previews = previews_among(roots, paths) if body.what == "images" else []
        except PickBusyError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        except (PickError, OSError, ValueError) as exc:  # ValueError: a name or its file
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        finally:  # a pick that failed half way may have added some
            for name in roots.names[len(before) :]:
                log.record(ANYONE, "storage.add", subject={"root": name})
        return {"paths": [p for p in paths if p not in previews], "previews": previews}

    @app.get("/storage/{root}")
    def storage_folder(
        root: str, request: Request, path: Annotated[str, Query(max_length=MAX_STORED)] = ""
    ) -> Response:
        readable(request, path)
        try:
            return _json(list_folder(roots, root, path))
        except StorageError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        except OSError as exc:  # missing, or unreadable: the message would name the folder
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"no folder {root}:{path}") from exc  # fmt: skip

    @app.get("/storage/{root}/images")
    def storage_images(
        root: str,
        request: Request,
        path: Annotated[str, Query(max_length=MAX_STORED)] = "",
        deep: bool = True,
    ) -> Response:
        """Every image in the folder and (``deep``) below it, previews told apart. Job
        folders are left out: they hold results, some of them another user's."""
        readable(request, path)
        try:
            return _json(find_images(roots, root, path, deep=deep,
                                     skip=lambda name: bool(_JOB_DIR.fullmatch(name))))  # fmt: skip
        except StorageError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        except OSError as exc:  # missing, or unreadable: the message would name the folder
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"no folder {root}:{path}") from exc  # fmt: skip

    @app.get("/footprints")
    def file_footprints(
        path: Annotated[list[str], Query(max_length=MAX_FOOTPRINTS)],
        request: Request,
    ) -> Response:
        """Where each file (root:path) lies, for the map: its outline in WGS 84, or why it
        has none."""
        readable(request, *path)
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
                   zoom: ChipZoom = 1.0, *, request: Request) -> Response:  # fmt: skip
        readable(request, path)
        chip = _read_file(roots, path, chips.image_chip, line, sample, size, zoom)
        line0, sample0, z = chip.origin or (0.0, 0.0, zoom)
        return Response(chip.png, media_type="image/png",
                        headers={"X-Chip-Origin": f"{line0!r},{sample0!r},{z!r}"})  # fmt: skip

    @app.get("/chips/ortho")
    def ortho_chip(path: StoredQuery, lon: Lon, lat: Lat, size: ChipSize = 256,
                   zoom: ChipZoom = 1.0, *, request: Request) -> Response:  # fmt: skip
        readable(request, path)
        chip = _read_file(roots, path, chips.ortho_chip, lon, lat, size, zoom)
        corners = ";".join(f"{x!r},{y!r}" for x, y in chip.corners or ())
        return Response(chip.png, media_type="image/png", headers={"X-Chip-Corners": corners})

    @app.get("/locate")
    def locate(path: StoredQuery, lon: Lon, lat: Lat, request: Request) -> dict[str, float]:
        readable(request, path)
        line, sample = _read_file(roots, path, chips.locate, lon, lat)
        return {"line": line, "sample": sample}

    @app.get("/gcp-file")
    def gcp_file(path: StoredQuery, request: Request) -> Response:
        readable(request, path)
        return _json(_read_file(roots, path, gcp_files.load))

    @app.put("/gcp-file", status_code=status.HTTP_204_NO_CONTENT)
    def gcp_file_save(path: StoredQuery, body: GcpFileIn, request: Request) -> None:
        readable(request, path)
        by = actor(request, body.by)
        try:
            target = roots.resolve(path)
            gcp_files.save(target, body.rows)
        except (StorageError, ValueError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        except OSError as exc:  # its message names this machine's folders
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"{path} cannot be written") from exc  # fmt: skip
        log.record(by, "gcp.file", subject={"path": path},
                   detail={"points": len(body.rows),
                           "off": sum(r.use is Use.OFF for r in body.rows)})  # fmt: skip

    @app.get("/qa")
    def qa_report(path: StoredQuery, request: Request) -> Response:
        """An image's QA JSON from a run (``<image>_qa.json``): its grade and its GCPs'
        residuals and outlier flags, for the point editor."""
        readable(request, path)
        return _json(_read_file(roots, path, _qa_summary))

    # The before/after review (FR-REV-002): a finished image through the supplier's RPC
    # and through the corrected one, over the orthophoto, as web-map tiles.

    @app.get("/jobs/{job_id}/review")
    def job_review(
        job_id: str, unit: Annotated[str, Query(max_length=300)], request: Request
    ) -> Response:
        """What the review of one image (or ``<image>@<area>``) of the job shows."""
        mine(request, job_id)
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

    def make_report(job: JobStatus, mission: Mission, found: Unit) -> tuple[Path, bytes]:
        """One finished image's PDF report and its bytes: ``<image>_report.pdf`` beside its
        QA JSON, made now when the run did not make it or its QA JSON is newer. ValueError
        when the image has no results yet."""
        unit = found.name
        qa = roots.resolve(mission.output) / job.job_id / unit / f"{unit}_qa.json"
        if not qa.is_file():
            raise ValueError("it has no results yet")
        path = pdf.report_path(qa)
        # Made again while the job still runs, so its log is the latest, and once more
        # if it was made before the log's end (the copy the run wrote); kept after.
        ended = job.state in {JobState.DONE, JobState.STOPPED} or (mission.grows and any(
            i.name == unit and i.state in IMAGE_ENDED for i in job.images))  # fmt: skip
        events = mission.log_of(found, job.events)
        current = (ended and path.is_file()
                   and path.stat().st_mtime_ns >= qa.stat().st_mtime_ns)  # fmt: skip
        data = path.read_bytes() if current else b""
        if not current or pdf.logged(data) != len(events):
            path = pdf.write_report(qa, roots.resolve, supplier_rpc=found.image.rpc,
                                    area=None if found.area is None else found.area.geometry,
                                    events=events)  # fmt: skip
            data = path.read_bytes()
        return path, data

    @app.get("/jobs/{job_id}/report")
    def job_report(
        job_id: str, unit: Annotated[str, Query(max_length=300)], request: Request
    ) -> Response:
        """One finished image's PDF report (FR-OUT-007): ``<image>_report.pdf`` beside its
        QA JSON, made now when the run did not make it or its QA JSON is newer."""
        job = mine(request, job_id)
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
            path, data = make_report(job, mission, found)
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
    def image_tile(z: review.TileZ, x: review.TileXY, y: review.TileXY, *,
                   image: StoredQuery, dem: DemQuery, request: Request,
                   rpc: OptionalStored = None, geoid: OptionalStored = None,
                   whole: OptionalStored = None) -> Response:  # fmt: skip
        """A tile of ``image`` orthorectified through ``rpc`` (its own RPC if not given) over
        the DEM; ``whole``, the image a clip was cut from, sets its stretch."""
        readable(request, image, rpc, geoid, whole, *dem)
        if not dem:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "give the DEM tiles")
        files = {"rpc": rpc, "geoid": geoid, "whole": whole}
        found = {k: _file(roots, v) if v else None for k, v in files.items()}
        tiles = [_file(roots, d) for d in dem]
        png = _read_file(roots, image, review.image_tile, z, x, y, rpc=found["rpc"], dem=tiles,
                         geoid=found["geoid"], whole=found["whole"])  # fmt: skip
        return _tile(png)

    @app.get("/tiles/geo/{z}/{x}/{y}.png")
    def geo_tile(
        z: review.TileZ, x: review.TileXY, y: review.TileXY, path: StoredQuery, request: Request
    ) -> Response:
        """A tile of a georeferenced file: the orthophoto."""
        readable(request, path)
        return _tile(_read_file(roots, path, review.geo_tile, z, x, y))

    mount_connections(app, links, vault, log, refs=refs, settings=store,
                      admin_only=admin_only,
                      is_admin=lambda r: sees_all(user_of(r)), actor=actor,
                      site=site)  # fmt: skip
    mount_service_tiles(app, ServiceTiles(refs, site))
    mount_height_source(app, online, log, settings=store, offered=site is None,
                        admin_only=admin_only, actor=actor)  # fmt: skip

    # Watch folders (SRS 4.1): deliveries picked up from folders on the shares.
    def ended(job_id: str) -> str | None:
        try:
            state = orchestrator.status(job_id).state
        except UnknownJobError:
            return "gone"  # deleted: nothing more will come of it
        return None if state in JOB_ACTIVE else str(state)

    def queue_watched(
        mission: Mission, job_id: str | None = None, *, grows: bool = False, join: bool = False
    ) -> str:
        """Queue a watch folder's mission: never on another user's results (the folder's
        owner reads only their own, as in :func:`readable`)."""
        if access is not None and (path := foreign(mission.owner, *mission.inputs())):
            raise MissionRefusedError(f"no file {path}")
        return queue_mission(mission, job_id, grows=grows, join=join)

    watcher = WatchService(watch or MemoryWatchStore(), roots, queue_watched, log.record,
                           job_state=ended,
                           may_read=lambda owner, path: access is None
                           or foreign(owner, path) is None)  # fmt: skip
    app.state.watch = watcher

    def owner_of(request: Request) -> str | None:
        user = user_of(request)
        return None if sees_all(user) else (user.name if user else ANYONE)

    mount_watch(app, watcher, log, owner_of=owner_of, actor=actor, readable=readable)

    # Image search (FR-SRC-001 to 004): STAC catalogues searched, held products downloaded.
    archive = mount_image_search(app, refs, log, roots=roots, downloads=downloads, site=site,
                                 actor=actor, owner_of=owner_of)  # fmt: skip

    # Mission workflows: missions that run by themselves on images as they come.
    def images_of(job_id: str) -> dict[str, tuple[ImageState, str]]:
        try:
            return {i.name: (i.state, i.message) for i in orchestrator.status(job_id).images}
        except UnknownJobError:
            return {}

    def images_in(folder: str) -> list[str]:
        found = find_images(roots, *split(folder))
        return [i["path"] for i in found["images"] if not i["preview"]]

    app.state.workflows = WorkflowService(
        workflows or MemoryWorkflowStore(), roots, archive,
        partial(queue_watched, grows=True), images_of=images_of, images_in=images_in,
        record=log.record,
        may_read=lambda owner, path: access is None or foreign(owner, path) is None,
    )  # fmt: skip
    mount_workflows(app, app.state.workflows, log, owner_of=owner_of, actor=actor,
                    readable=readable)  # fmt: skip

    # The AOI library (FR-AOI-013): areas of interest saved for anyone to pick again.

    @app.get("/aois")
    def aoi_list() -> Response:
        text = ",".join(k.json_text for k in areas.aois())
        return Response(f"[{text}]", media_type="application/json")

    @app.post("/aois", status_code=status.HTTP_201_CREATED)
    def aoi_add(body: AoiIn, request: Request) -> dict[str, str]:
        by = actor(request, body.by)
        try:
            aoi_id = areas.add(body.aoi, by)
        except ValueError as exc:  # the library is full
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        log.record(by, "aoi.add", subject={"aoi_id": aoi_id},
                   detail={"name": body.aoi.name, "polygons": len(body.aoi.polygons)})  # fmt: skip
        return {"id": aoi_id}

    @app.delete("/aois/{aoi_id}", status_code=status.HTTP_204_NO_CONTENT)
    def aoi_remove(aoi_id: Annotated[str, AoiId], request: Request) -> None:
        if not areas.remove(aoi_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no AOI {aoi_id}")
        log.record(actor(request), "aoi.remove", subject={"aoi_id": aoi_id})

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
    def gcp_add(
        area: Annotated[str, AreaPath], body: PointsIn, request: Request
    ) -> dict[str, list[str]]:
        by = actor(request, body.by)
        try:
            ids = gcps.add(area, body.points, by)
        except ValueError as exc:  # the area is full
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        names = [p.name for p in body.points][:100]
        log.record(by, "gcp.add", subject={"area": area},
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
        *,
        request: Request,
    ) -> Response:
        readable(request, image, geoid, *(dem or []))

        def heights() -> tuple[tuple[str, ...], str | None]:
            return site_heights(actor(request), [(image, None)],
                                lambda: image_area(image, None, roots))  # fmt: skip

        response, found = _proposals(gcps, roots, area, image, csv_as=csv_as, dem=dem or [],
                                     geoid=geoid, heights=heights)  # fmt: skip
        log.record(actor(request), "gcp.propose",
                   subject={"area": area, "image": image.rsplit("/", 1)[-1]},
                   detail={"points": found, "as": "csv" if csv_as else "json"})  # fmt: skip
        return response

    @app.delete("/gcp-library/{area}/{point_id}", status_code=status.HTTP_204_NO_CONTENT)
    def gcp_remove(
        area: Annotated[str, AreaPath], point_id: Annotated[str, PointId], request: Request
    ) -> None:
        if not gcps.remove(area, point_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no point {point_id} in {area}")
        log.record(actor(request), "gcp.remove", subject={"area": area, "point_id": point_id})

    # The audit log (an administrator's screen after sign-in, Phase 3).

    @app.get("/audit")
    def audit_entries(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=MAX_READ)] = 100,
        action: Annotated[str | None, Query(max_length=100)] = None,
        since: Annotated[float | None, Query(description="seconds since the epoch")] = None,
    ) -> Response:
        admin_only(request)
        return _json([e.as_json() for e in log.entries(limit, action, since)])

    @app.get("/audit/verify")
    def audit_verify(request: Request) -> dict[str, object]:
        """Whether the log's hash chain is whole, and where it first breaks if not."""
        admin_only(request)
        check = log.verify()
        log.record(actor(request), "audit.verify", "ok" if check.intact else "failed",
                   detail={"entries": check.entries, "intact": check.intact,
                           "broken_at": check.broken_at,
                           "anchors": check.anchors})  # fmt: skip
        return dataclasses.asdict(check)

    # The MCP server (SRS 11, 11.2): agents act as the user who issued their token.

    def token_user(request: Request) -> User:
        user = user_of(request)
        return user if user is not None else User(ANYONE, "This machine", admin=True)

    issued = Tokens(tokens or MemoryTokenStore())
    mount_tokens(app, issued, log, user_of=token_user, sees_all=sees_all)

    # Worker machines' tokens for the queue's gRPC service (plan, Phase 5).

    def an_admin(request: Request) -> str:
        admin_only(request)
        return actor(request)

    app.state.worker_tokens = worker_tokens or WorkerTokens(MemoryWorkerTokenStore())
    mount_worker_tokens(app, app.state.worker_tokens, log, admin=an_admin)
    app.state.nodes = nodes or MemoryNodeStore()
    mount_nodes(app, app.state.nodes, log, admin=an_admin)
    if access is not None and access.accounts is not None:
        mount_accounts(app, access.accounts, log, local_admin=access.local_admin,
                       sessions=access.sessions, throttle=access.throttle, tokens=issued,
                       admin=an_admin)  # fmt: skip

    # The same rules as the API's own (mine, readable), for the token's user.

    def sees_job(token: McpToken, job: JobStatus) -> bool:
        return sees_all(token.user) or job.owner == token.owner

    def token_reads(token: McpToken, path: str) -> bool:
        return sees_all(token.user) or foreign(token.owner, path) is None

    sources = Sources(orchestrator, roots, share,
                      sees_job=sees_job, may_read=token_reads)  # fmt: skip

    def mcp_submit(mission: Mission) -> str:
        """Queue an agent's mission as a watch folder's is: never on another user's
        results (its owner, the token's user, reads only their own)."""
        try:
            return queue_watched(mission)
        except MissionRefusedError as exc:
            raise RefusedError(str(exc)) from None

    def report_file(job: JobStatus, unit: str) -> tuple[Path, bytes]:
        """One finished image's PDF report, as the app's own report link makes it: where
        it is kept, and its bytes."""
        try:
            mission = Mission.model_validate_json(orchestrator.payload(job.job_id))
            found = mission.unit(unit)
        except ValueError:
            raise RefusedError("the job is not a mission: it has no report") from None
        except KeyError:
            raise RefusedError(f"the job has no image {unit}") from None
        try:
            return make_report(job, mission, found)
        except (StorageError, ValueError, KeyError, UnicodeDecodeError, OSError) as exc:
            readable = isinstance(exc, ValueError) and not isinstance(exc, StorageError)
            raise RefusedError(f"{unit}: {exc}" if readable  # OSError names our folders
                               else f"{unit}'s report cannot be made") from None  # fmt: skip

    job_sources = JobSources(orchestrator, roots, sees_job=sees_job, may_read=token_reads,
                             submit=mcp_submit, report=lambda j, u: report_file(j, u)[1],
                             connections=lambda: [user_view(k) for k in links.all()])  # fmt: skip
    mount_mcp(app, build_server(sources, log, job_sources), issued, allow=mcp_allow,
              proxies=access.proxies if access else ())  # fmt: skip

    # MCP client mode (SRS 11.1): results sent to MCP servers on the site's network.
    sender = DeliveryService(deliveries or MemoryDeliveryStore(), vault, orchestrator, roots,
                             mcc_allow, report=report_file, record=log.record)  # fmt: skip
    app.state.delivery = sender
    mount_delivery(app, sender, log, owner_of=owner_of, actor=actor, mine=mine)

    mount_web(app, basemaps=basemaps and restricted is None,
              marking=None if restricted is None else restricted.marking)  # fmt: skip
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
    heights: Callable[[], tuple[tuple[str, ...], str | None]],
) -> tuple[Response, int]:  # fmt: skip
    """The library points ``image`` (root:path) sees: JSON, or a GCP file for ``csv_as``;
    ``dem`` and ``geoid`` (root:path) give the heights the library lacks; without them,
    ``heights()`` does, when it can."""
    if len(dem) > MAX_DEM_TILES:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"at most {MAX_DEM_TILES} DEM tiles")  # fmt: skip
    path = _file(roots, image)
    tiles = [_file(roots, t) for t in dem]
    geoid_path = _file(roots, geoid) if geoid else None
    try:
        try:
            found = image_proposals(library, area, path, tiles, geoid_path)
        except NeedsDemError as needs:
            try:
                dem_paths, geoid = heights()
            except MissionRefusedError as exc:
                raise ValueError(f"{needs} ({exc})") from exc
            tiles = [_file(roots, t) for t in dem_paths]
            found = image_proposals(library, area, path, tiles,
                                    _file(roots, geoid) if geoid else None)  # fmt: skip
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


def check_local(host: str, access: Access | None = None, *, tls: bool = False) -> None:
    """Refuse any address but the machine's own unless sign-in is on and either the NGINX in
    front is named or this server encrypts (``tls``) itself: one of the host names a request
    may carry (:data:`LOCAL_HOSTS`), so that every request to the address it listens on is
    accepted."""
    if access is not None and (access.proxies or tls):
        return  # beyond this machine only encrypted: by a named NGINX, or here
    if host not in LOCAL_HOSTS or host == "[::1]":
        raise ValueError(
            f"the job API listens only on this machine (127.0.0.1, ::1 or localhost), not "
            f"on {host!r}, unless sign-in is on and --trusted-proxy names the NGINX in front, "
            "or --tls-cert encrypts here"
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
    access: Access | None = None,
    connections: tuple[ConnectionStore, Vault] | None = None,
    watch: WatchStore | None = None,
    workflows: WorkflowStore | None = None,
    tokens: TokenStore | None = None,
    heights: HeightShare | None = None,
    mcp_allow: tuple[str, ...] = (),
    deliveries: DeliveryStore | None = None,
    mcc_allow: tuple[str, ...] = (),
    reference_cache: str | None = None,
    restricted: Restricted | None = None,
    downloads: DownloadsFolder | None = None,
    worker_tokens: WorkerTokens | None = None,
    nodes: NodeStore | None = None,
    match_batches: int = 1,
    own_folders: OwnFolders | None = None,
    lead: Callable[[Callable[[], None], Callable[[], None]], Leader] | None = None,
    json_logs: bool = False,
    tls: tuple[Path, Path | None] | None = None,
) -> None:
    """Run the API until interrupted: on this machine only unless sign-in is on and the
    NGINX in front is named, or ``tls`` (a certificate chain and its key, PEM files; no
    second one when the first holds both) encrypts it here.
    ``lead(on_lead, on_follow)`` decides whether this coordinator runs the site's
    background work (:mod:`georeg.coordinator.leader`); without it, it does.
    ``json_logs``: the server's lines go to the process's JSON handler
    (:mod:`georeg.logs`), with no log settings of its own."""
    check_local(host, access, tls=tls is not None)
    import uvicorn  # noqa: PLC0415 (only the server needs it)

    app = create_app(orchestrator, roots, settings, library=library, audit=audit,
                     basemaps=basemaps, aois=aois, access=access,
                     connections=connections, watch=watch, workflows=workflows,
                     tokens=tokens, heights=heights,
                     mcp_allow=mcp_allow, deliveries=deliveries, mcc_allow=mcc_allow,
                     reference_cache=reference_cache, restricted=restricted,
                     downloads=downloads, worker_tokens=worker_tokens,
                     nodes=nodes, match_batches=match_batches, own_folders=own_folders)  # fmt: skip

    def leads() -> None:
        app.state.watch.start()  # scans the watch folders that are due
        app.state.workflows.start()  # checks the workflows that are due
        app.state.delivery.start()  # sends results to MCP targets, when client mode is on
        app.state.fetcher.start()  # downloads what queued missions need

    def follows() -> None:
        app.state.watch.stop()
        app.state.workflows.stop()
        app.state.delivery.stop()
        app.state.fetcher.stop()

    cert, key = tls or (None, None)
    app.state.leader = (lead or AlwaysLeads)(leads, follows)
    app.state.leader.start()
    try:
        # With JSON logs the server keeps no log settings of its own: its lines go to the
        # process's JSON handler (georeg.logs).
        run = functools.partial(uvicorn.run, app, host=host, port=port, log_level="info",
                                ssl_certfile=cert, ssl_keyfile=key)  # fmt: skip
        if json_logs:
            run(log_config=None)
        else:
            run()
    finally:
        app.state.leader.stop()
