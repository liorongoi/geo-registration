"""The MCP server: point transforms for other agents (SRS 11 and 11.2).

Agents on the site's own network reach ``/mcp`` (Streamable HTTP) with a token a user
issued them (:mod:`georeg.coordinator.tokens`), and act as that user. The endpoint
refuses any address outside the admin's allow-list (FR-MCP-003), and every call is in
the audit log with the user, the token's name, the tool, what it was asked and how it
ended (FR-MCP-004).

Tools (FR-XFM-001):

- ``image_to_ground``: image positions to WGS 84 longitude and latitude, at the heights
  given or on the terrain from the height share;
- ``ground_to_image``: ground points to image positions, with a flag for those off the
  image;
- ``height_datums``: the vertical datums a caller may name (FR-XFM-006).

An image is named by a job and the image's name in it (its corrected RPC, or the
supplier's with ``rpc="original"``), or by its stored path (the supplier's RPC). Every
answer says which RPC it used: for a corrected one, the job it came from, its grade and
the area it is valid for (FR-XFM-005).
"""

from __future__ import annotations

import contextlib
import ipaddress
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Annotated, Any, Final, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi import Path as PathParam
from mcp.server import MCPServer
from mcp.server.context import CallNext, ServerRequestContext
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

import georeg
from georeg.audit import AuditLog, Outcome
from georeg.coordinator.auth import User
from georeg.coordinator.mcp_jobs import SCOPE_USER, JobSources, add_job_tools, token_of
from georeg.coordinator.review import load_qa
from georeg.coordinator.tokens import McpToken, TokenIn, Tokens
from georeg.jobs.mission import Mission, StoredPath
from georeg.jobs.model import PROVISIONAL
from georeg.jobs.orchestrator import Orchestrator, UnknownJobError
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.parsers.rpc import open_image, read_rpc
from georeg.parsers.rpc_write import read_rpc_file
from georeg.transforms import (
    F64,
    MAX_POINTS,
    Camera,
    HeightShare,
    TransformError,
    ground_to_image,
    image_to_ground,
)

#: The path agents connect to.
PATH: Final = "/mcp"
#: The most bytes one request body may hold: 10,000 points with room to spare.
MAX_BODY: Final = 2_000_000


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ImageRef(_In):
    """Which image, and through which RPC."""

    #: A job id, with ``unit``: the image's result in that job.
    job: Annotated[str | None, Field(pattern=r"^[0-9a-fA-F]{32}$")] = None
    #: The image's name in the job (``<image>`` or ``<image>@<area>``).
    unit: Annotated[str | None, Field(max_length=300)] = None
    #: Or the image file, as a stored path (``root:path``): its supplier's RPC.
    path: StoredPath | None = None
    #: With ``path``: an RPC sidecar to read instead of the image's own.
    rpc_file: StoredPath | None = None
    #: With ``job``: the job's corrected RPC (``refined``, the default) or the supplier's.
    #: An image given by path has only its supplier's.
    rpc: Literal["refined", "original"] | None = None

    @model_validator(mode="after")
    def _one(self) -> ImageRef:
        if (self.job is None) != (self.unit is None):
            raise ValueError("give job and unit together")
        if (self.job is None) == (self.path is None):
            raise ValueError("give either job and unit, or path")
        if self.path is not None and self.rpc == "refined":
            raise ValueError("an image given by path has only its supplier's RPC: name its job")
        if self.rpc_file is not None and self.path is None:
            raise ValueError("rpc_file goes with path")
        return self


class Pixel(_In):
    line: float
    sample: float
    #: Metres in the call's datum; leave out to intersect the ray with the terrain.
    height: float | None = None


class GroundIn(_In):
    lat: float
    lon: float
    #: Metres in the call's datum; leave out to take the terrain's height.
    height: float | None = None


class RpcUsed(BaseModel):
    """Which RPC answered (FR-XFM-005)."""

    kind: Literal["refined", "original"]
    job: str | None = None
    unit: str | None = None
    #: When the job wrote the corrected RPC (UTC), and whether it is a joint mission's
    #: early result, which the final one replaces.
    exported_at: str | None = None
    provisional: bool = False
    grade: str | None = None
    #: The area the corrected RPC is valid for (its name and GeoJSON), None for the whole
    #: image.
    area: str | None = None
    area_geometry: dict[str, Any] | None = None
    #: The image, as a stored path; positions are always in its pixel frame.
    image: str
    lines: int
    samples: int


class GroundOut(BaseModel):
    lat: float | None
    lon: float | None
    height: float | None
    #: Where the height came from: ``request``, or the height source's name.
    height_source: str | None


class PixelOut(BaseModel):
    line: float | None
    sample: float | None
    inside: bool
    height: float | None
    height_source: str | None


class GroundAnswer(BaseModel):
    rpc: RpcUsed
    datum: str
    points: list[GroundOut]


class PixelAnswer(BaseModel):
    rpc: RpcUsed
    datum: str
    points: list[PixelOut]


class Datums(BaseModel):
    datums: list[str]
    terrain: bool


@dataclass(frozen=True, slots=True)
class Sources:
    """What the tools read: the queue (for jobs), the storage roots, and who may see
    what (the API's own rules)."""

    orchestrator: Orchestrator
    roots: StorageRoots
    share: HeightShare
    #: Whether the user may see the job (their own, or any for an administrator).
    sees_job: Callable[[McpToken, str], bool]
    #: Whether the user may read every one of these stored paths.
    may_read: Callable[[McpToken, str], bool]


def _num(v: float) -> float | None:
    return None if np.isnan(v) else float(v)


def _refined(job: str, unit_name: str, mission: Mission, s: Sources) -> tuple[Camera, RpcUsed]:
    try:
        return _refined_from(job, unit_name, mission, s)
    except FileNotFoundError:
        # The final export removes the provisional result it replaces: read it again.
        return _refined_from(job, unit_name, mission, s)


def _refined_from(job: str, unit_name: str, mission: Mission, s: Sources) -> tuple[Camera, RpcUsed]:
    resolve = s.roots.resolve
    unit = mission.unit(unit_name)
    folder = resolve(mission.output) / job / unit_name
    qa_path = folder / f"{unit_name}_qa.json"
    if not qa_path.is_file():
        qa_path = folder / PROVISIONAL / f"{unit_name}_qa.json"
    if not qa_path.is_file():
        raise TransformError(f"{unit_name} has no results yet")
    qa = load_qa(qa_path)
    grade = qa.get("grade")
    grade = grade.get("grade") if isinstance(grade, dict) else grade
    out = qa.get("rpc_out") or {}
    rpb = (out.get("rpb") or {}).get("path")
    if not rpb:
        raise TransformError(f"{unit_name} has no corrected RPC (graded {grade}): "
                             "use rpc='original'")  # fmt: skip
    crop = (out.get("clip") or {}).get("crop") or {}
    with open_image(resolve(unit.image.path)) as src:
        size = (src.height, src.width)
    model = read_rpc_file(resolve(rpb))
    offset = (float(crop.get("row0", 0)), float(crop.get("col0", 0)))
    area = unit.area
    return Camera(model, size, offset), RpcUsed(
        kind="refined", job=job, unit=unit_name,
        exported_at=(qa.get("job") or {}).get("exported_at"),
        provisional=qa.get("provisional") is True, grade=grade,
        area=None if area is None else area.name,
        area_geometry=None if area is None else area.geometry,
        image=unit.image.path, lines=size[0], samples=size[1],
    )  # fmt: skip


def _original(
    path: str, rpc_file: str | None, s: Sources, job: str | None = None, unit: str | None = None
) -> tuple[Camera, RpcUsed]:
    resolve = s.roots.resolve
    sidecar = resolve(rpc_file) if rpc_file else None
    image = resolve(path)
    with open_image(image) as src:
        size = (src.height, src.width)
        model = read_rpc_file(sidecar) if sidecar is not None else read_rpc(image, src)
    return Camera(model, size), RpcUsed(kind="original", image=path, lines=size[0],
                                        samples=size[1], job=job, unit=unit)  # fmt: skip


def camera_for(ref: ImageRef, token: McpToken, s: Sources) -> tuple[Camera, RpcUsed]:
    """The RPC ``ref`` names, if ``token``'s user may see it; TransformError otherwise,
    in words that name no folder of this machine."""
    try:
        if ref.path is not None:
            for stored in filter(None, (ref.path, ref.rpc_file)):
                if not s.may_read(token, stored):
                    raise TransformError(f"no file {stored}")
            return _original(ref.path, ref.rpc_file, s)
        job, unit = (ref.job or "").lower(), ref.unit or ""
        if not s.sees_job(token, job):
            raise TransformError(f"no job {job}")
        try:
            mission = Mission.model_validate_json(s.orchestrator.payload(job))
        except ValueError:
            raise TransformError("the job is not a mission: it has no images") from None
        try:
            image = mission.unit(unit).image
        except KeyError:
            raise TransformError(f"the job has no image {unit}") from None
        if ref.rpc == "original":  # else the corrected one
            return _original(image.path, image.rpc, s, job=job, unit=unit)
        return _refined(job, unit, mission, s)
    except UnknownJobError:
        raise TransformError(f"no job {ref.job}") from None
    except TransformError:
        raise
    except (StorageError, OSError, ValueError, UnicodeDecodeError):
        # Their messages can name this machine's folders.
        raise TransformError("the image or its RPC cannot be read") from None


_token = token_of


_REF_KEYS: Final = frozenset(ImageRef.model_fields)
#: The most paths of one call kept in its audit entry.
_MAX_LOGGED: Final = 50


def _error_text(result: Any) -> str | None:
    """The message of a tool result that is an error (a model or its wire dict), else
    None."""
    if isinstance(result, BaseModel):
        result = result.model_dump(by_alias=True)
    if not isinstance(result, dict) or not result.get("isError"):
        return None
    content = result.get("content") or [{}]
    text = content[0].get("text", "error") if isinstance(content[0], dict) else "error"
    return str(text).removeprefix("Error executing tool ")[:200]


def _subject(args: dict[str, Any], image: object) -> dict[str, Any]:
    """What a tool call names, for the audit log: the image, the job or the path."""
    found = {k: v for k, v in image.items() if k in _REF_KEYS} if isinstance(image, dict) else {}
    found |= {k: args[k][:300] for k in ("job_id", "path", "unit") if isinstance(args.get(k), str)}
    mission = args.get("mission")
    images = mission.get("images") if isinstance(mission, dict) else None
    paths = args.get("paths")
    if isinstance(images, list):
        paths = [i.get("path") if isinstance(i, dict) else i for i in images]
    if isinstance(paths, list):
        found["paths"] = [str(p)[:300] for p in paths[:_MAX_LOGGED]]
    return found


def _call_audit(log: AuditLog) -> Callable[..., Any]:
    """The SDK middleware that records every tool call (FR-MCP-004): the user, the agent,
    the tool, the image and how many points it was asked for, and how it ended; also a
    call the SDK refuses before the tool runs (an unknown tool, or arguments that do not
    fit its schema)."""

    async def audit_call(ctx: ServerRequestContext[Any, Any], call_next: CallNext) -> Any:
        if ctx.method != "tools/call":
            return await call_next(ctx)
        started = time.perf_counter()
        outcome: Outcome = "refused"
        why: str | None = None
        try:
            result = await call_next(ctx)
        except Exception as exc:
            outcome, why = "failed", type(exc).__name__
            raise
        else:
            why = _error_text(result)
            outcome = "ok" if why is None else "refused"
            return result
        finally:
            params = ctx.params if isinstance(ctx.params, dict) else {}
            args = params.get("arguments")
            args = args if isinstance(args, dict) else {}
            image = args.get("image")
            points = args.get("points")
            token: McpToken = ctx.request.scope[SCOPE_USER]  # type: ignore[union-attr]
            await run_in_threadpool(
                log.record, token.owner, f"mcp.{str(params.get('name'))[:60]}", outcome,
                subject=_subject(args, image),
                detail={"agent": token.name, "grant": token.id,
                        "points": len(points) if isinstance(points, list) else 0,
                        **({"error": why} if why else {})},
                duration_ms=(time.perf_counter() - started) * 1e3,
            )  # fmt: skip

    return audit_call


def _arrays(points: list[Pixel] | list[GroundIn], a: str, b: str) -> tuple[F64, F64, F64 | None]:
    """The points' ``a`` and ``b`` coordinates and their heights (None when none has
    one); TransformError when only some have one."""
    heights = [p.height for p in points]
    given = sum(h is not None for h in heights)
    if 0 < given < len(heights):
        raise TransformError("give a height for every point or for none")
    return (
        np.array([getattr(p, a) for p in points], np.float64),
        np.array([getattr(p, b) for p in points], np.float64),
        np.array(heights, np.float64) if given else None,
    )


def _refusing[T](fn: Callable[[], T]) -> T:
    """``fn()``, its TransformError passed to the caller as the tool's error text."""
    try:
        return fn()
    except TransformError as exc:
        raise ToolError(str(exc)) from None


def build_server(s: Sources, log: AuditLog, jobs: JobSources | None = None) -> MCPServer:
    """The MCP server: the point transforms, and with ``jobs`` the job tools."""
    server: MCPServer = MCPServer(
        "georeg",
        title="georeg geo-registration",
        version=georeg.__version__,
        instructions=(
            "Point transforms through satellite images' RPCs. Name an image by job and "
            "unit (its corrected RPC) or by path (its supplier's RPC). Heights are in the "
            "vertical datum you name; call height_datums for the list. Leave a height out "
            "to use the terrain."
            + (
                " Jobs: list_folder_contents and image_info to find images, submit_job, "
                "job_status, job_results, fetch_result and job_report for the results."
                if jobs is not None
                else ""
            )
        ),
    )
    read_only = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

    server.middleware.append(_call_audit(log))

    @server.tool(annotations=read_only)
    def height_datums() -> Datums:
        """The vertical datums heights may be given and returned in, and whether the
        terrain (the height share) can supply heights left out."""
        return Datums(datums=list(s.share.datums), terrain=s.share.terrain)

    @server.tool(name="image_to_ground", annotations=read_only)
    def to_ground(
        image: ImageRef,
        points: Annotated[list[Pixel], Field(min_length=1, max_length=MAX_POINTS)],
        datum: str,
        ctx: Context,
    ) -> GroundAnswer:
        """WGS 84 latitude and longitude (decimal degrees) of image positions (line,
        sample: pixel centres from 0, in the whole image's frame). Each point's height is
        in ``datum``; a point without one is intersected with the terrain. A point that
        finds no ground comes back with nulls."""

        def run() -> GroundAnswer:
            camera, used = camera_for(image, _token(ctx), s)
            line, sample, heights = _arrays(points, "line", "sample")
            g = image_to_ground(camera, line, sample, heights, datum=datum, share=s.share)
            return GroundAnswer(rpc=used, datum=datum, points=[
                GroundOut(lat=_num(la), lon=_num(lo), height=_num(h), height_source=src)
                for la, lo, h, src in zip(g.lat.tolist(), g.lon.tolist(), g.height.tolist(),
                                          g.source, strict=True)
            ])  # fmt: skip

        return _refusing(run)

    @server.tool(name="ground_to_image", annotations=read_only)
    def to_image(
        image: ImageRef,
        points: Annotated[list[GroundIn], Field(min_length=1, max_length=MAX_POINTS)],
        datum: str,
        ctx: Context,
    ) -> PixelAnswer:
        """Image positions (line, sample: pixel centres from 0, in the whole image's
        frame) of WGS 84 ground points (decimal degrees), with ``inside`` false for a
        point off the image. Each point's height is in ``datum``; a point without one
        takes the terrain's."""

        def run() -> PixelAnswer:
            camera, used = camera_for(image, _token(ctx), s)
            lon, lat, heights = _arrays(points, "lon", "lat")
            r = ground_to_image(camera, lon, lat, heights, datum=datum, share=s.share)
            return PixelAnswer(rpc=used, datum=datum, points=[
                PixelOut(line=_num(li), sample=_num(sa), inside=bool(ins), height=_num(h),
                         height_source=src)
                for li, sa, ins, h, src in zip(r.line.tolist(), r.sample.tolist(),
                                               r.inside.tolist(), r.height.tolist(), r.source,
                                               strict=True)
            ])  # fmt: skip

        return _refusing(run)

    if jobs is not None:
        add_job_tools(server, jobs)
    return server


class _Gate:
    """In front of the MCP endpoint: the address allow-list, then the token. A plain ASGI
    layer, as the API's own."""

    def __init__(self, app: ASGIApp, tokens: Tokens, allow: tuple[str, ...],
                 proxies: tuple[str, ...]) -> None:  # fmt: skip
        self.app, self.tokens = app, tokens
        self.allow = [ipaddress.ip_network(a, strict=False) for a in allow]
        self.proxies = [ipaddress.ip_network(p, strict=False) for p in proxies]

    @staticmethod
    def _address(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
        try:
            address = ipaddress.ip_address(text.strip())
        except ValueError:
            return None
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            return address.ipv4_mapped
        return address

    def allowed(self, scope: Scope) -> bool:
        """Whether the caller may connect: this machine itself, or an address in the
        allow-list. From one of the site's NGINX servers or from this machine (an NGINX
        beside the API), the caller is the last address that NGINX saw (its
        X-Forwarded-For), and only the allow-list admits it: a forwarded loopback
        address is a claim, not this machine."""
        peer = scope.get("client")
        address = None if peer is None else self._address(peer[0])
        if address is None:
            return False
        if address.is_loopback or any(address in p for p in self.proxies):
            forwarded = Headers(scope=scope).get("x-forwarded-for")
            if forwarded:
                caller = self._address(forwarded.split(",")[-1])
                return caller is not None and any(caller in n for n in self.allow)
        return address.is_loopback or any(address in n for n in self.allow)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if not self.allowed(scope):
            await JSONResponse({"detail": "not from this network"}, 403)(scope, receive, send)
            return
        auth = Headers(scope=scope).get("authorization", "")
        kind, _, secret = auth.partition(" ")
        token = await run_in_threadpool(self.tokens.check, secret.strip()) \
            if kind.lower() == "bearer" else None  # fmt: skip
        if token is None:
            response = JSONResponse({"detail": "a valid token is needed"}, 401,
                                    headers={"WWW-Authenticate": "Bearer"})  # fmt: skip
            await response(scope, receive, send)
            return
        scope[SCOPE_USER] = token
        await self.app(scope, receive, send)


def mount_mcp(app: FastAPI, server: MCPServer, tokens: Tokens, *, allow: tuple[str, ...] = (),
              proxies: tuple[str, ...] = ()) -> None:  # fmt: skip
    """Serve ``server`` at :data:`PATH` on ``app``: stateless Streamable HTTP with JSON
    answers, behind the allow-list and the token check. A session manager runs with the
    app (its lifespan); a manager runs once, so each start of the app makes its own."""

    def start() -> StreamableHTTPSessionManager:
        # The API's own layers check the Host and Origin headers; one check is enough.
        server.streamable_http_app(
            stateless_http=True, json_response=True, max_request_body_size=MAX_BODY,
            transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        )  # fmt: skip
        return server.session_manager

    async def handle(scope: Scope, receive: Receive, send: Send) -> None:
        await server.session_manager.asgi_app(scope, receive, send)

    endpoint = _Gate(handle, tokens, allow, proxies)
    app.router.routes.append(Route(PATH, endpoint, methods=["GET", "POST", "DELETE"]))
    outer = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(a: Any) -> AsyncIterator[Any]:
        async with outer(a) as state, start().run():
            yield state

    app.router.lifespan_context = lifespan


def mount_tokens(
    app: FastAPI,
    tokens: Tokens,
    log: AuditLog,
    *,
    user_of: Callable[[Request], User],
    sees_all: Callable[[User], bool],
) -> None:
    """``/mcp-tokens``: a user issues, lists and removes their agents' tokens; an
    administrator lists and removes anyone's. ``user_of`` gives the request's user."""

    @app.post("/mcp-tokens", status_code=status.HTTP_201_CREATED)
    def token_issue(body: TokenIn, request: Request) -> dict[str, object]:
        """A new token, shown this once."""
        user = user_of(request)
        try:
            secret, token = tokens.issue(user, body)
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        log.record(user.name, "mcp.token.issued", subject={"grant": token.id},
                   detail={"name": token.name, "expires_at": token.expires_at})  # fmt: skip
        return {"token": secret, **token.view()}

    @app.get("/mcp-tokens")
    def token_list(request: Request) -> list[dict[str, object]]:
        user = user_of(request)
        return [t.view() for t in tokens.store.tokens(None if sees_all(user) else user.name)]

    @app.delete("/mcp-tokens/{token_id}", status_code=status.HTTP_204_NO_CONTENT)
    def token_remove(token_id: Annotated[str, PathParam(pattern=r"^[0-9a-f]{32}$")],
                     request: Request) -> None:  # fmt: skip
        user = user_of(request)
        mine = tokens.store.tokens(None if sees_all(user) else user.name)
        if not any(t.id == token_id for t in mine) or not tokens.store.remove(token_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no token {token_id}")
        log.record(user.name, "mcp.token.removed", subject={"grant": token_id})


__all__ = ["PATH", "ImageRef", "Sources", "build_server", "camera_for", "mount_mcp",
           "mount_tokens"]  # fmt: skip
