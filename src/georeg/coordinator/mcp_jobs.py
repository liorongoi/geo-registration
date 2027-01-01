"""The MCP server's job tools (SRS FR-MCP-001, FR-MCP-002): what an agent needs to run a
job as the user who issued its token, through the same queue, order and rules as the
app's own screens.

- ``list_connectors``: the saved map-service connections (names and kinds; never a URL
  or a secret, FR-MCP-003);
- ``list_folder``: the storage roots, or a folder's subfolders and files;
- ``image_info``: images' size, RPC, sensor metadata and footprint;
- ``submit_job``: a mission (whole images, or areas as GeoJSON) for the user;
- ``list_jobs``, ``job_status``, ``cancel_job``: the user's own jobs;
- ``job_results``: each finished image's grade and its result files;
- ``fetch_result``: one result file (a corrected RPC, a QA JSON);
- ``job_report``: one image's PDF report, made as the app makes it.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final
from urllib.parse import quote

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import BlobResourceContents, EmbeddedResource, TextResourceContents, ToolAnnotations
from pydantic import Field, GetJsonSchemaHandler, ValidationError
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema
from rasterio.errors import RasterioError

from georeg.coordinator.browse import inside, list_folder
from georeg.coordinator.footprints import footprints
from georeg.coordinator.review import load_qa
from georeg.coordinator.tokens import McpToken
from georeg.jobs.mission import Mission, StoredPath
from georeg.jobs.model import JOB_ACTIVE, PROVISIONAL, JobStatus
from georeg.jobs.orchestrator import JobStateError, Orchestrator, UnknownJobError
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.parsers.metadata import read_metadata
from georeg.parsers.rpc import open_image, read_rpc
from georeg.transforms import TransformError

#: The most images one ``image_info`` call looks at.
MAX_INFO: Final = 50
#: The largest file ``fetch_result`` returns, bytes.
MAX_FETCH: Final = 20_000_000
#: What ``fetch_result`` returns: results an agent reads, never image pixels (FR-XFM-007).
FETCHED: Final = {".rpb": "text/plain", ".rpc": "text/plain", ".txt": "text/plain",
                  ".json": "application/json", ".pdf": "application/pdf",
                  ".xml": "application/xml"}  # fmt: skip


class RefusedError(ValueError):
    """A job tool's refusal, in words the agent can act on."""


@dataclass(frozen=True, slots=True)
class JobSources:
    """The API's own rules and queue, for the job tools."""

    orchestrator: Orchestrator
    roots: StorageRoots
    #: Whether the token's user may see the job.
    sees_job: Callable[[McpToken, JobStatus], bool]
    #: Whether the token's user may read the stored path.
    may_read: Callable[[McpToken, str], bool]
    #: Queue a mission (its owner the token's user; the API's checks), with the agent's
    #: retry key or None: its job id, or RefusedError.
    submit: Callable[[Mission, str | None], str]
    #: One finished image's PDF report (the job, the unit), as the app makes it; or
    #: RefusedError.
    report: Callable[[JobStatus, str], bytes]
    #: The saved connections, as any user sees them.
    connections: Callable[[], list[dict[str, Any]]]


#: The mission's fields the coordinator sets, whatever an agent sends: not offered to one.
_NOT_OFFERED: Final = ("owner", "marking", "match_batches")
#: What an agent is told about each field of a mission it may send.
_FIELDS: Final = {
    "images": "The images to register, each by its stored path (root:relative/path), as "
              "list_folder_contents gives it.",
    "ortho": "The reference orthophoto's stored path. Null with ortho_connection, or to adjust "
             "two or more overlapping images to each other alone (graded C at best).",
    "ortho_connection": "Instead of an orthophoto file: the id of a saved map-service "
                        "connection, from list_connectors. Give ortho as null with it.",
    "dem": "The height tiles' stored paths. Leave out to use the site's own heights.",
    "geoid": "The geoid grid's stored path, when the heights in dem are above the geoid. Only "
             "with dem.",
    "output": "The folder for the results, as a stored path; the job makes its own folder in it.",
    "target_ce90_m": "The accuracy wanted: CE90 against the orthophoto, in metres.",
    "vendor_ce90_m": "The supplier's stated CE90 in metres. Needed here, or for every image.",
    "route": "Where the images are matched. Leave out to let georeg choose.",
    "matcher": "The matcher's name. Leave out to let georeg choose.",
    "ortho_export": "Also write an orthorectified copy of each image, in the CRS given here.",
    "adjustment": "image: each image on its own; joint: all together. Leave out for joint with "
                  "several images.",
    "gcps": "Ground control points measured by hand (a CSV file's stored path).",
    "aoi": "Only these areas instead of the whole images, each a GeoJSON geometry in WGS 84 (lon, "
           "lat). Needs an orthophoto.",
}  # fmt: skip


class _MissionSchema:
    """Shows a tool's ``mission`` argument to agents as the mission it must be: the schema
    of :class:`Mission` itself, so the two cannot differ. The argument stays a plain
    object, which the tool checks, so that what does not fit is refused in its words."""

    def __get_pydantic_json_schema__(
        self, _core: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        ref = handler(Mission.__pydantic_core_schema__)
        mission = handler.resolve_ref_schema(ref)
        mission["description"] = "A geo-registration mission."
        fields = mission["properties"]
        for name in _NOT_OFFERED:
            del fields[name]
        for name, field in fields.items():
            field["description"] = _FIELDS[name]
        mission["required"] = [n for n in mission["required"] if n in fields]
        # An image left unnamed takes its file's name, before the model's own checks.
        image = handler.resolve_ref_schema(fields["images"]["items"])
        image["required"] = ["path"]
        return ref


#: Where the MCP endpoint's gate puts the caller's token, in the request's scope.
SCOPE_USER: Final = "mcp_token"


def token_of(ctx: Context) -> McpToken:
    """The token of the agent calling a tool (the endpoint's gate checked it)."""
    token: McpToken = ctx.request_context.request.scope[SCOPE_USER]  # type: ignore[union-attr]
    return token


def _job_view(s: JobStatus) -> dict[str, Any]:
    return {"job_id": s.job_id, "state": str(s.state), "paused": s.paused,
            "submitted_at": s.submitted_at,
            "position": s.position, "progress": round(s.progress, 4),
            "images": [{"name": i.name, "state": str(i.state), "progress": round(i.progress, 4),
                        "message": i.message} for i in s.images],
            "events": list(s.events[-50:])}  # fmt: skip


#: The hints of a tool that only reads.
READ_ONLY: Final = ToolAnnotations(read_only_hint=True, idempotent_hint=True,
                                   open_world_hint=False)  # fmt: skip


def refusing[T](fn: Callable[[], T]) -> T:
    """``fn()``, its refusal (RefusedError, TransformError) passed to the agent as the
    tool's error text."""
    try:
        return fn()
    except (RefusedError, TransformError) as exc:
        raise ToolError(str(exc)) from None


def _image(path: Path, stored: str) -> dict[str, Any]:
    out: dict[str, Any] = {"path": stored}
    try:
        with open_image(path) as src:
            out |= {"lines": src.height, "samples": src.width, "bands": src.count}
            try:
                read_rpc(path, src)
                out["rpc"] = True
            except ValueError:
                out["rpc"] = False
            md = read_metadata(src)
        out["metadata"] = {
            "satellite": md.satellite,
            "acquired": md.acquired.isoformat() if md.acquired else None,
            "off_nadir_deg": md.off_nadir_deg, "incidence_deg": md.incidence_deg,
            "sun_elevation_deg": md.sun_elevation_deg, "gsd_m": md.gsd_m,
            "bands": list(md.bands) if md.bands else None,
        }  # fmt: skip
    except (RasterioError, OSError, ValueError):  # their messages name this machine's folders
        return {"path": stored, "error": "cannot be read as an image"}
    ring = footprints({stored: path})[stored]
    out["footprint"] = ring if isinstance(ring, list) else None
    return out


def add_job_tools(server: MCPServer, s: JobSources) -> None:  # noqa: PLR0915 (one tool each)
    """Add the job tools to ``server``."""

    def own_job(token: McpToken, job_id: str) -> JobStatus:
        job_id = job_id.lower()
        try:
            job = s.orchestrator.status(job_id)
        except UnknownJobError:
            raise RefusedError(f"no job {job_id}") from None
        if not s.sees_job(token, job):
            raise RefusedError(f"no job {job_id}")
        return job

    def readable(token: McpToken, stored: str) -> Path:
        """The file ``stored`` names, when the token's user may read it: checked again
        where a link leads, which must stay in the same root."""
        if not s.may_read(token, stored):
            raise RefusedError(f"no file {stored}")
        root = stored.partition(":")[0]
        try:
            path = s.roots.resolve(stored)
            base = s.roots.folder(root).resolve()
            real = path.resolve(strict=True)
        except StorageError as exc:
            raise RefusedError(str(exc)) from None
        except (OSError, RuntimeError):  # missing, or a link loop
            raise RefusedError(f"no file {stored}") from None
        if not inside(real, base) or not s.may_read(
            token, f"{root}:{real.relative_to(base).as_posix()}"
        ):
            raise RefusedError(f"no file {stored}")
        return real

    @server.tool(annotations=READ_ONLY)
    def list_connectors() -> dict[str, Any]:
        """The map-service connections an administrator saved (reference orthophotos):
        each one's id, name and kind. Their addresses and sign-in stay in the app."""
        return {"connections": s.connections()}

    @server.tool(annotations=READ_ONLY)
    def list_folder_contents(
        ctx: Context, path: Annotated[str, Field(max_length=2000)] = ""
    ) -> dict[str, Any]:
        """The storage roots (``path`` empty), or the subfolders and files of a folder
        given as a stored path (``root:`` or ``root:a/b``), with each file's kind (raw
        image with its RPC, image, height model, RPC, GCP file)."""

        def run() -> dict[str, Any]:
            if not path:
                return {"roots": list(s.roots.names)}
            root, _, rel = path.partition(":")
            if rel:
                readable(token_of(ctx), path)
            try:
                return dict(list_folder(s.roots, root, rel))
            except StorageError as exc:
                raise RefusedError(str(exc)) from None
            except OSError:  # its message names this machine's folders
                raise RefusedError(f"no folder {path}") from None

        return refusing(run)

    @server.tool(annotations=READ_ONLY)
    def image_info(
        paths: Annotated[list[StoredPath], Field(min_length=1, max_length=MAX_INFO)],
        ctx: Context,
    ) -> dict[str, Any]:
        """Each image's size, whether it has an RPC, its sensor metadata (satellite,
        time, view and sun angles, GSD, bands) and its footprint (WGS 84 lon, lat ring)."""
        token = token_of(ctx)
        out = []
        for stored in paths:
            try:
                out.append(_image(readable(token, stored), stored))
            except RefusedError as exc:
                out.append({"path": stored, "error": str(exc)})
        return {"images": out}

    @server.tool()
    def submit_job(
        mission: Annotated[dict[str, Any], _MissionSchema()],
        ctx: Context,
        request_key: Annotated[
            str | None,
            Field(pattern=r"^[\w-]{16,64}$",
                  description="A new random text of your own for each job you want. If an answer "
                  "is lost, send the same mission with the same key: you get the job it made, "
                  "not a second one."),
        ] = None,
    ) -> dict[str, Any]:  # fmt: skip
        """Queue a geo-registration job as you, the token's user: the same mission the
        app's submission screen sends. The owner is always you. Give a ``request_key``, so
        that sending it again is safe. Returns the job id; follow it with job_status."""

        def run() -> dict[str, Any]:
            token = token_of(ctx)
            try:
                m = Mission.model_validate({**mission, "owner": token.owner})
            except ValidationError as exc:
                why = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                                for e in exc.errors(include_input=False)[:10])  # fmt: skip
                raise RefusedError(f"the mission does not fit: {why}") from None
            return {"job_id": s.submit(m, request_key)}

        return refusing(run)

    @server.tool(annotations=READ_ONLY)
    def list_jobs(ctx: Context) -> dict[str, Any]:
        """Your jobs, newest first: state, place in the queue and progress."""
        token = token_of(ctx)
        mine = [j for j in s.orchestrator.jobs() if s.sees_job(token, j)]
        mine.sort(key=lambda j: -j.submitted_at)
        return {"jobs": [{k: v for k, v in _job_view(j).items() if k != "events"}
                         for j in mine[:200]]}  # fmt: skip

    @server.tool(annotations=READ_ONLY)
    def job_status(job_id: Annotated[str, Field(max_length=64)], ctx: Context) -> dict[str, Any]:
        """One of your jobs: its state, place in the queue, each image's progress and step,
        and the decisions and warnings logged for it."""
        return refusing(lambda: _job_view(own_job(token_of(ctx), job_id)))

    @server.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True,
                                              open_world_hint=False))  # fmt: skip
    def cancel_job(job_id: Annotated[str, Field(max_length=64)], ctx: Context) -> dict[str, Any]:
        """Stop one of your jobs: nothing more of it runs; what it finished stays."""

        def run() -> dict[str, Any]:
            job = own_job(token_of(ctx), job_id)
            refused: JobStateError | None = None
            try:
                s.orchestrator.stop(job.job_id)
            except JobStateError as exc:
                refused = exc
            now = s.orchestrator.status(job.job_id)
            if refused is not None and now.state in JOB_ACTIVE:  # not ended: really refused
                raise RefusedError(str(refused))
            return _job_view(now)

        return refusing(run)

    @server.tool(annotations=READ_ONLY)
    def job_results(job_id: Annotated[str, Field(max_length=64)], ctx: Context) -> dict[str, Any]:
        """Each image (or image area) of one of your jobs: whether it has results yet,
        its grade, CE90, and its result files as stored paths: the corrected RPC and the
        QA JSON for fetch_result; the image clip and orthophoto to name in other tools (their
        pixels are not sent). ``report``: job_report can make its PDF report."""

        def run() -> dict[str, Any]:
            job = own_job(token_of(ctx), job_id)
            try:
                mission = Mission.model_validate_json(s.orchestrator.payload(job.job_id))
            except ValueError:
                raise RefusedError("the job is not a mission: it has no results") from None
            try:
                output = s.roots.resolve(mission.output) / job.job_id
            except StorageError:
                raise RefusedError("the job's output folder cannot be read") from None
            return {"job_id": job.job_id, "state": str(job.state),
                    "images": [unit_results(output, u.name, s.roots)
                               for u in mission.units()]}  # fmt: skip

        return refusing(run)

    @server.tool(annotations=READ_ONLY)
    def fetch_result(path: StoredPath, ctx: Context) -> EmbeddedResource:
        """One result file, by the stored path job_results gave: a corrected RPC (.RPB,
        _RPC.TXT, .XML), a QA JSON or a PDF report. Image files are not sent."""

        def run() -> EmbeddedResource:
            def kind(name: str) -> str | None:
                return next((m for end, m in FETCHED.items() if name.lower().endswith(end)),
                            None)  # fmt: skip

            refused = RefusedError(f"{path} is not a result file this tool sends "
                                   f"({', '.join(FETCHED)})")  # fmt: skip
            if (mime := kind(path)) is None:
                raise refused
            file = readable(token_of(ctx), path)
            if kind(file.name) != mime:  # a link to another kind of file
                raise refused
            try:
                with file.open("rb") as f:
                    data = f.read(MAX_FETCH + 1)
            except OSError:
                raise RefusedError(f"no file {path}") from None
            if len(data) > MAX_FETCH:
                raise RefusedError(f"{path} is over {MAX_FETCH // 1_000_000} MB")
            return _resource(f"georeg:///{quote(path, safe='')}", mime, data)

        return refusing(run)

    @server.tool(annotations=READ_ONLY)
    def job_report(
        job_id: Annotated[str, Field(max_length=64)],
        unit: Annotated[str, Field(max_length=300)],
        ctx: Context,
    ) -> EmbeddedResource:
        """One finished image's PDF report (``unit`` as job_results names it), made now
        as the app makes it, so its grade and log are the latest."""

        def run() -> EmbeddedResource:
            job = own_job(token_of(ctx), job_id)
            data = s.report(job, unit)
            uri = f"georeg:///jobs/{job.job_id}/{quote(unit, safe='')}/report.pdf"
            return _resource(uri, "application/pdf", data)

        return refusing(run)


def _resource(uri: str, mime: str, data: bytes) -> EmbeddedResource:
    """A file for the agent: a PDF as base64, any other as text."""
    if mime == "application/pdf":
        return EmbeddedResource(type="resource", resource=BlobResourceContents(
            uri=uri, mime_type=mime, blob=base64.b64encode(data).decode()))  # fmt: skip
    return EmbeddedResource(type="resource", resource=TextResourceContents(
        uri=uri, mime_type=mime, text=data.decode("utf-8", "replace")))  # fmt: skip


def unit_results(output: Path, unit: str, roots: StorageRoots) -> dict[str, Any]:
    """One image's results in the job's output folder ``output``."""
    folder = output / unit
    qa_path = folder / f"{unit}_qa.json"
    if not qa_path.is_file():
        qa_path = folder / PROVISIONAL / f"{unit}_qa.json"
    if not qa_path.is_file():
        return {"unit": unit, "results": False}
    try:
        qa = load_qa(qa_path)
    except (OSError, ValueError, UnicodeDecodeError):
        return {"unit": unit, "results": False, "error": "its QA JSON cannot be read"}
    grade = qa.get("grade")
    grade = grade.get("grade") if isinstance(grade, dict) else grade
    rpc = qa.get("rpc_out") or {}
    files: dict[str, Any] = {"qa": roots.store(qa_path)}
    found = {"rpc_rpb": rpc.get("rpb"), "rpc_native": rpc.get("native"),
             "image": rpc.get("image"), "clip": rpc.get("clip"),
             "ortho": qa.get("ortho_out")}  # fmt: skip
    for name, entry in found.items():
        if isinstance(entry, dict) and entry.get("path"):
            files[name] = entry["path"]
    job = qa.get("job") or {}
    return {"unit": unit, "results": True, "report": True,
            "provisional": qa.get("provisional") is True, "grade": grade,
            "ce90_m": qa.get("ce90_m"), "files": files,
            "exported_at": job.get("exported_at"), "licence": job.get("licence")}  # fmt: skip


__all__ = [
    "FETCHED",
    "MAX_FETCH",
    "READ_ONLY",
    "SCOPE_USER",
    "JobSources",
    "RefusedError",
    "add_job_tools",
    "refusing",
    "token_of",
    "unit_results",
]  # fmt: skip
