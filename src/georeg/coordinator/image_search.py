"""The image search routes (SRS FR-SRC-001 to 004): every signed-in user searches the
saved STAC catalogues, sees footprints and previews, and downloads a held product into the
downloads folder, from where it is added to a mission like any other image.

A catalogue is used once an administrator acknowledged its terms (FR-CON-007). A product is
downloaded only from a catalogue marked as listing held products, never ordered
(FR-SRC-003), into ``<downloads>/<user>/<collection>/<item>/`` with its licence tag in
``georeg-licence.json`` (FR-SRC-004), which the register stage reads with the product's
own metadata. Downloads run in the background, two at a time, into a hidden folder renamed
when whole; the list is kept in memory, so a coordinator restarted mid-download forgets
it, and the product is downloaded again from the start. Every search,
preview, download and its end is in the audit log.
"""

from __future__ import annotations

import logging
import queue
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Final, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from georeg.audit import AuditLog
from georeg.connectors import image_search
from georeg.connectors.http import ConnectorError, ServiceClient
from georeg.connectors.image_search import SearchRequest, folder_name
from georeg.connectors.inside import Networks, transport
from georeg.connectors.library import SavedConnection
from georeg.connectors.reference import Catalogue, Layer, OneAtlasLayer
from georeg.connectors.stac import StacItem
from georeg.coordinator.connections import ConnectionId
from georeg.coordinator.references import OrthoRefusedError, References
from georeg.jobs.storage import StorageError, StorageRoots

#: The most search results kept for their previews.
MAX_RECENT: Final = 20_000
LAYER: Final = TypeAdapter(Layer)
#: Downloads run at once; the most kept in the list (the oldest ended ones go first).
WORKERS: Final = 2
MAX_KEPT: Final = 1000

Text = Annotated[str, Field(min_length=1, max_length=300)]


@dataclass(frozen=True, slots=True)
class DownloadsFolder:
    """Where held products are downloaded (``serve --downloads``), and the most one
    product may take."""

    stored: str
    max_bytes: int


class DownloadIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    connection: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    collection: Text
    item: Text


@dataclass(slots=True)
class Download:
    id: str
    owner: str
    connection: str
    collection: str
    item: str
    folder: str
    state: Literal["queued", "running", "done", "failed"] = "queued"
    bytes: int = 0
    files: list[str] = field(default_factory=list)
    error: str | None = None
    queued_at: float = field(default_factory=time.time)


class Recent:
    """The items recent searches found, as their catalogues gave them: a preview reads
    its picture's address here (a OneAtlas archive item cannot be read again by its ID).
    Thread-safe; the oldest go first."""

    def __init__(self, most: int = MAX_RECENT) -> None:
        self._most = most
        self._lock = threading.Lock()
        self._items: OrderedDict[tuple[str, str, str], StacItem] = OrderedDict()

    def keep(self, cid: str, found: list[StacItem]) -> None:
        with self._lock:
            for i in found:
                key = (cid, i.collection or "", i.id)
                self._items[key] = i
                self._items.move_to_end(key)
            while len(self._items) > self._most:
                self._items.popitem(last=False)

    def get(self, cid: str, collection: str, item: str) -> StacItem | None:
        with self._lock:
            return self._items.get((cid, collection, item))


class Downloads:
    """The background downloads; thread-safe."""

    def __init__(
        self,
        open_catalogue: Callable[[str], tuple[SavedConnection, Catalogue]],
        roots: StorageRoots,
        folder: DownloadsFolder,
        *,
        site: Networks | None,
        record: Callable[..., None],
    ) -> None:
        self._open = open_catalogue
        self._roots = roots
        self._folder = folder
        self._site = site
        self._record = record
        self._lock = threading.Lock()
        self._starting = threading.Lock()
        self._kept: dict[str, Download] = {}
        self._queue: queue.SimpleQueue[Download] = queue.SimpleQueue()
        for n in range(WORKERS):  # daemons: a download never holds the coordinator's exit
            threading.Thread(target=self._work, name=f"georeg-download-{n}", daemon=True).start()

    def _work(self) -> None:
        while True:
            self._run(self._queue.get())

    def start(self, owner: str, cid: str, collection: str, item: str) -> Download:
        """Queue the download of ``item``; ValueError when it may not be downloaded or is
        already there."""
        self._held(cid)
        stored = self._folder_of(owner, collection, item)
        d = Download(uuid.uuid4().hex, owner, cid, collection, item, stored)
        with self._lock:  # a download ending renames its folder under this lock
            if self._roots.resolve(stored).exists():
                raise ValueError(f"already downloaded to {stored}")
            if any(k.folder == stored and k.state in ("queued", "running")
                   for k in self._kept.values()):  # fmt: skip
                raise ValueError(f"already downloading to {stored}")
            self._kept[d.id] = d
            self._trim()
        self._queue.put(d)
        return d

    def _held(self, cid: str) -> tuple[SavedConnection, Catalogue]:
        saved, layer = self._open(cid)
        if not layer.held:
            raise ValueError("this catalogue is for search only: it does not list products "
                             "the account holds, so nothing is downloaded from it")  # fmt: skip
        return saved, layer

    def _trim(self) -> None:
        ended = [k for k in self._kept.values() if k.state in ("done", "failed")]
        for k in sorted(ended, key=lambda k: k.queued_at)[: max(len(self._kept) - MAX_KEPT, 0)]:
            del self._kept[k.id]

    def _run(self, d: Download) -> None:
        d.state = "running"
        out = self._roots.resolve(d.folder)
        # Written under a hidden name (the folder browser leaves it out), renamed once
        # whole; one left by a stopped coordinator is replaced (start allows one at a time).
        part = out.with_name(f".{out.name}.part")
        t0 = time.perf_counter()
        error = ""
        try:
            saved, layer = self._held(d.connection)
            conn = saved.source.connection
            shutil.rmtree(part, ignore_errors=True)
            with ServiceClient(conn, transport=transport(conn, self._site)) as client:
                found = image_search.item(client, layer, d.collection, d.item)
                d.files = image_search.download(
                    client, found, part, catalogue=saved.name, max_bytes=self._folder.max_bytes,
                    progress=lambda n: setattr(d, "bytes", n))  # fmt: skip
            with self._lock:
                part.rename(out)
                d.state = "done"
        except (ConnectorError, ValueError) as exc:
            error = str(exc)
        except OSError:
            error = "the downloads folder cannot be written"
        except Exception:  # pragma: no cover (a bug)
            logging.getLogger(__name__).exception("download %s", d.id)
            error = "the download stopped"
        if d.state != "done":  # never left half full; cleared before it shows as failed
            shutil.rmtree(part, ignore_errors=True)
            d.state, d.error = "failed", error
        self._record(d.owner, "image.download", "ok" if d.state == "done" else "failed",
                     subject={"connection_id": d.connection, "item": d.item},
                     detail={"collection": d.collection, "folder": d.folder, "bytes": d.bytes,
                             "files": len(d.files), "error": d.error},
                     duration_ms=(time.perf_counter() - t0) * 1000)  # fmt: skip

    def fetch(self, owner: str, cid: str, collection: str, item: str) -> Download:
        """``item`` in the downloads folder, however it gets there: already whole there, on
        its way, or queued now. ValueError as :meth:`start`."""
        with self._starting:  # two callers never both start it
            now = self.now(owner, cid, collection, item)
            if now is not None and now.state != "failed":
                return now
            return self.start(owner, cid, collection, item)

    def now(self, owner: str, cid: str, collection: str, item: str) -> Download | None:
        """Where ``item``'s download stands: done when its folder is there, whoever asked;
        None when nothing is known of it (never asked for, or before a restart)."""
        stored = self._folder_of(owner, collection, item)
        with self._lock:
            if self._roots.resolve(stored).exists():
                return Download(uuid.uuid4().hex, owner, cid, collection, item, stored, "done")
            mine = [d for d in self._kept.values() if d.folder == stored]
        return max(mine, key=lambda d: d.queued_at, default=None)

    def _folder_of(self, owner: str, collection: str, item: str) -> str:
        return "/".join((self._folder.stored.rstrip("/"), folder_name(owner),
                         folder_name(collection), folder_name(item)))  # fmt: skip

    def list(self, owner: str | None) -> list[Download]:
        """Every download of ``owner`` (None: everyone's), newest first."""
        with self._lock:
            found = [d for d in self._kept.values() if owner is None or d.owner == owner]
        return sorted(found, key=lambda d: d.queued_at, reverse=True)

    def get(self, did: str, owner: str | None) -> Download | None:
        with self._lock:
            d = self._kept.get(did)
        return d if d is not None and (owner is None or d.owner == owner) else None


@dataclass(frozen=True, slots=True)
class Archive:
    """The image catalogues as the workflows use them (:mod:`georeg.workflow`)."""

    #: The items of a search, whether there may be more, and whether they may be downloaded.
    #: ValueError (the request, the connection) or ConnectorError (the catalogue).
    find: Callable[[SearchRequest], tuple[list[StacItem], bool, bool]]
    #: None: downloads are off.
    downloads: Downloads | None


def mount_image_search(  # noqa: PLR0915 (the routes, a few statements each)
    app: FastAPI,
    refs: References,
    log: AuditLog,
    *,
    roots: StorageRoots,
    downloads: DownloadsFolder | None,
    site: Networks | None,
    actor: Callable[[Request], str],
    owner_of: Callable[[Request], str | None],
) -> Archive:
    """Add the routes, and give the catalogues to the workflows. ``downloads``: the stored
    folder held products go to (None: search only); ``owner_of`` is the user whose
    downloads a request sees (None: all)."""

    recent = Recent()

    def catalogue(cid: str) -> tuple[SavedConnection, Catalogue]:
        try:
            saved = refs.connection(cid)
        except OrthoRefusedError as exc:
            raise ValueError(str(exc)) from None
        if not isinstance(saved.source.layer, Catalogue):
            raise ValueError(f"{saved.name} is a map service, not an image catalogue")
        return saved, saved.source.layer

    def opened(cid: str) -> tuple[SavedConnection, Catalogue]:
        try:
            return catalogue(cid)
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None

    def client(saved: SavedConnection) -> ServiceClient:
        conn = saved.source.connection
        return ServiceClient(conn, retries=1, transport=transport(conn, site))

    jobs = None if downloads is None else Downloads(catalogue, roots, downloads, site=site,
                                                    record=log.record)  # fmt: skip

    def find(req: SearchRequest) -> tuple[list[StacItem], bool, bool]:
        saved, layer = catalogue(req.connection)
        with client(saved) as c:
            found, cut = image_search.search_whole(c, layer, req)
        recent.keep(req.connection, found)
        return found, cut, layer.held and jobs is not None

    @app.get("/image-search/catalogues")
    def image_search_catalogues() -> dict[str, Any]:
        """The image catalogues, by name, and whether products may be downloaded."""
        found = [{"id": k.id, "name": k.body["name"], "held": layer.held and jobs is not None,
                  "terms_acknowledged": k.terms_acknowledged_by is not None}
                 for k in refs.store.all()
                 if isinstance(layer := LAYER.validate_python(k.body["source"]["layer"]),
                               Catalogue)]  # fmt: skip
        return {"catalogues": found, "downloads": jobs is not None}

    @app.post("/image-search")
    def image_search_run(body: SearchRequest, request: Request) -> dict[str, Any]:
        saved, layer = opened(body.connection)
        t0 = time.perf_counter()
        try:
            with client(saved) as c:
                found = list(image_search.search(c, layer, body))
            recent.keep(body.connection, found)
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
        except ConnectorError as exc:
            log.record(actor(request), "image.search", "failed",
                       subject={"connection_id": body.connection},
                       detail={"error": str(exc)})  # fmt: skip
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from None
        held = layer.held and jobs is not None
        log.record(actor(request), "image.search", subject={"connection_id": body.connection},
                   detail={"found": len(found), "bbox": body.bbox,
                           "polygon": body.intersects is not None,
                           "dates": [body.start and str(body.start),
                                     body.end and str(body.end)]},
                   duration_ms=(time.perf_counter() - t0) * 1000)  # fmt: skip
        return {"catalogue": saved.name, "downloads": held,
                "items": [image_search.summary(i, held=held) for i in found]}  # fmt: skip

    @app.get("/image-search/{cid}/preview")
    def image_search_preview(
        cid: ConnectionId,
        collection: Annotated[str, Query(min_length=1, max_length=300)],
        item: Annotated[str, Query(min_length=1, max_length=300)],
        request: Request,
    ) -> Response:
        saved, layer = opened(cid)
        known = recent.get(cid, collection, item)
        if known is None and isinstance(layer, OneAtlasLayer):  # read only from a search
            why = "not among the recent results: search again to see its preview"
            raise HTTPException(status.HTTP_404_NOT_FOUND, why)
        try:
            with client(saved) as c:
                pic = image_search.preview(
                    c, known or image_search.item(c, layer, collection, item)
                )
        except ConnectorError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from None
        log.record(actor(request), "image.preview", subject={"connection_id": cid, "item": item})
        return Response(pic.content, media_type=pic.media_type,
                        headers={"Cache-Control": "private, max-age=3600"})  # fmt: skip

    def need_downloads() -> Downloads:
        if jobs is None:
            why = "downloads are off: serve --downloads names their folder"
            raise HTTPException(status.HTTP_409_CONFLICT, why)
        return jobs

    @app.post("/image-search/downloads", status_code=status.HTTP_202_ACCEPTED)
    def image_search_download(body: DownloadIn, request: Request) -> dict[str, Any]:
        d = need_downloads()
        who = actor(request)
        try:
            started = d.start(who, body.connection, body.collection, body.item)
        except (ValueError, StorageError) as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        log.record(who, "image.download_start",
                   subject={"connection_id": body.connection, "item": body.item},
                   detail={"collection": body.collection, "folder": started.folder})  # fmt: skip
        return asdict(started)

    @app.get("/image-search/downloads")
    def image_search_downloads(request: Request) -> list[dict[str, Any]]:
        return [asdict(d) for d in need_downloads().list(owner_of(request))]

    @app.get("/image-search/downloads/{did}")
    def image_search_download_get(did: ConnectionId, request: Request) -> dict[str, Any]:
        d = need_downloads().get(did, owner_of(request))
        if d is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no download {did}")
        return asdict(d)

    return Archive(find, jobs)
