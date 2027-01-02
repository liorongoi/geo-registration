"""Mission workflows: a registration mission that runs by itself on images as they come.

A workflow is a mission without its images (the same job profile a watch folder has), where
its images come from, how often to look, and how its owner hears of results. It works in one
of four modes (Lior, 2 Jan 2027):

- ``folder``: a folder is watched; every image that arrives in it is taken.
- ``online``: an image catalogue (an online archive, or the site's own STAC database) is
  watched; every product that enters it over the area is taken.
- ``historic``: the catalogue is searched once, over given dates.
- ``hybrid``: the catalogue is searched from a past date up to now, then watched, with no
  end or until a date.

:class:`WorkflowService` checks each workflow every ``interval_s`` and takes each thing it
finds one step at a time: an item is ``found``, a catalogue's product is downloaded
(``downloading``), its images join the workflow's job (``running``) and the item ends ``done`` or
``failed``. A product that may not be downloaded ends ``listed``, with the reason. Movies and radar
images, which georeg cannot register, are ignored (Lior, 2 Jan 2027).

A workflow has one job: each image it finds is added to it (Lior, 2 Jan 2027), and is
registered there on its own, so that no result waits for another image or changes once it
is out. A job that is full (:class:`georeg.jobs.model.JobFullError`) is followed by another.

What is new in a catalogue is what a check finds that no check before it did: products often
enter an archive days after they were taken, so each check looks :data:`LOOKBACK` back.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Protocol

import numpy as np
import rasterio.features
from affine import Affine
from pydantic import AfterValidator, AwareDatetime, Field, model_validator

from georeg.connectors.http import ConnectorError
from georeg.connectors.image_search import SearchRequest, summary
from georeg.connectors.stac import StacItem
from georeg.jobs.mission import Mission, MissionModel, image_name
from georeg.jobs.model import IMAGE_ENDED, ImageState, JobFullError
from georeg.jobs.orchestrator import UnknownJobError
from georeg.jobs.storage import ROOT_NAME, StorageRoots, join, normalize, split
from georeg.localfile import LocalFile
from georeg.watch import Files, check_profile, has_rpc, list_tree, sha256_of

if TYPE_CHECKING:
    import pg8000.native

    from georeg.coordinator.image_search import Archive

_log = logging.getLogger(__name__)

MAX_WORKFLOWS: Final = 200
#: How far back each check of a watched catalogue looks, by the date a product was taken.
LOOKBACK: Final = timedelta(days=30)
#: The most products one search asks for, and the most searches one check makes: a search
#: that stops at a limit is split into two halves of its dates.
SEARCH_LIMIT: Final = 500
MAX_SEARCHES: Final = 64
#: How soon a folder is looked at again when files in it may still be arriving, seconds.
SETTLE_S: Final = 30.0
#: Products of one workflow downloaded at a time.
DOWNLOADING: Final = 4
#: The side of the grid the covered part of an area is measured on.
_GRID: Final = 512
#: A job's folder in its output folder is named by the job's id.
_JOB_FOLDER: Final = re.compile(r"[0-9a-f]{32}")


def _watched(folder: str) -> str:
    """A stored folder, which may be a storage root itself (``root:``): on one's own PC each
    folder added is a root."""
    root, sep, rel = folder.partition(":")
    return folder if sep and not rel and ROOT_NAME.fullmatch(root) else normalize(folder)


Mode = Literal["folder", "online", "historic", "hybrid"]
State = Literal["active", "paused", "stopped", "done"]
ItemState = Literal["found", "downloading", "running", "done", "failed", "listed", "duplicate"]
#: Items still on their way.
OPEN: Final = ("found", "downloading", "running")
#: Items that are results: their owner is told.
RESULTS: Final = ("done", "failed", "listed")


class CatalogueSearch(MissionModel):
    """Which of a catalogue's products a workflow takes."""

    #: The saved connection of the catalogue.
    connection: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    #: The area of interest: a GeoJSON Polygon or MultiPolygon, WGS 84.
    area: dict[str, Any]
    #: When the products were taken: from and until, with their time zone. ``historic``
    #: needs both, ``hybrid`` a start; without an end, a watch goes on until it is stopped.
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None
    max_cloud: Annotated[float, Field(ge=0, le=100)] | None = None
    #: How much of the area one product must cover, in percent: 100 is all of it.
    min_cover: Annotated[float, Field(ge=0, le=100)] = 0
    sensors: tuple[Annotated[str, Field(min_length=1, max_length=100)], ...] = Field(
        default=(), max_length=20
    )
    #: The most past products downloaded and registered, the newest first; the others are
    #: listed.
    max_past: Annotated[int, Field(ge=1, le=1000)] = 100

    @model_validator(mode="after")
    def _check(self) -> CatalogueSearch:
        self.request(None, None)  # the area and the limits, as a search has them
        from georeg.aoi import Aoi  # noqa: PLC0415 (the engine's: loaded when needed)

        Aoi.from_geojson(self.area).bounds()  # finite degrees, or ValueError
        if self.start and self.end and self.start >= self.end:
            raise ValueError("the start is not before the end")
        return self

    def request(self, start: date | None, end: date | None) -> SearchRequest:
        return SearchRequest(connection=self.connection, intersects=self.area, start=start,
                             end=end, max_cloud=self.max_cloud, data="eo",
                             sensors=self.sensors, limit=SEARCH_LIMIT)  # fmt: skip


class WorkflowIn(MissionModel):
    """A workflow as a user defines it."""

    name: Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f]+$")]
    mode: Mode
    #: The folder watched (``folder`` only), and whether what is already in it is taken too.
    folder: Annotated[str, AfterValidator(_watched)] | None = None
    existing: bool = False
    #: The catalogue and what is taken from it (every other mode).
    search: CatalogueSearch | None = None
    #: Seconds between checks for new data.
    interval_s: Annotated[int, Field(ge=30, le=30 * 86_400)] = 3600
    #: Whether a result also raises an alert in the app; it is always on the results screen.
    alert: bool = True
    #: The job profile: a mission without ``owner`` and ``images``.
    profile: dict[str, Any]

    @model_validator(mode="after")
    def _check(self) -> WorkflowIn:
        check_profile(self.profile)
        p = self.profile
        if p.get("ortho") is None and p.get("ortho_connection") is None:
            raise ValueError("a workflow needs an orthophoto: each image it finds is "
                             "registered to it on its own")  # fmt: skip
        if p.get("adjustment") == "joint" or p.get("gcps") is not None:
            raise ValueError("a workflow's images come one at a time: it has no joint "
                             "adjustment and no ground control points")  # fmt: skip
        if (self.mode == "folder") != (self.folder is not None):
            raise ValueError("a folder is named for the folder mode, and only for it")
        if (self.mode != "folder") != (self.search is not None):
            raise ValueError("every mode but the folder mode names a catalogue search")
        s = self.search
        if self.mode == "historic" and s and not (s.start and s.end):
            raise ValueError("a search of past data needs its start and its end")
        if self.mode == "hybrid" and s and not s.start:
            raise ValueError("past data, then new, needs the date to start from")
        if self.mode == "online" and s and s.start:
            raise ValueError("watching for new data has no start: use past data, then new")
        return self


@dataclass(frozen=True, slots=True)
class Workflow:
    id: str
    owner: str
    spec: WorkflowIn
    state: State = "active"
    created_at: float = 0.0
    checked_at: float | None = None
    #: When its last check that did not fail was (None: it has not begun). The next check of
    #: a catalogue looks back from it.
    looked_at: float | None = None
    #: Why the last check failed, or what it left out.
    error: str | None = None
    note: str | None = None
    #: Whether nothing is left to look for.
    searched: bool = False
    #: The job its images are added to (empty: none yet).
    job_id: str = ""

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "owner": self.owner, **self.spec.model_dump(mode="json"),
                "state": self.state, "created_at": self.created_at,
                "checked_at": self.checked_at, "error": self.error, "note": self.note,
                "job_id": self.job_id}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Item:
    id: str
    workflow_id: str
    #: What tells it from the workflow's others: a file's path, size and time, or a
    #: product's collection and ID.
    key: str
    name: str
    state: ItemState
    found_at: float
    #: The stored path of a file, or of a product's folder once it is downloaded.
    path: str | None = None
    #: A product: its collection and ID, and what the search showed of it.
    collection: str | None = None
    product: str | None = None
    info: dict[str, Any] = field(default_factory=dict)
    sha256: str | None = None
    job_id: str | None = None
    #: Its images in the job, as the review names them.
    units: tuple[str, ...] = ()
    reason: str | None = None
    ended_at: float | None = None
    #: Whether its owner has opened the results since it ended.
    seen: bool = False

    @property
    def takeable(self) -> bool:
        """Whether georeg could download and register this product now."""
        return bool(self.info.get("downloadable"))

    @property
    def retryable(self) -> bool:
        """Whether it may be taken again: it failed, or was listed past the limit."""
        return self.state == "failed" or (self.state == "listed" and self.takeable)

    def view(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__} | {"retryable": self.retryable}


def _key(product: StacItem) -> str:
    return f"{product.collection or ''}/{product.id}"


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- stores


class WorkflowStore(Protocol):
    def add(self, w: Workflow) -> None:
        """ValueError when its owner has one of its name, or there are too many."""
        ...

    def all(self) -> list[Workflow]: ...
    def get(self, wid: str) -> Workflow | None: ...
    def update(self, wid: str, change: Callable[[Workflow], Workflow]) -> Workflow | None:
        """Replace a workflow by ``change`` of what it is now, in one step; None: gone."""
        ...

    def leave(self, wid: str, keys: Iterable[str]) -> None:
        """Keep the (hashed) keys of what was there before the workflow began, which it
        leaves alone: apart from it, as they may be many."""
        ...

    def left(self, wid: str) -> set[str]: ...
    def remove(self, wid: str) -> bool:
        """Remove a workflow and its items (their jobs and files stay)."""
        ...

    def add_items(self, items: Sequence[Item]) -> None: ...
    def items(self, wid: str) -> list[Item]:
        """The newest found first."""
        ...

    def item(self, iid: str) -> Item | None: ...
    def of_job(self, job_id: str) -> list[Item]:
        """The items whose images are in the job."""
        ...

    def update_item(self, iid: str, change: Callable[[Item], Item]) -> Item | None: ...
    def open_items(self) -> list[Item]:
        """Every workflow's items still on their way, the first found first."""
        ...

    def has_sha256(self, wid: str, sha256: str) -> bool: ...
    def counts(self, wid: str | None = None) -> dict[str, dict[str, int]]:
        """For each workflow with items (or ``wid`` alone): how many are in each state, and
        how many results are ``unseen``."""
        ...

    def mark_seen(self, wid: str) -> None: ...


def _full() -> ValueError:
    return ValueError(f"at most {MAX_WORKFLOWS} workflows")


def _taken(name: str) -> ValueError:
    return ValueError(f"you already have a workflow named {name!r}")


def _unseen(i: Item) -> bool:
    return i.state in RESULTS and not i.seen


class MemoryWorkflowStore:
    """The store in memory: a restart empties it."""

    def __init__(self) -> None:
        self._workflows: dict[str, Workflow] = {}
        self._items: dict[str, dict[str, Item]] = {}  # by workflow, then by id
        self._left: dict[str, set[str]] = {}
        self._lock = threading.RLock()

    # What a store that outlasts a restart writes down, before the memory changes.

    def _keep(self, w: Workflow) -> None: ...
    def _keep_items(self, items: Sequence[Item]) -> None: ...
    def _keep_left(self, wid: str, keys: set[str]) -> None: ...
    def _forget(self, wid: str, items: Iterable[str]) -> None: ...

    def add(self, w: Workflow) -> None:
        with self._lock:
            if len(self._workflows) >= MAX_WORKFLOWS:
                raise _full()
            if any(k.owner == w.owner and k.spec.name == w.spec.name
                   for k in self._workflows.values()):  # fmt: skip
                raise _taken(w.spec.name)
            self._keep(w)
            self._workflows[w.id], self._items[w.id] = w, {}

    def all(self) -> list[Workflow]:
        with self._lock:
            return list(self._workflows.values())

    def get(self, wid: str) -> Workflow | None:
        with self._lock:
            return self._workflows.get(wid)

    def update(self, wid: str, change: Callable[[Workflow], Workflow]) -> Workflow | None:
        with self._lock:
            if (w := self._workflows.get(wid)) is None:
                return None
            self._keep(new := change(w))
            self._workflows[wid] = new
            return new

    def remove(self, wid: str) -> bool:
        with self._lock:
            if wid not in self._workflows:
                return False
            self._forget(wid, self._items[wid])
            del self._workflows[wid], self._items[wid]
            self._left.pop(wid, None)
            return True

    def leave(self, wid: str, keys: Iterable[str]) -> None:
        with self._lock:
            if wid in self._workflows:
                self._keep_left(wid, new := set(keys))
                self._left[wid] = new

    def left(self, wid: str) -> set[str]:
        with self._lock:
            return self._left.get(wid, set())

    def add_items(self, items: Sequence[Item]) -> None:
        with self._lock:
            mine = [i for i in items if i.workflow_id in self._workflows]  # not removed meanwhile
            self._keep_items(mine)
            for i in mine:
                self._items[i.workflow_id][i.id] = i

    def _every(self) -> list[Item]:
        with self._lock:
            return [i for items in self._items.values() for i in items.values()]

    def items(self, wid: str) -> list[Item]:
        with self._lock:
            mine = list(self._items.get(wid, {}).values())
        return sorted(mine, key=lambda i: i.found_at, reverse=True)

    def item(self, iid: str) -> Item | None:
        with self._lock:
            return next((items[iid] for items in self._items.values() if iid in items), None)

    def of_job(self, job_id: str) -> list[Item]:
        return [i for i in self._every() if i.job_id == job_id]

    def update_item(self, iid: str, change: Callable[[Item], Item]) -> Item | None:
        with self._lock:
            if (i := self.item(iid)) is None:
                return None
            self._keep_items([new := change(i)])
            self._items[i.workflow_id][iid] = new
            return new

    def open_items(self) -> list[Item]:
        return sorted((i for i in self._every() if i.state in OPEN), key=lambda i: i.found_at)

    def has_sha256(self, wid: str, sha256: str) -> bool:
        with self._lock:
            return any(i.sha256 == sha256 for i in self._items.get(wid, {}).values())

    def counts(self, wid: str | None = None) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for i in self._every():
            if wid in (None, i.workflow_id):
                n = out.setdefault(i.workflow_id, {"unseen": 0})
                n[i.state] = n.get(i.state, 0) + 1
                n["unseen"] += _unseen(i)
        return out

    def mark_seen(self, wid: str) -> None:
        with self._lock:
            new = [replace(i, seen=True) for i in self._items.get(wid, {}).values() if _unseen(i)]
            self._keep_items(new)
            self._items.get(wid, {}).update({i.id: i for i in new})

    def close(self) -> None:
        pass


class LocalWorkflowStore(MemoryWorkflowStore):
    """The store of a coordinator without a database: in memory, each change written to its
    own file."""

    def __init__(self, file: LocalFile) -> None:
        super().__init__()
        self._file = file
        found = sorted(map(_workflow_of, file.entries("workflow")), key=lambda w: w.created_at)
        self._workflows = {w.id: w for w in found}
        self._items = {w.id: {} for w in found}
        for i in map(_item_of, file.entries("workflow-item")):
            self._items.get(i.workflow_id, {})[i.id] = i
        self._left = {d["id"]: set(d["keys"]) for d in file.entries("workflow-left")}

    def _keep(self, w: Workflow) -> None:
        self._file.change("workflow", {w.id: _workflow_json(w)})

    def _keep_items(self, items: Sequence[Item]) -> None:
        if items:
            self._file.change("workflow-item", {i.id: asdict(i) for i in items})

    def _keep_left(self, wid: str, keys: set[str]) -> None:
        self._file.change("workflow-left", {wid: {"id": wid, "keys": sorted(keys)}})

    def _forget(self, wid: str, items: Iterable[str]) -> None:
        self._file.change("workflow-left", {}, [wid])
        self._file.change("workflow-item", {}, items)
        self._file.change("workflow", {}, [wid])


def _sql(states: Iterable[str]) -> str:
    return ", ".join(f"'{s}'" for s in states)  # this module's own words


class PostgresWorkflowStore:
    """The store in the queue's database: ``<schema>.workflows`` and
    ``<schema>.workflow_items``."""

    def __init__(self, connect: Callable[[], pg8000.native.Connection], schema: str) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._w = PgTable(connect, schema, "workflows", (_WORKFLOWS,))
        self._i = PgTable(connect, schema, "workflow_items", _ITEMS)

    def add(self, w: Workflow) -> None:
        with self._w.transaction() as run:
            run("SELECT pg_advisory_xact_lock(7311, hashtext(:k))",
                k=f"georeg.workflows.{self._w.schema}")  # fmt: skip
            [[n]] = run("SELECT count(*) FROM {t}")
            if n >= MAX_WORKFLOWS:
                raise _full()
            if run("SELECT 1 FROM {t} WHERE body->'spec'->>'name' = :n AND body->>'owner' = :o",
                   n=w.spec.name, o=w.owner):  # fmt: skip
                raise _taken(w.spec.name)
            run("INSERT INTO {t} (id, body) VALUES (:i, CAST(:b AS jsonb))", i=w.id,
                b=json.dumps(_workflow_json(w)))  # fmt: skip

    def all(self) -> list[Workflow]:
        rows = self._w.run("SELECT body FROM {t} ORDER BY seq", read=True)
        return [_workflow_of(r[0]) for r in rows]

    def get(self, wid: str) -> Workflow | None:
        rows = self._w.run("SELECT body FROM {t} WHERE id = :i", read=True, i=wid)
        return _workflow_of(rows[0][0]) if rows else None

    def update(self, wid: str, change: Callable[[Workflow], Workflow]) -> Workflow | None:
        with self._w.transaction() as run:
            rows = run("SELECT body FROM {t} WHERE id = :i FOR UPDATE", i=wid)
            if not rows:
                return None
            new = change(_workflow_of(rows[0][0]))
            run("UPDATE {t} SET body = CAST(:b AS jsonb) WHERE id = :i", i=wid,
                b=json.dumps(_workflow_json(new)))  # fmt: skip
            return new

    def leave(self, wid: str, keys: Iterable[str]) -> None:
        self._w.run("UPDATE {t} SET left_alone = CAST(:k AS jsonb) WHERE id = :i", i=wid,
                    k=json.dumps(sorted(keys)))  # fmt: skip

    def left(self, wid: str) -> set[str]:
        rows = self._w.run("SELECT left_alone FROM {t} WHERE id = :i", read=True, i=wid)
        found = rows[0][0] if rows else []
        return set(json.loads(found) if isinstance(found, str) else found)

    def remove(self, wid: str) -> bool:
        gone = bool(self._w.run("DELETE FROM {t} WHERE id = :i RETURNING id", i=wid))
        self._i.run("DELETE FROM {t} WHERE workflow_id = :w", w=wid)
        return gone

    def add_items(self, items: Sequence[Item]) -> None:
        if not items or self.get(items[0].workflow_id) is None:
            return
        with self._i.transaction() as run:
            for i in items:
                run("INSERT INTO {t} (id, workflow_id, sha256, state, seen, found_at, body) "
                    "VALUES (:i, :w, :h, :st, :se, :at, CAST(:b AS jsonb))",
                    i=i.id, w=i.workflow_id, h=i.sha256, st=i.state, se=i.seen,
                    at=i.found_at, b=json.dumps(asdict(i)))  # fmt: skip

    def items(self, wid: str) -> list[Item]:
        rows = self._i.run("SELECT body FROM {t} WHERE workflow_id = :w ORDER BY found_at DESC, "
                           "seq DESC", read=True, w=wid)  # fmt: skip
        return [_item_of(r[0]) for r in rows]

    def item(self, iid: str) -> Item | None:
        rows = self._i.run("SELECT body FROM {t} WHERE id = :i", read=True, i=iid)
        return _item_of(rows[0][0]) if rows else None

    def of_job(self, job_id: str) -> list[Item]:
        rows = self._i.run("SELECT body FROM {t} WHERE body->>'job_id' = :j", read=True, j=job_id)
        return [_item_of(r[0]) for r in rows]

    def update_item(self, iid: str, change: Callable[[Item], Item]) -> Item | None:
        with self._i.transaction() as run:
            rows = run("SELECT body FROM {t} WHERE id = :i FOR UPDATE", i=iid)
            if not rows:
                return None
            new = change(_item_of(rows[0][0]))
            run("UPDATE {t} SET state = :st, seen = :se, body = CAST(:b AS jsonb) WHERE id = :i",
                i=iid, st=new.state, se=new.seen, b=json.dumps(asdict(new)))  # fmt: skip
            return new

    def open_items(self) -> list[Item]:
        rows = self._i.run(f"SELECT body FROM {{t}} WHERE state IN ({_sql(OPEN)}) "  # noqa: S608
                           "ORDER BY found_at, seq", read=True)  # fmt: skip
        return [_item_of(r[0]) for r in rows]

    def has_sha256(self, wid: str, sha256: str) -> bool:
        return bool(self._i.run("SELECT 1 FROM {t} WHERE workflow_id = :w AND sha256 = :h LIMIT 1",
                                read=True, w=wid, h=sha256))  # fmt: skip

    def counts(self, wid: str | None = None) -> dict[str, dict[str, int]]:
        rows = self._i.run("SELECT workflow_id, state, count(*), count(*) FILTER (WHERE NOT seen) "
                           "FROM {t} WHERE CAST(:w AS text) IS NULL OR workflow_id = :w "
                           "GROUP BY workflow_id, state", read=True, w=wid)  # fmt: skip
        out: dict[str, dict[str, int]] = {}
        for w, state, n, unseen in rows:
            mine = out.setdefault(w, {"unseen": 0})
            mine[state] = int(n)
            mine["unseen"] += int(unseen) if state in RESULTS else 0
        return out

    def mark_seen(self, wid: str) -> None:
        self._i.run("UPDATE {t} SET seen = true, body = jsonb_set(body, '{seen}', 'true') "
                    "WHERE workflow_id = :w AND NOT seen AND state = ANY(:s)",
                    w=wid, s=list(RESULTS))  # fmt: skip

    def close(self) -> None:
        self._w.close()
        self._i.close()


_WORKFLOWS = (
    "CREATE TABLE IF NOT EXISTS {t} (seq bigserial PRIMARY KEY, id text UNIQUE NOT NULL, "
    "body jsonb NOT NULL, left_alone jsonb NOT NULL DEFAULT '[]')"
)
_ITEMS = (
    "CREATE TABLE IF NOT EXISTS {t} (seq bigserial PRIMARY KEY, id text UNIQUE NOT NULL, "
    "workflow_id text NOT NULL, sha256 text, state text NOT NULL, "
    "seen boolean NOT NULL, found_at double precision NOT NULL, body jsonb NOT NULL)",
    "CREATE INDEX IF NOT EXISTS workflow_items_workflow ON {t} (workflow_id, found_at)",
    "CREATE INDEX IF NOT EXISTS workflow_items_open ON {t} (found_at) "
    f"WHERE state IN ({_sql(OPEN)})",
    "CREATE INDEX IF NOT EXISTS workflow_items_job ON {t} ((body->>'job_id'))",
)


def _workflow_json(w: Workflow) -> dict[str, Any]:
    return {k: getattr(w, k) for k in w.__slots__} | {"spec": w.spec.model_dump(mode="json")}


def _workflow_of(body: Any) -> Workflow:
    b = json.loads(body) if isinstance(body, str) else body
    return Workflow(**{**b, "spec": _spec_of(b["spec"])})


def _spec_of(b: dict[str, Any]) -> WorkflowIn:
    """A stored definition as it was checked when it was made. It is not checked again: one
    that a later georeg would refuse fails when it is used, not the list it is in."""
    s = b["search"]
    if s is not None:
        when = {k: datetime.fromisoformat(s[k]) if s[k] else None for k in ("start", "end")}
        s = CatalogueSearch.model_construct(**{**s, **when, "sensors": tuple(s["sensors"])})
    return WorkflowIn.model_construct(**{**b, "search": s})


def _item_of(body: Any) -> Item:
    b = json.loads(body) if isinstance(body, str) else body
    return Item(**{**b, "units": tuple(b["units"])})


def new_workflow(spec: WorkflowIn, owner: str, at: float) -> Workflow:
    return Workflow(uuid.uuid4().hex, owner, spec, created_at=at)


# ---------------------------------------------------------------- what is taken


def cover_of(area: dict[str, Any]) -> Callable[[object], float | None]:
    """How much of ``area`` a product's footprint covers, in percent of its ground, or None
    when the footprint cannot be read (it is a catalogue's word, never trusted). Measured
    on a grid of :data:`_GRID` cells a side over the area."""
    w, s, e, n = rasterio.features.bounds(area)
    if not (e > w and n > s):
        return lambda _: None
    grid = Affine((e - w) / _GRID, 0, w, 0, (s - n) / _GRID, n)

    def burn(shape: object) -> np.ndarray:
        out: np.ndarray = rasterio.features.rasterize(
            [(shape, 1)], out_shape=(_GRID, _GRID), transform=grid, fill=0, dtype="uint8"
        )
        return out.astype(bool)

    rows = np.cos(np.radians(np.linspace(n, s, _GRID)))[:, None]  # a cell's ground width
    inside = burn(area) * rows
    whole = float(inside.sum())

    def covers(footprint: object) -> float | None:
        try:
            if not rasterio.features.is_valid_geom(footprint):
                return None
            over = burn(footprint)
        except Exception:  # GDAL's and rasterio's own, for any shape a service may answer
            return None
        return 100.0 * float(inside[over].sum()) / whole if whole else None

    return covers


def _taken_at(item: StacItem) -> datetime | None:
    try:
        at = datetime.fromisoformat(item.datetime or "")
    except ValueError:
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _footprint(item: StacItem) -> object:
    if item.geometry is not None or item.bbox is None:
        return item.geometry
    b = item.bbox
    w, s, e, n = b if len(b) == 4 else (b[0], b[1], b[3], b[4])
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def wanted(
    items: Iterable[StacItem], s: CatalogueSearch, start: datetime | None
) -> list[tuple[StacItem, float | None]]:
    """``items`` within the search's times (to the minute: a catalogue is searched by day)
    and covering enough of its area, each with how much it covers; an item that does not
    state its time or footprint is kept, as everywhere in image search."""
    out, covers = [], cover_of(s.area)
    for i in items:
        at = _taken_at(i)
        if at is not None and ((start and at < start) or (s.end and at > s.end)):
            continue
        cover = covers(_footprint(i))
        # the edge cells of a full cover may round off: half a percent is the grid's own
        if cover is not None and cover < s.min_cover - 0.5:
            continue
        out.append((i, cover))
    return out


def _first_line(exc: Exception) -> str:
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__


class Submit(Protocol):
    def __call__(self, mission: Mission, job_id: str, *, join: bool) -> object: ...


#: A job's images by name: each one's state, and its current step or why it ended.
Images = Mapping[str, tuple[ImageState, str]]


class WorkflowService:
    """Checks the workflows that are due and moves their items on, one tick at a time.

    ``submit`` queues a mission under a job id, or adds its images to that job (``join``;
    UnknownJobError: it is gone, JobFullError: it holds no more); ValueError: refused, and why;
    ``images_of`` tells how a job's images are (none: there is no such job); ``images_in``
    gives the full-size images of a downloaded product's folder; ``record`` writes an audit
    entry; ``may_read`` says whether a workflow's owner may read a file."""

    def __init__(
        self,
        store: WorkflowStore,
        roots: StorageRoots,
        archive: Archive,
        submit: Submit,
        *,
        images_of: Callable[[str], Images],
        images_in: Callable[[str], list[str]],
        record: Callable[..., object] = lambda *a, **k: None,
        may_read: Callable[[str, str], bool] = lambda _owner, _path: True,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.store, self.roots, self.archive, self.submit = store, roots, archive, submit
        self.images_of, self.images_in, self.record = images_of, images_in, record
        self.may_read, self.wall = may_read, wall
        self._seen: dict[str, dict[str, Files]] = {}
        self._no_rpc: dict[str, dict[str, Files]] = {}
        #: Folders with files still arriving: when to look again, before their interval.
        self._again: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._busy = threading.Lock()
        self._ending = threading.Lock()  # a workflow ends, or an item of it is taken again

    def base(self, folder: str) -> Path:
        """The watched ``folder`` on this machine."""
        root, _, rel = folder.partition(":")
        return self.roots.resolve(folder) if rel else self.roots.folder(root)

    def probe(self, w: Workflow) -> None:
        """Refuse (ValueError) a workflow whose missions no one could queue: its owner's
        name, as a mission takes it."""
        Mission.model_validate({**w.spec.profile, "owner": w.owner,
                                "images": [{"path": "any:image.tif"}]})  # fmt: skip

    def tick(self) -> None:
        """Check every workflow that is due, then move every item on as far as it goes."""
        with self._busy:
            now = self.wall()
            for w in self.store.all():
                due = (w.checked_at is None or now - w.checked_at >= w.spec.interval_s
                       or now >= self._again.get(w.id, now + 1))  # fmt: skip
                if w.state == "active" and due and not w.searched and not self._stop.is_set():
                    self.check(w)
            self._move()

    # Checking for new data.

    def check(self, w: Workflow) -> None:
        """One check of ``w`` for new data; a failure is kept on it and tried again at the
        next check."""
        at = self.wall()
        self._again.pop(w.id, None)
        error: str | None = None
        done: Callable[[Workflow], Workflow] = lambda now: now  # noqa: E731
        try:
            done = self._check_folder(w) if w.spec.folder else self._check_catalogue(w)
        except (ValueError, ConnectorError) as exc:
            error = _first_line(exc)
        except OSError as exc:  # its own words name this server's folders
            error = f"the folder cannot be read ({exc.strerror or type(exc).__name__})"
        except Exception:
            _log.exception("workflow %s: check", w.id)
            error = "the check failed: see the server's log"
        self.store.update(w.id, lambda now: replace(done(now), checked_at=at, error=error))

    def _add(self, w: Workflow, items: list[Item]) -> None:
        self.store.add_items(items)
        for i in items:
            self.record(w.owner, "workflow.found", subject={"workflow": w.id, "item": i.id},
                        detail={"name": i.name, "state": i.state})  # fmt: skip

    def _new(
        self, w: Workflow, key: str, name: str, state: ItemState = "found", **more: Any
    ) -> Item:
        return Item(uuid.uuid4().hex, w.id, key, name, state, self.wall(), **more)

    def _listed(self, reason: str) -> dict[str, Any]:
        return {"state": "listed", "reason": reason, "ended_at": self.wall()}

    def _check_folder(self, w: Workflow) -> Callable[[Workflow], Workflow]:
        """Take what is new and whole in the folder: unchanged since the check before."""
        folder = w.spec.folder or ""
        base = self.base(folder)
        if not base.is_dir():
            raise ValueError(f"{folder} is not a folder")
        listing = list_tree(base)

        def key(rel: str, name: str, size: int, mtime: int) -> str:
            return f"{PurePosixPath(rel, name)}|{size}|{mtime}"

        last, self._seen[w.id] = self._seen.get(w.id, {}), listing.dirs
        note = "the folder holds too many files: not all were looked at" if listing.cut else None
        at = self.wall()
        if w.looked_at is None and not w.spec.existing:
            self.store.leave(w.id, (_hash(key(*f)) for f in listing.images))
            return lambda now: replace(now, looked_at=at, note=note)
        known, before = {i.key for i in self.store.items(w.id)}, self.store.left(w.id)
        results = self._results(base, listing.dirs)
        left: Counter[str] = Counter()
        for rel, name, size, mtime in listing.images:
            k, entries = key(rel, name, size, mtime), listing.dirs[rel]
            if k in known or _hash(k) in before or rel in results:
                continue
            if last.get(rel) != entries:  # new or still changing: looked at again soon
                self._again[w.id] = self.wall() + SETTLE_S
            else:
                left[self._take(w, k, base / rel / name, rel, entries)] += 1
        del left[""]
        note = note or "; ".join(f"{n} {why}" for why, n in sorted(left.items())) or None
        return lambda now: replace(now, looked_at=at, note=note)

    def _take(  # noqa: PLR0911 (one return for each reason)
        self, w: Workflow, key: str, path: Path, rel: str, entries: Files
    ) -> str:
        """Take the whole file at ``path`` (in the folder ``rel``, which holds ``entries``);
        why it was left out, or nothing."""
        root, _, under = (w.spec.folder or "").partition(":")
        name, no_rpc = path.name, self._no_rpc.setdefault(w.id, {})
        bare = "images left out: no RPC was found for them"
        unread = "files left out: the file, or its name, could not be read"
        try:
            stored = join(root, "/".join(p for p in (under, rel) if p not in ("", ".")), name)
        except ValueError:  # a name no stored path holds
            return unread
        if not self.may_read(w.owner, stored):
            return ""
        if no_rpc.get(stored) == entries:
            return bare
        if not self._active(w.id):  # paused meanwhile, perhaps in a long check
            return ""
        if has_rpc(path) is not None:
            no_rpc[stored] = entries  # a preview, or its RPC is late
            return bare
        try:
            self._add(w, [self._file(w, key, name, stored, path)])
        except OSError:  # held by another program, or gone: tried at the next check
            return unread
        return ""

    def _results(self, base: Path, folders: Iterable[str]) -> set[str]:
        """Those of the ``folders`` under ``base`` that are in a job's folder of any
        workflow's output. A registered copy carries an RPC too: taken, it would make
        another, and so on."""
        outputs = set()
        for w in self.store.all():
            with contextlib.suppress(ValueError, OSError):  # a root this machine lacks
                outputs.add(self.roots.resolve(w.spec.profile["output"]).resolve())
        top = base.resolve()
        return {rel for rel in folders
                if any(_JOB_FOLDER.fullmatch(p.name) and p.parent in outputs
                       for p in (top / rel, *(top / rel).parents))}  # fmt: skip

    def _file(self, w: Workflow, key: str, name: str, stored: str, path: Path) -> Item:
        digest = sha256_of(path)
        again = self.store.has_sha256(w.id, digest)
        more: dict[str, Any] = {"state": "duplicate", "ended_at": self.wall()} if again else {}
        return self._new(w, key, name, path=stored, sha256=digest, **more)

    def _check_catalogue(self, w: Workflow) -> Callable[[Workflow], Workflow]:
        s = w.spec.search
        assert s is not None  # noqa: S101 (WorkflowIn's rule)
        now = datetime.fromtimestamp(self.wall(), UTC)
        start = s.start
        if w.spec.mode == "online" or (w.spec.mode == "hybrid" and w.looked_at is not None):
            # back from the last check, however long ago it was: nothing falls between two
            since = now if w.looked_at is None else datetime.fromtimestamp(w.looked_at, UTC)
            start = max(since - LOOKBACK, s.start) if s.start else since - LOOKBACK
        assert start is not None  # noqa: S101 (WorkflowIn's rule)
        last = min(s.end, now + timedelta(days=1)) if s.end else now + timedelta(days=1)
        # A watch past its end still looks at the days before it, for a late product.
        found, cut, held = self._search(s, min(start, last).date(), last.date())
        picked = {_key(i): i for i in found}
        note = "too many products at once: not all were looked at" if cut else None
        over = w.spec.mode == "historic" or (s.end is not None and now >= s.end)

        def finish(wf: Workflow) -> Workflow:
            return replace(wf, searched=over, note=note, looked_at=now.timestamp())

        if w.spec.mode == "online" and w.looked_at is None:
            self.store.leave(w.id, map(_hash, picked))
            return finish
        known, before = {i.key: i for i in self.store.items(w.id)}, self.store.left(w.id)
        for k in picked.keys() & known.keys():
            self._offered(known[k], picked[k], held=held)
        new = wanted((i for k, i in picked.items() if k not in known and _hash(k) not in before),
                     s, start)  # fmt: skip
        new.sort(key=lambda n: n[0].datetime or "", reverse=True)
        most = s.max_past if w.looked_at is None else len(new)
        items: list[Item] = []
        taken = 0
        for i, cover in new:
            info = summary(i, held=held) | {"cover": cover}
            why: dict[str, Any] = {}
            if not info["downloadable"] or i.collection is None:
                why = self._listed("found in the catalogue, which offers no download of it here")
            elif taken >= most:
                why = self._listed(f"past the limit of {most} past products")
            else:
                taken += 1
            items.append(self._new(w, _key(i), i.id, collection=i.collection, product=i.id,
                                   info=info, **why))  # fmt: skip
        if items and self._active(w.id):
            self._add(w, items)
        elif items:  # paused or stopped meanwhile: they are new to the next check too
            return lambda wf: wf
        return finish

    def _offered(self, known: Item, now: StacItem, *, held: bool) -> None:
        """Take a product listed because it could not be downloaded, once it can be: an
        order was delivered, or the catalogue may now be downloaded from."""
        if known.state != "listed" or known.takeable:
            return
        info = known.info | summary(now, held=held)
        if replace(known, info=info).takeable:
            self._change(known, state="found", reason=None, ended_at=None, info=info)

    def _search(
        self, s: CatalogueSearch, start: date, end: date
    ) -> tuple[list[StacItem], bool, bool]:
        """Every product from ``start`` to ``end``, whether some may be missing, and whether
        they may be downloaded. A search that stops at a limit is made again in halves."""
        out: list[StacItem] = []
        cut, held, todo, left = False, False, [(start, end)], MAX_SEARCHES
        while todo:
            a, b = todo.pop()
            left -= 1
            found, more, held = self.archive.find(s.request(a, b))
            if more and a < b and left > len(todo) + 1:
                half = a + (b - a) // 2
                todo += [(a, half), (half + timedelta(days=1), b)]
                continue
            cut |= more
            out += found
        return out, cut, held

    def _active(self, wid: str) -> bool:
        """Whether the workflow still runs, and this coordinator still leads."""
        now = None if self._stop.is_set() else self.store.get(wid)
        return now is not None and now.state == "active"

    # Moving items on.

    def _move(self) -> None:
        workflows = {w.id: w for w in self.store.all()}
        items = self.store.open_items()
        downloading = Counter(i.workflow_id for i in items if i.state == "downloading")
        images_of = functools.cache(self.images_of)  # each job read once for all its items
        for i in items:
            w = workflows.get(i.workflow_id)
            if w is None or self._stop.is_set():
                continue
            if i.state == "running":  # its job runs on whatever the workflow does
                try:
                    self._follow(w, i, images_of(i.job_id or ""))
                except Exception:  # the queue cannot be read now: followed on at the next tick
                    _log.exception("workflow %s: the job of item %s", w.id, i.id)
                continue
            try:
                if w.state != "active":
                    continue
                elif i.state == "downloading":
                    self._arrive(w, i)
                elif i.product is None:
                    self._queue(w, i, [i.path or ""])
                elif downloading[w.id] < DOWNLOADING:
                    downloading[w.id] += 1
                    self._download(w, i)
            except Exception:  # one item never holds the others
                _log.exception("workflow %s: item %s", w.id, i.id)
                self._end(w, i, "failed", "something went wrong: see the server's log")
        if not any(w.searched and w.state == "active" for w in workflows.values()):
            return
        with self._ending:
            waiting = {i.workflow_id for i in self.store.open_items()}
            for w in self.store.all():
                if w.searched and w.state == "active" and w.id not in waiting:
                    self.store.update(w.id, _finished)

    def _change(self, i: Item, **more: Any) -> None:
        self.store.update_item(i.id, lambda now: replace(now, **more))

    def _end(self, w: Workflow, i: Item, state: ItemState, reason: str | None = None) -> None:
        self._change(i, state=state, reason=reason, ended_at=self.wall(), seen=False)
        self.record(w.owner, "workflow.result", "ok" if state == "done" else "failed",
                    subject={"workflow": w.id, "item": i.id, "job_id": i.job_id},
                    detail={"name": i.name, "reason": reason})  # fmt: skip

    def _source(self, w: Workflow, i: Item) -> tuple[str, str, str, str]:
        assert w.spec.search is not None and i.collection is not None  # noqa: S101, PT018
        return w.owner, w.spec.search.connection, i.collection, i.product or ""

    def _download(self, w: Workflow, i: Item) -> None:
        if self.archive.downloads is None:
            self._end(w, i, "failed", "downloads are off on this server")
            return
        try:
            d = self.archive.downloads.fetch(*self._source(w, i))
        except ValueError as exc:
            self._end(w, i, "failed", _first_line(exc))
            return
        self._change(i, state="downloading", path=d.folder)

    def _arrive(self, w: Workflow, i: Item) -> None:
        downloads = self.archive.downloads
        d = None if downloads is None else downloads.now(*self._source(w, i))
        if d is None:  # a restart forgot it: asked for again
            self._download(w, i)
        elif d.state == "failed":
            self._end(w, i, "failed", d.error)
        elif d.state == "done":
            images = self.images_in(d.folder)
            if images:
                self._queue(w, i, images)
            else:
                self._end(w, i, "failed", "the product holds no image with an RPC")

    def _queue(self, w: Workflow, i: Item, paths: list[str]) -> None:
        """Add the item's images to the job it was in, if it is tried again, else to the
        workflow's. One that is gone or full is followed by another, under an id of its own:
        workers may still hold what they knew of it."""
        now, fresh = self.store.get(w.id) or w, uuid.uuid4().hex
        for job_id in dict.fromkeys(j for j in (i.job_id, now.job_id, fresh) if j):
            others = [o for o in self.store.of_job(job_id) if o.id != i.id]
            names = _names(paths, [u for o in others for u in o.units])
            images = [{"path": p, "name": n} for p, n in zip(paths, names, strict=True)]
            try:
                mission = Mission.model_validate({**w.spec.profile, "owner": w.owner,
                                                  "images": images,
                                                  "adjustment": "image"})  # fmt: skip
                if job_id == fresh:
                    self.store.update(w.id, lambda old: replace(old, job_id=fresh))
                # named first, so that one queued as the server stops is not queued again
                self._change(i, state="running", job_id=job_id,
                             units=tuple(u.name for u in mission.units()))  # fmt: skip
                self.submit(mission, job_id, join=job_id != fresh)
            except (JobFullError, UnknownJobError) as exc:
                refused: Exception = exc
                continue
            except ValueError as exc:
                refused = exc
                break
            except Exception:  # whether it was queued shows when its images are looked for
                _log.exception("workflow %s: queueing item %s", w.id, i.id)
                return
            self.record(w.owner, "workflow.submit",
                        subject={"workflow": w.id, "item": i.id, "job_id": job_id})  # fmt: skip
            return
        # An image of an earlier try is still in its job, and keeps its name there.
        self._change(i, job_id=i.job_id, units=i.units)
        self._end(w, i, "failed", _first_line(refused))

    def _follow(self, w: Workflow, i: Item, images: Images) -> None:
        """End the item once all its images have, whatever the job's others do."""
        mine = [images[u] for u in i.units if u in images]
        if len(mine) < len(i.units) or not mine:
            self._end(w, i, "failed", "its job was deleted, or lost when the server restarted")
        elif any(state not in IMAGE_ENDED for state, _ in mine):
            return
        elif bad := [why for state, why in mine if state != ImageState.SUCCEEDED]:
            self._end(w, i, "failed", bad[0] if len(mine) == 1
                      else f"{len(bad)} of {len(mine)} images failed: {bad[0]}")  # fmt: skip
        else:
            self._end(w, i, "done")

    def retry(self, iid: str) -> Item | None:
        """Take a failed item again from its start, or a product past the limit after all;
        ValueError when it is neither, or its workflow is paused or stopped."""

        def again(i: Item) -> Item:
            if not i.retryable:
                raise ValueError(f"{i.name} did not fail")
            return replace(i, state="found", reason=None, ended_at=None)

        with self._ending:
            i = self.store.item(iid)
            w = None if i is None else self.store.get(i.workflow_id)
            if w is None:
                return None
            if w.state in ("paused", "stopped"):
                raise ValueError(f"{w.spec.name} is {w.state}: resume it first")
            found = self.store.update_item(iid, again)
            # an ended workflow ends again once the item does
            self.store.update(
                w.id, lambda w: replace(w, state="active") if w.state == "done" else w
            )
            return found

    def rerun(self, job_id: str) -> None:
        """The job runs again, by its owner's word: its failed images are followed again."""
        for i in self.store.of_job(job_id):
            if i.state == "failed":
                self._change(i, state="running", reason=None, ended_at=None)

    # The poller: a daemon thread that ticks until stopped.

    def start(self, every_s: float = 5.0) -> None:
        if self._thread is not None:
            return
        self._stop = stop = threading.Event()  # an earlier loop keeps its own, set

        def loop() -> None:
            while not stop.wait(every_s):
                try:
                    self.tick()
                except Exception:
                    _log.exception("workflows")

        self._thread = threading.Thread(target=loop, name="georeg-workflows", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
            self._thread = None


def _finished(w: Workflow) -> Workflow:
    return replace(w, state="done") if w.state == "active" else w  # not one paused meanwhile


def _names(paths: list[str], units: Iterable[str] = ()) -> list[str]:
    """Each image's name in its job: its file's, numbered where two are the same or one of
    the job's ``units`` (an image, or ``<image>@<area>``) has it."""
    names: list[str] = []
    taken = {n.casefold() for u in units for n in (u, u.rpartition("@")[0])}
    for p in paths:
        stem = name = image_name(PurePosixPath(split(p)[1]).stem)
        n = 1
        while name.casefold() in taken:
            n += 1
            name = f"{stem}_{n}"
        taken.add(name.casefold())
        names.append(name)
    return names
