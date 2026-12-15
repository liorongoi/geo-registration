"""Watch folders (SRS 4.1, FR-WCH-001 to 006): image deliveries picked up from a folder.

A watch folder is a folder under a storage root, with a name, an owner, a mode and a scan
interval. Network shares give no dependable change events, so every folder is scanned
(FR-WCH-003): :class:`WatchService` lists each folder that is due, subfolders included.

A delivery is taken only when it is complete (FR-WCH-002): the folder holding an image
must look the same (names, sizes, times) on two scans in a row, and the image's RPC must
read. Each product is then hashed once; a product already taken (the same SHA-256, from
any folder) is recorded as a duplicate and logged, never taken again (FR-WCH-004).

In automatic mode a new product goes straight to registration with the folder's saved job
profile: a mission without its owner and images (FR-WCH-005). In manual mode it waits as
``ready`` until a user submits it, on the whole image or an area. The owner sees what
arrived, what was queued and what finished in the app (:func:`notices`).

Watching is paused, resumed, stopped and deleted like every other action (FR-WCH-006): a
paused folder keeps what it saw, a stopped one forgets the deliveries still settling.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from georeg.jobs.mission import Licence, Mission, MissionAoi, StoredPath
from georeg.jobs.storage import StorageRoots

if TYPE_CHECKING:
    import pg8000.native

_log = logging.getLogger(__name__)

#: Files a delivery's image can be (compared without case).
IMAGE_SUFFIXES: Final = (".tif", ".tiff", ".ntf", ".nitf", ".jp2")
MAX_FOLDERS: Final = 200
#: The most files one scan of a folder looks at; past it the scan says it was cut.
MAX_FILES: Final = 200_000
_CHUNK: Final = 8 << 20

Mode = Literal["automatic", "manual"]
State = Literal["watching", "paused", "stopped"]
ProductState = Literal["ready", "submitted", "failed", "duplicate"]
Files = tuple[tuple[str, int, int], ...]  # (name, size, mtime) of a folder's files
NoticeEvent = Literal["arrived", "duplicate", "failed", "queued", "finished"]
#: Mission fields the folder fills in itself, so a profile may not hold them.
_FILLED: Final = frozenset({"owner", "images"})
#: A stand-in image, to check a profile as a mission.
_PROBE_IMAGE: Final = {"path": "watch:probe.tif", "name": "probe"}


class WatchFolderIn(BaseModel):
    """What a user gives for a watch folder."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f]+$")]
    folder: StoredPath
    mode: Mode = "manual"
    #: Seconds between scans; a delivery is taken two scans after it stops changing.
    interval_s: Annotated[int, Field(ge=30, le=86_400)] = 300
    #: The job profile: a mission without ``owner`` and ``images``. Needed in automatic
    #: mode; in manual mode it fills in what the user does not choose at submission.
    profile: dict[str, Any] | None = None
    #: The licence tag of every image taken from the folder (FR-SRC-004).
    licence: Licence | None = None

    @model_validator(mode="after")
    def _check(self) -> WatchFolderIn:
        if self.mode == "automatic" and self.profile is None:
            raise ValueError("automatic mode needs a job profile")
        if self.profile is not None:
            check_profile(self.profile)
        return self


def check_profile(profile: dict[str, Any]) -> None:
    """Refuse a profile that is not a mission once an owner and an image are added."""
    if filled := sorted(_FILLED & profile.keys()):
        raise ValueError(f"a job profile does not name {' or '.join(filled)}: the folder does")
    _probe(profile)


def _probe(profile: dict[str, Any]) -> Mission:
    return Mission.model_validate({**profile, "owner": "watch", "images": [_PROBE_IMAGE]})


def profile_inputs(profile: dict[str, Any]) -> list[str]:
    """The files a (checked) job profile reads, as stored paths."""
    return [p for p in _probe(profile).inputs() if p != _PROBE_IMAGE["path"]]


@dataclass(frozen=True, slots=True)
class WatchFolder:
    id: str
    owner: str
    spec: WatchFolderIn
    state: State = "watching"
    created_at: float = 0.0
    #: The last scan: when, how many files it looked at, and why it failed (or None).
    scanned_at: float | None = None
    files: int = 0
    error: str | None = None

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "owner": self.owner, **self.spec.model_dump(), "state": self.state,
                "created_at": self.created_at, "scanned_at": self.scanned_at,
                "files": self.files, "error": self.error}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Product:
    id: str
    folder_id: str
    path: str  # stored
    size: int
    mtime_ns: int
    sha256: str
    state: ProductState
    found_at: float
    #: The job it went to, when submitted; the product it repeats, for a duplicate; why it
    #: failed, for a failure.
    job_id: str | None = None
    submitted_at: float | None = None
    duplicate_of: str | None = None
    reason: str | None = None
    #: When the job was seen to have ended, and how (done or stopped).
    finished_at: float | None = None
    job_state: str | None = None
    #: When its submission was last refused.
    failed_at: float | None = None

    def view(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__}


# ---------------------------------------------------------------- stores


class WatchStore(Protocol):
    def add_folder(self, folder: WatchFolder) -> None: ...
    def folders(self) -> list[WatchFolder]: ...
    def folder(self, fid: str) -> WatchFolder | None: ...
    def change_folder(self, folder: WatchFolder) -> bool: ...
    def scanned(self, fid: str, at: float, files: int, error: str | None) -> bool:
        """Note a scan of the folder, leaving the rest of it (state, spec) as it is now."""
        ...

    def remove_folder(self, fid: str) -> bool:
        """Remove the folder and its products' records (their jobs stay)."""
        ...

    def add_product(self, product: Product) -> None: ...
    def products(self, fid: str) -> list[Product]:
        """The folder's products, newest first."""
        ...

    def product(self, pid: str) -> Product | None: ...
    def change_product(self, product: Product) -> bool: ...
    def following(self) -> list[Product]:
        """The submitted products, in any folder, whose job is not yet seen to have ended."""
        ...

    def taken(self, sha256: str) -> Product | None:
        """The product first taken with this checksum, in any folder (not a duplicate)."""
        ...

    def known(self, fid: str) -> set[tuple[str, int, int]]:
        """The files (path, size, mtime) the folder has recorded as products."""
        ...

    def counts(self, fid: str) -> dict[str, int]:
        """How many of the folder's products are in each state."""
        ...


def _full() -> ValueError:
    return ValueError(f"at most {MAX_FOLDERS} watch folders")


def _name_taken(name: str) -> ValueError:
    return ValueError(f"you already have a watch folder named {name!r}")


class MemoryWatchStore:
    def __init__(self) -> None:
        self._folders: dict[str, WatchFolder] = {}
        self._products: dict[str, Product] = {}
        self._lock = threading.Lock()

    def add_folder(self, folder: WatchFolder) -> None:
        with self._lock:
            if len(self._folders) >= MAX_FOLDERS:
                raise _full()
            if any(f.owner == folder.owner and f.spec.name == folder.spec.name
                   for f in self._folders.values()):  # fmt: skip
                raise _name_taken(folder.spec.name)
            self._folders[folder.id] = folder

    def folders(self) -> list[WatchFolder]:
        with self._lock:
            return sorted(self._folders.values(), key=lambda f: f.created_at)

    def folder(self, fid: str) -> WatchFolder | None:
        return self._folders.get(fid)

    def change_folder(self, folder: WatchFolder) -> bool:
        with self._lock:
            if folder.id not in self._folders:
                return False
            if any(f.owner == folder.owner and f.spec.name == folder.spec.name and f.id != folder.id
                   for f in self._folders.values()):  # fmt: skip
                raise _name_taken(folder.spec.name)
            self._folders[folder.id] = folder
            return True

    def scanned(self, fid: str, at: float, files: int, error: str | None) -> bool:
        with self._lock:
            if (now := self._folders.get(fid)) is None:
                return False
            self._folders[fid] = replace(now, scanned_at=at, files=files, error=error)
            return True

    def remove_folder(self, fid: str) -> bool:
        with self._lock:
            for pid in [p.id for p in self._products.values() if p.folder_id == fid]:
                del self._products[pid]
            return self._folders.pop(fid, None) is not None

    def add_product(self, product: Product) -> None:
        with self._lock:
            self._products[product.id] = product

    def products(self, fid: str) -> list[Product]:
        with self._lock:
            mine = [p for p in self._products.values() if p.folder_id == fid]
        return sorted(mine, key=lambda p: p.found_at, reverse=True)

    def product(self, pid: str) -> Product | None:
        return self._products.get(pid)

    def change_product(self, product: Product) -> bool:
        with self._lock:
            if product.id not in self._products:
                return False
            self._products[product.id] = product
            return True

    def following(self) -> list[Product]:
        with self._lock:
            return [p for p in self._products.values()
                    if p.state == "submitted" and p.finished_at is None]  # fmt: skip

    def taken(self, sha256: str) -> Product | None:
        with self._lock:
            first = [p for p in self._products.values()
                     if p.sha256 == sha256 and p.state != "duplicate"]  # fmt: skip
        return min(first, key=lambda p: p.found_at, default=None)

    def known(self, fid: str) -> set[tuple[str, int, int]]:
        with self._lock:
            return {(p.path, p.size, p.mtime_ns) for p in self._products.values()
                    if p.folder_id == fid}  # fmt: skip

    def counts(self, fid: str) -> dict[str, int]:
        with self._lock:
            return dict(Counter(p.state for p in self._products.values() if p.folder_id == fid))

    def close(self) -> None:
        pass


class PostgresWatchStore:
    """The store in the queue's database: ``<schema>.watch_folders`` and
    ``<schema>.watch_products``."""

    def __init__(self, connect: Callable[[], pg8000.native.Connection], schema: str) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._f = PgTable(connect, schema, "watch_folders", (_FOLDERS,))
        self._p = PgTable(connect, schema, "watch_products", _PRODUCTS)

    def add_folder(self, folder: WatchFolder) -> None:
        with self._f.transaction() as run:
            run(_LOCK, k=f"georeg.watch.{self._f.schema}")
            [[n]] = run("SELECT count(*) FROM {t}")
            if n >= MAX_FOLDERS:
                raise _full()
            if run(_NAMED, n=folder.spec.name, o=folder.owner, i=folder.id):
                raise _name_taken(folder.spec.name)
            run("INSERT INTO {t} (id, body) VALUES (:i, CAST(:b AS jsonb))", i=folder.id,
                b=json.dumps(_folder_json(folder)))  # fmt: skip

    def folders(self) -> list[WatchFolder]:
        rows = self._f.run("SELECT body FROM {t} ORDER BY seq", read=True)
        return [_folder_of(r[0]) for r in rows]

    def folder(self, fid: str) -> WatchFolder | None:
        rows = self._f.run("SELECT body FROM {t} WHERE id = :i", read=True, i=fid)
        return _folder_of(rows[0][0]) if rows else None

    def change_folder(self, folder: WatchFolder) -> bool:
        with self._f.transaction() as run:
            run(_LOCK, k=f"georeg.watch.{self._f.schema}")
            if not run("SELECT 1 FROM {t} WHERE id = :i", i=folder.id):
                return False
            if run(_NAMED, n=folder.spec.name, o=folder.owner, i=folder.id):
                raise _name_taken(folder.spec.name)
            return bool(run("UPDATE {t} SET body = CAST(:b AS jsonb) WHERE id = :i RETURNING id",
                            i=folder.id, b=json.dumps(_folder_json(folder))))  # fmt: skip

    def scanned(self, fid: str, at: float, files: int, error: str | None) -> bool:
        scan = {"scanned_at": at, "files": files, "error": error}
        return bool(self._f.run("UPDATE {t} SET body = body || CAST(:b AS jsonb) WHERE id = :i "
                                "RETURNING id", i=fid, b=json.dumps(scan)))  # fmt: skip

    def remove_folder(self, fid: str) -> bool:
        self._p.run("DELETE FROM {t} WHERE folder_id = :f", f=fid)
        return bool(self._f.run("DELETE FROM {t} WHERE id = :i RETURNING id", i=fid))

    def add_product(self, product: Product) -> None:
        self._p.run(
            "INSERT INTO {t} (id, folder_id, path, size, mtime_ns, sha256, state, found_at, body) "
            "VALUES (:i, :f, :p, :s, :m, :h, :st, :at, CAST(:b AS jsonb))",
            i=product.id, f=product.folder_id, p=product.path, s=product.size,
            m=product.mtime_ns, h=product.sha256, st=product.state, at=product.found_at,
            b=json.dumps(product.view()),
        )  # fmt: skip

    def products(self, fid: str) -> list[Product]:
        rows = self._p.run("SELECT body FROM {t} WHERE folder_id = :f ORDER BY found_at DESC",
                           read=True, f=fid)  # fmt: skip
        return [_product_of(r[0]) for r in rows]

    def product(self, pid: str) -> Product | None:
        rows = self._p.run("SELECT body FROM {t} WHERE id = :i", read=True, i=pid)
        return _product_of(rows[0][0]) if rows else None

    def change_product(self, product: Product) -> bool:
        return bool(self._p.run(
            "UPDATE {t} SET state = :st, body = CAST(:b AS jsonb) WHERE id = :i RETURNING id",
            i=product.id, st=product.state, b=json.dumps(product.view()),
        ))  # fmt: skip

    def following(self) -> list[Product]:
        rows = self._p.run("SELECT body FROM {t} WHERE state = 'submitted' "
                           "AND body->>'finished_at' IS NULL", read=True)  # fmt: skip
        return [_product_of(r[0]) for r in rows]

    def taken(self, sha256: str) -> Product | None:
        rows = self._p.run(
            "SELECT body FROM {t} WHERE sha256 = :h AND state <> 'duplicate' "
            "ORDER BY found_at LIMIT 1", read=True, h=sha256,
        )  # fmt: skip
        return _product_of(rows[0][0]) if rows else None

    def known(self, fid: str) -> set[tuple[str, int, int]]:
        rows = self._p.run("SELECT path, size, mtime_ns FROM {t} WHERE folder_id = :f",
                           read=True, f=fid)  # fmt: skip
        return {(p, int(s), int(m)) for p, s, m in rows}

    def counts(self, fid: str) -> dict[str, int]:
        rows = self._p.run("SELECT state, count(*) FROM {t} WHERE folder_id = :f GROUP BY state",
                           read=True, f=fid)  # fmt: skip
        return {st: int(n) for st, n in rows}

    def close(self) -> None:
        self._f.close()
        self._p.close()


def _folder_json(f: WatchFolder) -> dict[str, Any]:
    return {k: getattr(f, k) for k in f.__slots__} | {"spec": f.spec.model_dump()}


def _folder_of(body: Any) -> WatchFolder:
    b = json.loads(body) if isinstance(body, str) else body
    # Checked when it was written: read back without checking the profile again.
    return WatchFolder(**{**b, "spec": WatchFolderIn.model_construct(**b["spec"])})


def _product_of(body: Any) -> Product:
    b = json.loads(body) if isinstance(body, str) else body
    return Product(**b)


_FOLDERS = ("CREATE TABLE IF NOT EXISTS {t} (seq bigserial PRIMARY KEY, id text UNIQUE NOT NULL, "
            "body jsonb NOT NULL)")  # fmt: skip
_PRODUCTS = (
    "CREATE TABLE IF NOT EXISTS {t} (id text PRIMARY KEY, folder_id text NOT NULL, "
    "path text NOT NULL, size bigint NOT NULL, mtime_ns bigint NOT NULL, sha256 text NOT NULL, "
    "state text NOT NULL, found_at double precision NOT NULL, body jsonb NOT NULL)",
    "CREATE INDEX IF NOT EXISTS watch_products_folder ON {t} (folder_id, path)",
    "CREATE INDEX IF NOT EXISTS watch_products_sha256 ON {t} (sha256)",
    "CREATE INDEX IF NOT EXISTS watch_products_following ON {t} (id) "
    "WHERE state = 'submitted' AND (body->>'finished_at') IS NULL",
)
_LOCK = "SELECT pg_advisory_xact_lock(7310, hashtext(:k))"  # a class of its own
_NAMED = (
    "SELECT 1 FROM {t} WHERE body->'spec'->>'name' = :n AND body->>'owner' = :o "
    "AND id <> :i"
)  # names are each owner's own


# ---------------------------------------------------------------- scanning


@dataclass(frozen=True, slots=True)
class Listing:
    """One scan of a folder: each subfolder's files (name, size, mtime) and the images."""

    dirs: dict[str, Files]  # relative folder: its files
    images: tuple[tuple[str, str, int, int], ...]  # (relative folder, name, size, mtime)
    files: int
    cut: bool


def list_tree(base: Path) -> Listing:
    """Every file under ``base`` (hidden names and links to folders left out)."""
    dirs: dict[str, Files] = {}
    images: list[tuple[str, str, int, int]] = []
    count = 0
    todo = [(base, ".")]
    while todo:
        folder, rel = todo.pop()
        entries: list[tuple[str, int, int]] = []
        subs: list[tuple[Path, str]] = []
        with os.scandir(folder) as it:
            for e in sorted(it, key=lambda e: e.name):
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        subs.append((Path(e.path), e.name if rel == "." else f"{rel}/{e.name}"))
                        continue
                    st = e.stat()  # a link to a file is the file
                except OSError:  # gone since the listing
                    continue
                entries.append((e.name, st.st_size, st.st_mtime_ns))
                if e.name.lower().endswith(IMAGE_SUFFIXES):
                    images.append((rel, e.name, st.st_size, st.st_mtime_ns))
                count += 1
                if count >= MAX_FILES:
                    dirs[rel] = tuple(entries)
                    return Listing(dirs, tuple(images), count, cut=True)
        dirs[rel] = tuple(entries)
        todo.extend(reversed(subs))
    return Listing(dirs, tuple(images), count, cut=False)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def has_rpc(path: Path) -> str | None:
    """None when the image's RPC reads; else why not."""
    from georeg.parsers.rpc import read_rpc  # noqa: PLC0415 (GDAL: only when scanning)

    try:
        read_rpc(path)
    except Exception as exc:  # any reason is shown, not raised
        return str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return None


Submit = Callable[[Mission], str]


class WatchService:
    """Scans the folders that are due and takes their complete deliveries.

    ``submit`` queues a mission and returns its job id, raising ``ValueError`` with the
    reason it was refused. ``record`` writes an audit entry (actor, action, subject, detail).
    ``job_state`` gives a job's state once it has ended (None while it runs, or when it is
    gone), so the owner hears when a product's job finished. ``may_read`` says whether a
    folder's owner may read a file; one they may not is never looked at.
    """

    def __init__(
        self,
        store: WatchStore,
        roots: StorageRoots,
        submit: Submit,
        record: Callable[..., object] = lambda *a, **k: None,
        *,
        job_state: Callable[[str], str | None] = lambda _: None,
        may_read: Callable[[str, str], bool] = lambda _owner, _path: True,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.store, self.roots, self.submit, self.record = store, roots, submit, record
        self.job_state = job_state
        self.may_read = may_read
        self.wall = wall
        self._seen: dict[str, dict[str, Files]] = {}
        #: Images whose RPC did not read, with their folder as it was: not looked at again
        #: until that folder changes.
        self._no_rpc: dict[str, dict[str, Files]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._busy = threading.Lock()
        self._sending = threading.Lock()  # one submission at a time: none goes twice

    def forget(self, fid: str) -> None:
        """Drop what a folder's earlier scans saw (when it is stopped, changed or removed)."""
        self._seen.pop(fid, None)
        self._no_rpc.pop(fid, None)

    def due(self) -> Iterator[WatchFolder]:
        now = self.wall()
        for f in self.store.folders():
            if f.state == "watching" and (f.scanned_at is None
                                          or now - f.scanned_at >= f.spec.interval_s):  # fmt: skip
                yield f

    def tick(self) -> int:
        """Scan every folder that is due; returns how many were scanned."""
        with self._busy:
            due = list(self.due())
            for f in due:
                self.scan(f)
            self.follow()
            return len(due)

    def follow(self) -> None:
        """Note the products whose jobs have ended since the last look."""
        for p in self.store.following():
            if p.job_id is not None and (state := self.job_state(p.job_id)) is not None:
                self.store.change_product(replace(p, finished_at=self.wall(), job_state=state))

    def scan(self, folder: WatchFolder) -> list[Product]:
        """One scan of ``folder``; returns the products it took."""
        at = self.wall()
        try:
            base = self.roots.resolve(folder.spec.folder)
            if not base.is_dir():
                raise FileNotFoundError(f"{folder.spec.folder} is not a folder")
            listing = list_tree(base)
        except (OSError, ValueError) as exc:
            self.store.scanned(folder.id, at, 0, str(exc))
            return []
        before = self._seen.get(folder.id, {})
        self._seen[folder.id] = listing.dirs
        taken: list[Product] = []
        no_rpc = self._no_rpc.setdefault(folder.id, {})
        known: set[tuple[str, int, int]] | None = None  # read once, when first needed
        for rel, name, size, mtime in listing.images:
            files = listing.dirs[rel]
            if before.get(rel) != files:  # still changing, or new: wait a scan
                continue
            stored = f"{folder.spec.folder}/{PurePosixPath(rel, name)}"
            if not self.may_read(folder.owner, stored):  # another user's results: unseen
                continue
            if known is None:
                known = self.store.known(folder.id)
            if (stored, size, mtime) in known or no_rpc.get(stored) == files:
                continue
            if not self._watching(folder):  # paused, stopped, changed or removed meanwhile
                break
            path = base / rel / name
            if (why := has_rpc(path)) is not None:
                no_rpc[stored] = files  # not a product (a thumbnail), or its RPC is late
                _log.info("watch %s: %s has no RPC yet: %s", folder.id, stored, why)
                continue
            product = self._take(folder, stored, path, size, mtime)
            if product is not None:
                taken.append(product)
        cut = f"stopped at {MAX_FILES} files" if listing.cut else None
        self.store.scanned(folder.id, at, listing.files, cut)  # only the scan's own fields
        now = self.store.folder(folder.id)
        if now is None or now.state == "stopped" or now.spec.folder != folder.spec.folder:
            self.forget(folder.id)  # forgotten during the scan: what it saw is stale
        return taken

    def _watching(self, folder: WatchFolder) -> bool:
        """Whether ``folder`` is still watched as it was when its scan began, and by this
        coordinator (a poller stopped, as when it no longer leads, takes nothing more)."""
        if self._stop.is_set():
            return False
        now = self.store.folder(folder.id)
        return now is not None and now.state == "watching" and now.spec == folder.spec

    def _take(self, folder: WatchFolder, stored: str, path: Path, size: int,
              mtime: int) -> Product | None:  # fmt: skip
        try:
            digest = sha256_of(path)
        except OSError as exc:
            _log.warning("watch %s: cannot read %s: %s", folder.id, stored, exc)
            return None
        if not self._watching(folder):  # stopped while hashing: the next leader takes it
            return None
        first = self.store.taken(digest)
        product = Product(uuid.uuid4().hex, folder.id, stored, size, mtime, digest, "ready",
                          self.wall())  # fmt: skip
        if first is not None:
            product = replace(product, state="duplicate", duplicate_of=first.id)
            self.store.add_product(product)
            self.record(folder.owner, "watch.duplicate",
                        subject={"folder": folder.id, "product": product.id},
                        detail={"path": stored, "first": first.path})  # fmt: skip
            return product
        self.store.add_product(product)
        self.record(folder.owner, "watch.found",
                    subject={"folder": folder.id, "product": product.id},
                    detail={"path": stored, "sha256": digest})  # fmt: skip
        if (folder.spec.mode == "automatic" and folder.spec.profile is not None
                and self._watching(folder)):  # fmt: skip
            product = self.send(folder, product, aoi=folder.spec.profile.get("aoi"),
                                by=folder.owner)  # fmt: skip
        return product

    def send(
        self, folder: WatchFolder, product: Product, *, aoi: dict[str, Any] | MissionAoi | None,
        by: str,
    ) -> Product:  # fmt: skip
        """Submit ``product`` with the folder's profile, on ``aoi`` (None: the whole image).
        Raises ``ValueError`` when it is no longer ``ready`` or ``failed`` (submitted
        meanwhile), so that it never goes to two jobs."""
        with self._sending:
            now = self.store.product(product.id)
            if now is None or now.state not in {"ready", "failed"}:
                raise ValueError(f"product {product.id} is {now.state if now else 'gone'}")
            return self._send(folder, now, aoi=aoi, by=by)

    def _send(
        self, folder: WatchFolder, product: Product, *, aoi: dict[str, Any] | MissionAoi | None,
        by: str,
    ) -> Product:  # fmt: skip
        body: dict[str, Any] = dict(folder.spec.profile or {})
        body.pop("aoi", None)
        if aoi is not None:
            body["aoi"] = aoi.model_dump() if isinstance(aoi, MissionAoi) else aoi
        image: dict[str, Any] = {"path": product.path}
        if folder.spec.licence is not None:
            image["licence"] = folder.spec.licence
        body |= {"owner": folder.owner, "images": [image]}
        try:
            job_id = self.submit(Mission.model_validate(body))
        except Exception as exc:  # refused (ValueError) or not reached: either way, failed
            if not isinstance(exc, ValueError):
                _log.exception("watch %s: cannot submit %s", folder.id, product.path)
            reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            done = replace(product, state="failed", reason=reason, failed_at=self.wall())
            self.store.change_product(done)
            self.record(by, "watch.failed", subject={"folder": folder.id, "product": product.id},
                        detail={"path": product.path, "reason": reason})  # fmt: skip
            return done
        done = replace(product, state="submitted", job_id=job_id, submitted_at=self.wall(),
                       reason=None)  # fmt: skip
        self.store.change_product(done)
        self.record(by, "watch.submit", subject={"folder": folder.id, "product": product.id,
                                                 "job_id": job_id})  # fmt: skip
        return done

    # The poller: a daemon thread that ticks until stopped.

    def start(self, every_s: float = 5.0) -> None:
        if self._thread is not None:
            return
        # A fresh flag each start: a loop from an earlier start still in its round ends
        # after it, rather than running on beside this one.
        self._stop = stop = threading.Event()

        def loop() -> None:
            while not stop.wait(every_s):
                try:
                    self.tick()
                except Exception:
                    _log.exception("watch folders: a scan failed")

        self._thread = threading.Thread(target=loop, name="georeg-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
            self._thread = None


@dataclass(frozen=True, slots=True)
class Notice:
    at: float
    folder: str
    product: str
    path: str
    event: NoticeEvent
    detail: dict[str, Any] = field(default_factory=dict)


def notices(store: WatchStore, owner: str | None, limit: int = 200) -> list[Notice]:
    """What arrived, was queued and finished in ``owner``'s folders (None: every folder),
    newest first."""
    out: list[Notice] = []
    for f in store.folders():
        if owner is not None and f.owner != owner:
            continue
        for p in store.products(f.id):

            def add(at: float, event: NoticeEvent, detail: dict[str, Any] | None = None) -> None:
                out.append(Notice(at, f.id, p.id, p.path, event, detail or {}))  # noqa: B023

            add(p.found_at, "duplicate" if p.state == "duplicate" else "arrived")
            if p.state == "failed":
                add(p.failed_at or p.found_at, "failed", {"reason": p.reason})
            if p.job_id is not None and p.submitted_at is not None:
                add(p.submitted_at, "queued", {"job_id": p.job_id})
            if p.finished_at is not None:
                add(p.finished_at, "finished", {"job_id": p.job_id, "state": p.job_state})
    order = {"arrived": 0, "duplicate": 0, "failed": 1, "queued": 2, "finished": 3}
    out.sort(key=lambda n: (n.at, order[n.event]), reverse=True)
    return out[:limit]


def new_folder(spec: WatchFolderIn, owner: str, at: float) -> WatchFolder:
    return WatchFolder(uuid.uuid4().hex, owner, spec, created_at=at)
