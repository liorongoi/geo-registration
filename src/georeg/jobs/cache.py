"""Workers on sites without shared storage (plan, Phase 5; SRS NFR-EFF-007, NFR-EFF-008).

A worker that cannot see the storage roots runs the same handlers on :class:`FetchedRoots`:
a :class:`~georeg.jobs.storage.StorageRoots` whose files come from the coordinator
(:class:`FileSource`, the gRPC client :class:`~georeg.jobs.remote.RemoteQueue`):

* **inputs** (the images, RPCs, heights, orthophoto, GCPs): fetched whole on first use into
  the machine's :class:`FileCache`, kept while the coordinator's file is unchanged (same
  size and time), and evicted least recently used first once the cache passes its size
  limit; a file a running task uses is never evicted. With a file come its companions in
  its folder, as a shared folder would show them, each on a best-effort basis: every small
  one named after it (``eo.RPB``, ``eo_rpc_org.txt``, ``eo.tif.aux.xml``), then other small
  ones (metadata, a licence file); and with a VRT, the files it names relative to itself.
  (An input replaced at the coordinator while a task reads it is fetched again for the next
  task, as a file replaced on a share mid-task would be read: a mission's inputs are
  expected to stay as they are while it runs.)
* **the job's folder** (``<mission output>/<job id>/``): each task works in a folder of its
  own, filled before it runs with the files of the job it reads (named by the handler), and
  emptied after it: the files it wrote or changed are sent back, and those it removed are
  removed at the coordinator, once the task has succeeded. Tasks on one machine therefore
  never see each other's half-written files.

A fetched file keeps the coordinator's modification time, so what is keyed by a file's
time (a joint block's cache) is the same on every machine.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import sqlite3
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol

from georeg.jobs.orchestrator import JobError
from georeg.jobs.storage import ROOT_NAME, StorageError, StorageRoots, normalize, split
from georeg.jobs.transfer import FileInfo, under

log = logging.getLogger(__name__)

#: A file named after an input and this small comes with it (a sidecar RPC, GDAL's .aux.xml,
#: metadata); a larger one is another image.
NAMED_COMPANION: Final = 64 * 1024 * 1024
#: Another file in an input's folder this small comes with it (metadata, a licence).
SMALL_COMPANION: Final = 1024 * 1024
#: The most of those other files fetched with one input.
MAX_COMPANIONS: Final = 64
#: How deep VRTs naming VRTs are followed.
MAX_VRT_DEPTH: Final = 4


class FileSource(Protocol):
    """Where a machine with no shared storage gets and puts the files of a job it holds a
    task of (:class:`georeg.jobs.remote.RemoteQueue`)."""

    def stat(self, job_id: str, path: str) -> FileInfo | None: ...
    def listing(self, job_id: str, folder: str) -> list[FileInfo]: ...
    def siblings(self, job_id: str, path: str) -> list[FileInfo]: ...
    def fetch(self, job_id: str, path: str, dest: Path) -> None: ...
    def upload(self, job_id: str, path: str, src: Path) -> FileInfo: ...
    def remove(self, job_id: str, path: str) -> None: ...


def _local(base: Path, stored: str) -> Path:
    root, rel = split(stored)
    return base.joinpath(root, *rel.split("/"))


def _fetch_to(source: FileSource, job_id: str, info: FileInfo, dest: Path) -> None:
    """Fetch ``info``'s file to ``dest`` whole (through a temporary file beside it), with
    the coordinator's time."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        source.fetch(job_id, info.path, part)
        if (got := part.stat().st_size) != info.size:
            raise OSError(f"{info.path} changed while fetched ({got} of {info.size} bytes)")
        os.utime(part, ns=(info.mtime_ns, info.mtime_ns))
        os.replace(part, dest)
    finally:
        with contextlib.suppress(FileNotFoundError):
            part.unlink()


class FileCache:
    """A machine's copies of input files, in ``folder``, at most ``limit_bytes`` of them
    (a running task's are kept even past it). One worker process uses a folder at a time:
    its workers share it."""

    def __init__(self, folder: Path, limit_bytes: int) -> None:
        if limit_bytes <= 0:
            raise ValueError(f"a cache holds some bytes, not {limit_bytes}")
        self.base = folder / "files"
        self.limit = limit_bytes
        self.base.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(folder / "index.sqlite3", check_same_thread=False,
                                   isolation_level=None)  # fmt: skip
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, size INTEGER NOT NULL, "
            "mtime_ns INTEGER NOT NULL, used REAL NOT NULL)"
        )
        self._lock = threading.Lock()
        self._fetching: dict[str, threading.Lock] = {}
        self._pins: Counter[str] = Counter()
        self._reconcile()

    def close(self) -> None:
        self._db.close()

    def path(self, stored: str) -> Path:
        return _local(self.base, stored)

    def _reconcile(self) -> None:
        """Forget what is no longer on disk as indexed, and remove what the index does not
        hold (a fetch cut short, a file of an earlier version)."""
        kept: set[Path] = set()
        for stored, size, mtime in self._db.execute("SELECT path, size, mtime_ns FROM files"):
            p = self.path(stored)
            try:
                st = p.stat()
                ok = st.st_size == size and st.st_mtime_ns == mtime
            except OSError:
                ok = False
            if ok:
                kept.add(p)
            else:
                self._db.execute("DELETE FROM files WHERE path = ?", (stored,))
        for dirpath, _, filenames in os.walk(self.base):
            for name in filenames:
                if (p := Path(dirpath) / name) not in kept:
                    with contextlib.suppress(OSError):
                        p.unlink()

    @property
    def size(self) -> int:
        """The bytes the cache holds."""
        with self._lock:
            return int(self._db.execute("SELECT COALESCE(SUM(size), 0) FROM files").fetchone()[0])

    def get(self, info: FileInfo, fetch: Callable[[Path], None]) -> Path:
        """The cached copy of ``info``'s file, fetched with ``fetch`` (to a path it is given)
        unless the copy is current; pinned until :meth:`unpin`."""
        stored = info.path
        with self._lock:
            self._pins[stored] += 1
            lock = self._fetching.setdefault(stored, threading.Lock())
        try:
            with lock:
                with self._lock:
                    row = self._db.execute("SELECT size, mtime_ns FROM files WHERE path = ?",
                                           (stored,)).fetchone()  # fmt: skip
                dest = self.path(stored)
                if row != (info.size, info.mtime_ns) or not dest.is_file():
                    self._make_room(info.size)
                    fetch(dest)
                with self._lock:
                    self._db.execute("INSERT INTO files VALUES (?, ?, ?, ?) ON CONFLICT (path) "
                                     "DO UPDATE SET size = excluded.size, mtime_ns = "
                                     "excluded.mtime_ns, used = excluded.used",
                                     (stored, info.size, info.mtime_ns, time.time()))  # fmt: skip
                return dest
        except BaseException:
            self.unpin(stored)
            raise

    def unpin(self, stored: str) -> None:
        with self._lock:
            self._pins[stored] -= 1
            if self._pins[stored] <= 0:
                del self._pins[stored]

    def _make_room(self, size: int) -> None:
        """Evict the least recently used files not in use until ``size`` more bytes fit."""
        with self._lock:
            total = int(self._db.execute("SELECT COALESCE(SUM(size), 0) FROM files").fetchone()[0])
            if total + size <= self.limit:
                return
            rows = self._db.execute("SELECT path, size FROM files ORDER BY used").fetchall()
            for stored, n in rows:
                if total + size <= self.limit:
                    return
                if stored in self._pins:
                    continue
                with contextlib.suppress(FileNotFoundError):
                    self.path(stored).unlink()
                self._db.execute("DELETE FROM files WHERE path = ?", (stored,))
                total -= n
        log.warning("the file cache holds %d MiB in use by running tasks, past its limit of "
                    "%d MiB", (total + size) >> 20, self.limit >> 20)  # fmt: skip


@dataclass
class _Task:
    job_id: str
    folder: str  # the job's folder, stored
    private: Path  # the task's own copy of it
    seen: set[str] = field(default_factory=set)
    pinned: list[str] = field(default_factory=list)
    sent: dict[Path, tuple[int, int]] = field(default_factory=dict)


def _files_under(folder: Path) -> dict[Path, tuple[int, int]]:
    out = {}
    for dirpath, _, filenames in os.walk(folder):
        for name in filenames:
            p = Path(dirpath) / name
            with contextlib.suppress(OSError):
                st = p.stat()
                out[p] = (st.st_size, st.st_mtime_ns)
    return out


class FetchedRoots(StorageRoots):
    """Storage roots whose files come from ``source`` through ``cache`` (see the module
    notes). Inside :meth:`task`, a stored path resolves to a local copy of its file."""

    def __init__(self, source: FileSource, cache: FileCache) -> None:
        super().__init__({})
        self.source, self.cache = source, cache
        self._tasks = cache.base.parent / "tasks"
        shutil.rmtree(self._tasks, ignore_errors=True)  # an earlier run's, cut short
        self._local = threading.local()

    @property
    def names(self) -> tuple[str, ...]:
        """The roots files were fetched from (their free space is the cache's)."""
        return tuple(sorted(p.name for p in self.cache.base.iterdir() if p.is_dir()))

    def folder(self, root: str) -> Path:
        if not ROOT_NAME.fullmatch(root):
            raise StorageError(f"no storage root {root!r}")
        return self.cache.base / root

    def _task(self) -> _Task | None:
        task: _Task | None = getattr(self._local, "task", None)
        return task

    def resolve(self, stored: str) -> Path:
        stored = normalize(stored)
        task = self._task()
        if task is None:
            return self.cache.path(stored)
        if under(stored, task.folder):
            rel = stored[len(task.folder) + 1 :]
            return task.private.joinpath(*rel.split("/")) if rel else task.private
        self._input(task, stored, companions=True)
        return self.cache.path(stored)

    def store(self, path: str | Path) -> str:
        p = Path(path)
        task = self._task()
        if task is not None and p.is_relative_to(task.private) and p != task.private:
            return normalize(f"{task.folder}/{p.relative_to(task.private).as_posix()}")
        if not p.is_relative_to(self.cache.base) or len(p.relative_to(self.cache.base).parts) < 2:
            raise StorageError(f"{p} is under no storage root")
        root, *rest = p.relative_to(self.cache.base).parts
        return normalize(f"{root}:{'/'.join(rest)}")

    def _input(self, task: _Task, stored: str, *, companions: bool, depth: int = 0) -> None:
        """Have ``stored``'s file in the cache for the task, if it is a file."""
        if stored in task.seen:
            return
        task.seen.add(stored)
        info = self.source.stat(task.job_id, stored)
        if info is None:
            return  # a folder, or nothing: the handler finds out
        self._get(task, info)
        if companions:
            for s in _companions(stored, self.source.siblings(task.job_id, stored)):
                if s.path not in task.seen:
                    task.seen.add(s.path)
                    try:
                        self._get(task, s)
                    except (OSError, JobError) as exc:  # not the file asked for: it runs on
                        log.warning("%s, beside %s, not fetched: %s", s.path, stored, exc)
        if stored.lower().endswith(".vrt") and depth < MAX_VRT_DEPTH:
            for ref in _vrt_sources(self.cache.path(stored), stored):
                self._input(task, ref, companions=False, depth=depth + 1)

    def exists(self, stored: str) -> bool:
        stored = normalize(stored)
        task = self._task()
        if task is not None and under(stored, task.folder) and self.resolve(stored).exists():
            return True  # this task's, perhaps not yet sent
        return task is not None and self.source.stat(task.job_id, stored) is not None

    def send(self, path: Path) -> None:
        """Send the task's file ``path`` back now (other machines see it), not after."""
        task = self._task()
        if task is None:
            raise StorageError(f"{path} is no file of a running task")
        st = path.stat()
        self.source.upload(task.job_id, self.store(path), path)
        task.sent[path] = (st.st_size, st.st_mtime_ns)

    def _get(self, task: _Task, info: FileInfo) -> None:
        self.cache.get(info, lambda dest: _fetch_to(self.source, task.job_id, info, dest))
        task.pinned.append(info.path)

    @contextlib.contextmanager
    def task(self, job_id: str, folder: str, pull: Sequence[str] = ()) -> Iterator[None]:
        """Run a task of ``job_id`` whose job folder is ``folder``: its files in ``pull``
        (paths in the job folder, each a file or a folder) fetched first into a folder of
        the task's own; what the task changed there sent back once it has succeeded."""
        folder = normalize(folder)
        private = self._tasks / uuid.uuid4().hex
        private.mkdir(parents=True)
        task = _Task(job_id, folder, private)
        self._local.task = task
        try:
            for rel in pull:
                for info in self.source.listing(job_id, f"{folder}/{rel}"):
                    _fetch_to(self.source, job_id, info, self.resolve(info.path))
            before = _files_under(private)
            yield
            self._send_back(task, before)
        finally:
            self._local.task = None
            for stored in task.pinned:
                self.cache.unpin(stored)
            shutil.rmtree(private, ignore_errors=True)

    def _send_back(self, task: _Task, before: dict[Path, tuple[int, int]]) -> None:
        """The files the task wrote or changed, to the coordinator; then those it removed,
        removed there."""
        after = _files_under(task.private)
        for p, st in sorted(after.items()):
            if st not in (before.get(p), task.sent.get(p)):
                self.source.upload(task.job_id, self.store(p), p)
        for p in sorted(before.keys() - after.keys()):
            self.source.remove(task.job_id, self.store(p))


def _companions(stored: str, siblings: Sequence[FileInfo]) -> list[FileInfo]:
    """Of the files beside ``stored``: every small one named after it (its name, or its
    name without its last extension, then ``.`` or ``_``), then up to
    :data:`MAX_COMPANIONS` other small ones."""
    name = stored.rpartition("/")[2].lower()
    stems = {name, name.rpartition(".")[0] or name}
    named: list[FileInfo] = []
    other: list[FileInfo] = []
    for s in siblings:
        n = s.path.rpartition("/")[2].lower()
        if s.path == stored:
            continue
        if s.size <= NAMED_COMPANION and any(
            n.startswith(stem) and n[len(stem) : len(stem) + 1] in (".", "_") for stem in stems
        ):
            named.append(s)
        elif s.size <= SMALL_COMPANION and len(other) < MAX_COMPANIONS:
            other.append(s)
    return named + other


def _vrt_sources(vrt: Path, stored: str) -> list[str]:
    """The files a VRT names relative to itself, as stored paths (one that leaves its
    root, or names an absolute path, is left out: GDAL then says it is missing)."""
    try:
        tree = ET.parse(vrt)  # noqa: S314 (a site's own VRT, from its own share)
    except (ET.ParseError, OSError):
        return []
    root, rel = split(stored)
    parent = rel.rpartition("/")[0]
    out = []
    for el in tree.iter("SourceFilename"):
        if el.get("relativeToVRT") != "1" or not el.text:
            continue
        joined = f"{parent}/{el.text.strip()}" if parent else el.text.strip()
        parts: list[str] = []
        for part in joined.replace("\\", "/").split("/"):
            if part == "..":
                if not parts:
                    break
                parts.pop()
            elif part not in ("", "."):
                parts.append(part)
        else:
            with contextlib.suppress(StorageError):
                out.append(normalize(f"{root}:{'/'.join(parts)}"))
    return out


__all__ = ["FetchedRoots", "FileCache", "FileSource"]
