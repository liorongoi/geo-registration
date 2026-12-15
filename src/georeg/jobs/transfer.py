"""Files under the storage roots, read and written whole on behalf of a worker that cannot
see them (plan, Phase 5, "Sites without shared storage").

The coordinator's side: what :class:`~georeg.jobs.remote.WorkerService` does with a stored
path (``root:a/b``) once it has checked that the worker may: its facts, the files under a
folder, its bytes in chunks, a file written whole from chunks, a file removed. Stored paths
are checked as everywhere (:func:`georeg.jobs.storage.split`): none leaves its root.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from georeg.jobs.storage import StorageError, StorageRoots, normalize, split

#: The bytes of one message of a file's transfer.
CHUNK: Final = 1024 * 1024
#: The most files a listing returns: a job folder holds a few per image.
MAX_LISTED: Final = 100_000


@dataclass(frozen=True)
class FileInfo:
    """A file's stored path, size and modification time (nanoseconds, the coordinator's
    clock): a cached copy with the same size and time is the file."""

    path: str
    size: int
    mtime_ns: int

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "mtime_ns": self.mtime_ns}

    @classmethod
    def from_json(cls, d: Any) -> FileInfo:
        if not isinstance(d, dict):
            raise ValueError("a file's facts are a JSON object")
        size, mtime = d.get("size"), d.get("mtime_ns")
        if not isinstance(size, int) or not isinstance(mtime, int) or size < 0:
            raise ValueError("a file's size and time are whole numbers")
        return cls(normalize(str(d.get("path"))), size, mtime)


def under(stored: str, folder: str) -> bool:
    """Whether ``stored`` is ``folder`` or a path inside it (both in the stored form)."""
    return stored == folder or stored.startswith(folder.rstrip("/") + "/")


def _contained(roots: StorageRoots, stored: str, path: Path) -> bool:
    """Whether ``path`` (``stored``'s, or a folder of it) stays in its root where its links
    lead, as the MCP reads check (:mod:`georeg.coordinator.mcp_jobs`)."""
    try:
        base = roots.folder(split(stored)[0]).resolve()
        return path.resolve(strict=True).is_relative_to(base)
    except (OSError, RuntimeError):  # missing, or a link loop
        return False


def _info(roots: StorageRoots, stored: str, path: Path) -> FileInfo | None:
    """``stored``'s facts, if it is a file that stays in its root."""
    try:
        st = path.stat()
    except OSError:
        return None
    if not path.is_file() or not _contained(roots, stored, path):
        return None
    return FileInfo(stored, st.st_size, st.st_mtime_ns)


def stat(roots: StorageRoots, stored: str) -> FileInfo | None:
    """The facts of the file ``stored`` names; None if there is no file there (a folder
    is none)."""
    stored = normalize(stored)
    return _info(roots, stored, roots.resolve(stored))


def listing(roots: StorageRoots, folder: str) -> list[FileInfo]:
    """Every file under ``folder``, at any depth (``folder`` itself, if it is a file)."""
    folder = normalize(folder)
    base = roots.resolve(folder)
    out: list[FileInfo] = []
    if not base.is_dir():
        return [] if (info := _info(roots, folder, base)) is None else [info]
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames.sort()
        rel = Path(dirpath).relative_to(base).as_posix()
        prefix = folder if rel == "." else f"{folder}/{rel}"
        for name in sorted(filenames):
            try:
                stored = normalize(f"{prefix}/{name}")
            except StorageError:
                continue  # a name no stored path may hold (":", a trailing dot)
            if (info := _info(roots, stored, Path(dirpath) / name)) is not None:
                out.append(info)
                if len(out) > MAX_LISTED:
                    raise ValueError(f"{folder} holds more than {MAX_LISTED} files")
    return out


def siblings(roots: StorageRoots, stored: str) -> list[FileInfo]:
    """The files beside ``stored``, in its folder only."""
    root, rel = split(stored)
    parent = rel.rpartition("/")[0]
    base = roots.resolve(f"{root}:{parent}") if parent else roots.folder(root)
    out = []
    with contextlib.suppress(OSError):
        for p in sorted(base.iterdir())[:MAX_LISTED]:
            try:
                name = normalize(f"{root}:{parent + '/' if parent else ''}{p.name}")
            except StorageError:
                continue
            if (info := _info(roots, name, p)) is not None:
                out.append(info)
    return out


def read(roots: StorageRoots, stored: str, offset: int = 0) -> Iterator[bytes]:
    """The bytes of the file ``stored`` from ``offset``, in chunks of :data:`CHUNK`."""
    stored = normalize(stored)
    path = roots.resolve(stored)
    if offset < 0:
        raise ValueError("a read starts at byte 0 or later")
    if _info(roots, stored, path) is None:
        raise FileNotFoundError(f"no file {stored}")
    with path.open("rb") as f:
        f.seek(offset)
        while chunk := f.read(CHUNK):
            yield chunk


def write(roots: StorageRoots, stored: str, chunks: Iterable[bytes]) -> FileInfo:
    """Write the file ``stored`` from ``chunks``, whole: through a temporary file in its
    folder, renamed over it once every byte is written (a transfer cut short leaves the
    file as it was)."""
    stored = normalize(stored)
    path = roots.resolve(stored)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not _contained(roots, stored, path.parent):
        raise StorageError(f"{stored}: its folder leads outside its root")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            for chunk in chunks:
                f.write(chunk)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    info = _info(roots, stored, path)
    if info is None:  # pragma: no cover - removed in between by someone else
        raise FileNotFoundError(stored)
    return info


def remove(roots: StorageRoots, stored: str, keep: str) -> None:
    """Remove the file ``stored``, then each folder above it left empty, up to (not
    including) the folder ``keep``."""
    stored, keep = normalize(stored), normalize(keep)
    if not under(stored, keep) or stored == keep:
        raise StorageError(f"{stored} is not inside {keep}")
    path = roots.resolve(stored)
    if not _contained(roots, stored, path.parent):
        raise StorageError(f"{stored}: its folder leads outside its root")
    with contextlib.suppress(FileNotFoundError):
        path.unlink()
    top = roots.resolve(keep)
    parent = path.parent
    while parent != top and parent.is_relative_to(top):
        try:
            parent.rmdir()
        except OSError:
            break  # not empty, or gone
        parent = parent.parent
