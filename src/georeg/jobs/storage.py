"""Named storage roots: how jobs refer to files (plan, Phase 2, "Paths").

A job never stores an absolute path. It stores ``root:relative/path``: the name of a
storage root (such as ``inputs``, ``height`` or ``outputs``) and a path under it, always
with forward slashes. Each machine maps the names to its own folders (``/mnt/share`` on a
Linux node, ``\\\\server\\share`` or ``N:\\`` on a Windows one), so the same job resolves on
every node, and a site that moves its data, or moves to another OS or to OpenShift, remaps
the roots and keeps its jobs (the Phase 6 migration tool relies on this).

A stored path cannot leave its root: ``..`` parts, absolute paths and drive letters are
refused.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Final

ROOT_NAME: Final = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_CONTROL: Final = re.compile(r"[\x00-\x1f]")
#: Longest stored path, in characters (Windows long paths reach 32,767).
MAX_STORED: Final = 4096


class StorageError(ValueError):
    """A stored path that is malformed, names an unknown root or leaves its root."""


def _parts(rel: str) -> tuple[str, ...]:
    """The parts of a path under a root, checked: no empty, ``.`` or ``..`` parts, no
    drive or absolute path, no control characters."""
    if not rel:
        raise StorageError("a stored path needs a path after its root")
    if _CONTROL.search(rel):
        raise StorageError("a stored path may not hold control characters")
    posix = rel.replace("\\", "/")
    if posix.startswith("/") or ":" in posix[:3]:  # /a, \\server\share, \a, C:\a, C:a
        raise StorageError(f"{rel!r} is absolute; give it relative to its root")
    parts = tuple(posix.split("/"))
    if any(p in {"", ".", ".."} for p in parts):
        raise StorageError(f"{rel!r}: empty, '.' and '..' parts are not allowed")
    # On Windows a part such as "D:" or "C:x" starts a path on another drive, "f:s" names
    # an NTFS stream, and a trailing space or dot is dropped: none may appear anywhere.
    if ":" in posix or any(p[-1] in " ." for p in parts):
        raise StorageError(f"{rel!r}: ':' and parts ending in a space or '.' are not allowed")
    return parts


def split(stored: str) -> tuple[str, str]:
    """``root:a/b`` as ``("root", "a/b")``, checked and in the stored form (forward
    slashes)."""
    if len(stored) > MAX_STORED:
        raise StorageError(f"a stored path holds at most {MAX_STORED} characters")
    root, sep, rel = stored.partition(":")
    if not sep or not ROOT_NAME.fullmatch(root):
        raise StorageError(f"expected root:path with a lower-case root name, got {stored!r}")
    return root, "/".join(_parts(rel))


def parent(stored: str) -> tuple[str, str]:
    """``stored``'s root and the folder that holds it under the root (empty at the top)."""
    root, rel = split(stored)
    return root, rel.rpartition("/")[0]


def join(root: str, folder: str, name: str) -> str:
    """The stored path of ``name`` in ``folder`` of ``root`` (``folder`` empty at the top),
    checked."""
    return normalize(f"{root}:{folder}/{name}" if folder else f"{root}:{name}")


def normalize(stored: str) -> str:
    """The one stored form of ``stored`` (forward slashes), checked."""
    root, rel = split(stored)
    return f"{root}:{rel}"


class StorageRoots:
    """This machine's folder for each root name."""

    def __init__(self, roots: Mapping[str, str | Path] | None = None) -> None:
        self._roots: dict[str, Path] = {}
        for name, folder in (roots or {}).items():
            if not ROOT_NAME.fullmatch(name):
                raise StorageError(f"a root name is lower-case letters, digits, - and _: "
                                   f"{name!r}")  # fmt: skip
            path = Path(folder)
            if not path.is_absolute():
                raise StorageError(f"root {name}: give an absolute folder, not {folder}")
            self._roots[name] = path

    def add(self, name: str, folder: str | Path) -> None:
        """Adds a storage root, for everyone who shares this object, at once."""
        if name in self._roots:
            raise StorageError(f"root {name} is there already")
        # A new mapping, not a changed one: another thread may be going through it.
        self._roots = {**self._roots, **StorageRoots({name: folder})._roots}

    @classmethod
    def parse(cls, items: Iterable[str]) -> StorageRoots:
        """From ``name=folder`` items (the command line's ``--root``)."""
        roots: dict[str, str] = {}
        for item in items:
            name, sep, folder = item.partition("=")
            if not sep or not folder:
                raise StorageError(f"expected name=folder, got {item!r}")
            if name in roots:
                raise StorageError(f"root {name} given twice")
            roots[name] = folder
        return cls(roots)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._roots)

    def folder(self, root: str) -> Path:
        """The folder of storage root ``root`` on this machine."""
        base = self._roots.get(root)
        if base is None:
            known = ", ".join(sorted(self._roots)) or "none"
            raise StorageError(f"no storage root {root!r} on this machine (roots: {known})")
        return base

    def resolve(self, stored: str) -> Path:
        """The file ``stored`` (``root:a/b``) names on this machine."""
        root, rel = split(stored)
        # split refused every part that could leave the root ("..", a drive, a root).
        return self.folder(root).joinpath(*rel.split("/"))

    def task(
        self, job_id: str, folder: str, pull: Sequence[str] = ()
    ) -> AbstractContextManager[None]:
        """Around a task of ``job_id``, whose job folder is ``folder`` and which reads the
        files ``pull`` names in it: nothing to do where the roots are this machine's own
        folders (:class:`georeg.jobs.cache.FetchedRoots` fetches and sends them back)."""
        return contextlib.nullcontext()

    def exists(self, stored: str) -> bool:
        """Whether the file or folder ``stored`` is there, as every machine sees it."""
        return self.resolve(stored).exists()

    def send(self, path: Path) -> None:
        """Make the file ``path``, written in a task's job folder, seen by every machine
        now: it already is, on a share."""

    def store(self, path: str | Path) -> str:
        """The stored form of ``path``, under the root that holds it most closely."""
        p = Path(path)
        best: tuple[int, str, Path] | None = None
        for name, base in self._roots.items():
            if p.is_relative_to(base) and p != base:
                depth = len(base.parts)
                if best is None or depth > best[0]:
                    best = (depth, name, base)
        if best is None:
            raise StorageError(f"{p} is under no storage root")
        _, name, base = best
        return normalize(f"{name}:{p.relative_to(base).as_posix()}")
