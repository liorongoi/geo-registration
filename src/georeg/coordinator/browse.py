"""The folder browser behind the submission screen (SRS FR-ING-001): what a folder under a
storage root holds, so a user picks images, the orthophoto, DEM tiles and the output folder
instead of typing paths.

Only folders under a storage root are listed, by their stored paths (``root:a/b``): the
browser never shows this machine's own folder names. A link that leads out of its root is
left out, as is anything hidden (a name starting with ``.``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final, Literal, TypedDict

from georeg.jobs.storage import StorageError, StorageRoots, normalize, split

#: The most entries one listing returns; a bigger folder says it was cut.
MAX_ENTRIES: Final = 5000

Kind = Literal["raw", "image", "rpc", "dem", "gcp", "other"]

_IMAGE: Final = (".tif", ".tiff", ".ntf", ".nitf", ".jp2", ".j2k", ".vrt")
_DEM: Final = (".dt0", ".dt1", ".dt2", ".gtx")
#: The RPC sidecars a worker reads (georeg.jobs.registration._SIDECAR_ENDS).
_RPC: Final = (".rpb", "_rpc.txt", ".rpc")
#: Formats satellite images come in with their RPC inside: raw, never an orthophoto.
_RAW: Final = (".ntf", ".nitf")


def _is_rpc_xml(low: str) -> bool:
    return low.startswith("rpc_") and low.endswith(".xml")


class Entry(TypedDict):
    name: str
    path: str  # stored: root:a/b
    size: int  # bytes; 0 for a folder


class Listing(TypedDict):
    root: str
    path: str  # under the root, "" for the root itself
    folders: list[Entry]
    files: list[Entry]
    kinds: dict[str, Kind]  # by file name
    cut: bool


def kind(name: str) -> Kind:
    """What a file is likely to be, by its name alone (the screen's icons and filters)."""
    low = name.lower()
    if low.endswith(_RPC) or _is_rpc_xml(low):
        return "rpc"
    if low.endswith(_DEM):
        return "dem"
    if low.endswith(_IMAGE):
        return "image"
    if low.endswith(".csv"):
        return "gcp"
    return "other"


def _kinds(names: list[str]) -> dict[str, Kind]:
    """Each file's :func:`kind`, with the images of a folder told apart: ``raw`` for a
    satellite image with its RPC (NITF, an RPC sidecar of its own name as GDAL reads it, or
    a DIMAP folder's RPC_*.XML), so the orthophoto picker leaves them out. An image whose
    RPC is inside a GeoTIFF cannot be told by its name and stays ``image``."""
    kinds = {n: kind(n) for n in names}
    lows = {n.lower() for n in names}
    dimap = any(_is_rpc_xml(low) for low in lows)
    for name, k in kinds.items():
        low = name.lower()
        stem = low.rsplit(".", 1)[0]
        if k == "image" and (dimap or low.endswith(_RAW)
                             or any(stem + end in lows for end in _RPC)):  # fmt: skip
            kinds[name] = "raw"
    return kinds


def inside(path: Path, base: Path) -> bool:
    try:
        return path.resolve().is_relative_to(base)
    except (OSError, RuntimeError):  # RuntimeError: a link loop, on Python 3.12
        return False


def list_folder(roots: StorageRoots, root: str, rel: str = "") -> Listing:
    """The folders and files in ``root:rel`` (``rel`` empty for the root itself), sorted by
    name ignoring case. Raises :class:`StorageError` for a bad or unknown path and
    :class:`FileNotFoundError` for a missing folder."""
    folder = roots.folder(root) if not rel else roots.resolve(f"{root}:{rel}")
    rel = split(f"{root}:{rel}")[1] if rel else ""
    base = roots.folder(root).resolve()
    if not folder.is_dir() or not inside(folder, base):
        raise FileNotFoundError(f"no folder {root}:{rel}")
    # Every name is read and sorted before the cut (Lior, 14 Dec 2026), so a big folder
    # shows the same first entries each time; only those kept are looked at further (a
    # file's size is a round trip on a share).
    with os.scandir(folder) as found:
        entries = sorted((e for e in found if not e.name.startswith(".")),
                         key=lambda e: e.name.casefold())  # fmt: skip
    dirs: list[os.DirEntry[str]] = []
    plain: list[os.DirEntry[str]] = []
    prefix = f"{root}:{rel}/" if rel else f"{root}:"
    for e in entries:
        try:
            stored = prefix + e.name
            if normalize(stored) != stored:  # a name a stored path cannot carry
                continue  # (such as a\b on Linux, stored as a/b): not offered
            if e.is_symlink() and not inside(Path(e.path), base):
                continue
            if e.is_dir():
                dirs.append(e)
            elif e.is_file():
                plain.append(e)
        except (OSError, StorageError):  # or gone or unreadable while listed
            continue
    # Folders first, as the screen shows them; then the files that fit.
    folders: list[Entry] = [{"name": e.name, "path": prefix + e.name, "size": 0}
                            for e in dirs[:MAX_ENTRIES]]  # fmt: skip
    if plain:  # a file has one stored path, by its closest root, however it is reached
        prefix = roots.store(folder / plain[0].name)[: -len(plain[0].name)]
    files: list[Entry] = []
    for e in plain[: MAX_ENTRIES - len(folders)]:
        try:
            files.append({"name": e.name, "path": prefix + e.name, "size": e.stat().st_size})
        except OSError:  # gone while listed
            continue
    cut = len(dirs) + len(plain) > MAX_ENTRIES
    return {"root": root, "path": rel, "folders": folders, "files": files,
            "kinds": _kinds([f["name"] for f in files]), "cut": cut}  # fmt: skip


__all__ = ["MAX_ENTRIES", "Entry", "Listing", "kind", "list_folder"]
