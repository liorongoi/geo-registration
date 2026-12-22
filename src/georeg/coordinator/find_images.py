"""Every image in a folder and its subfolders, full-size images told from previews (SRS
FR-ING-001): a supplier's delivery nests its images some folders deep, beside small previews
of the same scenes.

A full-size image is one georeg can correct: it has an RPC. A preview has none, or is a
small fraction of the largest image beside it. Only headers are read, never pixels.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, TypedDict

from rasterio._err import CPLE_BaseError
from rasterio.errors import RasterioError

from georeg.coordinator.browse import Entry, list_folder
from georeg.jobs.storage import StorageError, StorageRoots, parent
from georeg.parsers.raster import open_raster
from georeg.parsers.rpc import RpcFormatError, quiet_georef, read_rpc

#: The most images one search returns, and the most folders it looks in.
MAX_FOUND: Final = 1000
MAX_FOLDERS: Final = 2000
#: A preview's longest side, in pixels, at most; and as a part of the largest image's in
#: its folder, below. A multispectral image is a quarter of its panchromatic one: no preview.
PREVIEW_SIDE: Final = 3000
PREVIEW_PART: Final = 0.25
#: Headers read at once: on a share, each is a few round trips.
_READERS: Final = 8


class Found(Entry):
    below: str  # its path under the folder looked in
    width: int  # pixels; 0 when it cannot be read
    height: int
    rpc: bool
    preview: bool


class FoundImages(TypedDict):
    images: list[Found]  # by folder, then name
    cut: bool  # more than MAX_FOUND images or MAX_FOLDERS folders: not all are here


def find_images(
    roots: StorageRoots,
    root: str,
    rel: str = "",
    skip: Callable[[str], bool] = lambda _: False,
    *,
    deep: bool = True,
) -> FoundImages:
    """The images in ``root:rel`` and (``deep``) below it, but not in folders whose name
    ``skip`` says.
    Links to folders are not followed. Raises as :func:`list_folder` for ``rel`` itself."""
    files: list[tuple[Entry, str]] = []  # each with its path under ``rel``
    beside: dict[Path, dict[str, Path]] = {}  # each folder's files, by lower-case name
    waiting, seen, cut = [rel], 0, False
    while waiting:
        if seen == MAX_FOLDERS or len(files) > MAX_FOUND:
            cut = True
            break
        here = waiting.pop()
        seen += 1
        try:
            listing = list_folder(roots, root, here)
        except (OSError, StorageError):  # gone or not ours to read
            if here == rel:
                raise
            continue
        cut |= listing["cut"]
        folder = roots.resolve(f"{root}:{here}") if here else roots.folder(root)
        beside[folder] = {f["name"].lower(): folder / f["name"] for f in listing["files"]}
        under = here[len(rel) :].lstrip("/") + "/" if here != rel else ""
        files += [(f, under + f["name"]) for f in listing["files"]
                  if listing["kinds"][f["name"]] in {"raw", "image"}]  # fmt: skip
        below = [f["path"].partition(":")[2] for f in listing["folders"]
                 if deep and not skip(f["name"]) and not _is_link(folder / f["name"])]  # fmt: skip
        waiting += reversed(below)  # the next folder looked in is the first by name
    cut |= len(files) > MAX_FOUND
    files = files[:MAX_FOUND]
    with quiet_georef(), ThreadPoolExecutor(_READERS, thread_name_prefix="find-images") as pool:
        paths = [roots.resolve(f["path"]) for f, _ in files]
        heads = list(pool.map(lambda p: _head(p, beside.get(p.parent)), paths))
    largest: defaultdict[tuple[str, str], int] = defaultdict(int)
    for (f, _), (width, height, _) in zip(files, heads, strict=True):
        at = parent(f["path"])
        largest[at] = max(largest[at], width, height)
    images: list[Found] = []
    for (f, inside), (width, height, rpc) in zip(files, heads, strict=True):
        side = max(width, height)
        small = side <= PREVIEW_SIDE and side < PREVIEW_PART * largest[parent(f["path"])]
        images.append({**f, "below": inside, "width": width, "height": height, "rpc": rpc,
                       "preview": small or not rpc})  # fmt: skip
    return {"images": images, "cut": cut}


def previews_among(roots: StorageRoots, stored: Iterable[str]) -> list[str]:
    """Which of the images ``stored`` are no full-size images: georeg cannot correct them."""
    wanted = list(stored)
    small = {i["path"] for root, folder in {parent(p) for p in wanted}
             for i in find_images(roots, root, folder, deep=False)["images"]
             if i["preview"]}  # fmt: skip
    return [p for p in wanted if p in small]


def _is_link(folder: Path) -> bool:
    """A link, or Windows' junction: it may lead back up."""
    return folder.is_symlink() or folder.is_junction()


def _head(path: Path, beside: dict[str, Path] | None) -> tuple[int, int, bool]:
    """The image's width and height, and whether it has a usable RPC; zeros when it cannot be
    read."""
    try:
        with open_raster(path) as src:
            try:
                read_rpc(path, src, beside)
            except RpcFormatError:
                return src.width, src.height, False
            return src.width, src.height, True
    except (RasterioError, CPLE_BaseError, OSError, ValueError):
        return 0, 0, False


__all__ = ["MAX_FOLDERS", "MAX_FOUND", "Found", "FoundImages", "find_images", "previews_among"]
