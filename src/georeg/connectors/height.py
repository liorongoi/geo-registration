"""Height tiles from folders on the file share: GeoTIFF and DTED (FR-DTM-001, FR-DTM-003).

The admin lists the height folders in priority order (for example GLO-30, then SRTM, then
DTED), each with the vertical datum its heights are above, and gives one geoid grid per
datum. Nothing is guessed from file names: a folder's datum is what the admin wrote.

:func:`index_folder` reads the headers of every ``.tif``, ``.tiff``, ``.dt0``, ``.dt1`` and
``.dt2`` file under a folder (pixel data is not read) and keeps the result as a JSON index,
so a second scan reopens only files whose size or time changed. A file that does not open,
or is not in geographic coordinates, is listed as a problem and left out.

:func:`plan_heights` turns the indexes into the ordered sources a job needs over an area
(for :meth:`georeg.geometry.height.HeightService.from_sources`) and, before the job starts,
reports the parts of the area no tile covers. Coverage is by tile footprint: a void inside
a tile is found when the heights are read, as NaN posts, and so is the outer half pixel
of the share's whole coverage, past its last post centres.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

import numpy as np
import rasterio
import rasterio.errors
from pydantic import BaseModel, ConfigDict, Field, model_validator

from georeg.geometry.height import Bounds, HeightSource, check_geographic
from georeg.jobs.mission import StoredPath
from georeg.jobs.storage import ROOT_NAME, StorageRoots, normalize
from georeg.parsers.raster import open_raster
from georeg.qa.report import atomic_write

#: File name endings read as height tiles (compared without case).
SUFFIXES: Final = (".tif", ".tiff", ".dt0", ".dt1", ".dt2")
INDEX_FORMAT: Final = 1
#: Coverage is checked on cells of this size, in degrees (about 100 m), and on at most
#: :data:`MAX_CELLS` cells across the larger side of the area.
COVERAGE_CELL_DEG: Final = 1 / 1200
MAX_CELLS: Final = 2000
#: The most gap boxes a plan lists; the uncovered share always counts them all.
MAX_GAPS: Final = 50

Datum = Literal["egm2008", "egm96", "ellipsoid"]
SourceName = Annotated[str, Field(pattern=f"^{ROOT_NAME.pattern}$")]


class HeightFolder(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The source's name, as reports show it (for example glo30, srtm, dted).
    name: SourceName
    #: The folder, as a stored path (``root:path``).
    folder: StoredPath
    #: What the heights are above: a geoid model, or the WGS 84 ellipsoid.
    datum: Datum


class HeightConfig(BaseModel):
    """The height folders in priority order, and a geoid grid per datum used."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    folders: Annotated[tuple[HeightFolder, ...], Field(min_length=1, max_length=16)]
    geoids: Mapping[Literal["egm2008", "egm96"], StoredPath] = {}

    @model_validator(mode="after")
    def _check(self) -> HeightConfig:
        names = [f.name for f in self.folders]
        if len(set(names)) != len(names):
            raise ValueError(f"height folder names repeat: {', '.join(names)}")
        missing = sorted({f.datum for f in self.folders} - {"ellipsoid", *self.geoids})
        if missing:
            raise ValueError(f"no geoid grid given for {', '.join(missing)}")
        return self


@dataclass(frozen=True, slots=True)
class Tile:
    path: str  # stored path
    size: int
    mtime_ns: int
    bounds: Bounds  # W, S, E, N degrees
    res: float  # degrees per pixel, the larger of x and y


@dataclass(frozen=True, slots=True)
class FolderIndex:
    folder: str
    tiles: tuple[Tile, ...]
    problems: tuple[tuple[str, str], ...]  # (stored path, why)
    reused: int = 0

    def to_json(self) -> dict[str, object]:
        return {
            "format": INDEX_FORMAT,
            "folder": self.folder,
            "tiles": [[t.path, t.size, t.mtime_ns, list(t.bounds), t.res] for t in self.tiles],
            "problems": [list(p) for p in self.problems],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> FolderIndex | None:
        """The index in ``data``; None for another format."""
        if data.get("format") != INDEX_FORMAT:
            return None
        tiles = tuple(
            Tile(
                str(p),
                int(s),
                int(m),
                (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                float(r),
            )
            for p, s, m, b, r in data["tiles"]  # type: ignore[attr-defined]
        )
        problems = tuple((str(p), str(w)) for p, w in data["problems"])  # type: ignore[attr-defined]
        return cls(str(data["folder"]), tiles, problems)


def _read_tile(path: Path, stored: str, st: os.stat_result) -> Tile:
    # The format the name says, nothing else: GDAL picks a format by content, and a VRT
    # named .tif could point at other files.
    driver = "DTED" if path.suffix.lower().startswith(".dt") else "GTiff"
    with open_raster(path, driver=driver) as src:
        check_geographic(src.crs, path.name)
        t = src.transform
        if t.b or t.d:
            raise ValueError("the grid is rotated")
        if t.a <= 0 or t.e >= 0:
            raise ValueError("the grid is not north-up")
        w, s, e, n = src.bounds
    if not (-180.5 <= w < e <= 180.5 and -90.5 <= s < n <= 90.5):
        raise ValueError(f"bounds out of range: {w}, {s}, {e}, {n}")
    return Tile(stored, st.st_size, st.st_mtime_ns, (w, s, e, n), max(abs(t.a), abs(t.e)))


def index_folder(
    folder: HeightFolder, roots: StorageRoots, previous: FolderIndex | None = None
) -> FolderIndex:
    """Index the height tiles under ``folder``, reusing ``previous`` for unchanged files.

    Symbolic links to folders are not followed; a link to a file is read like the file.
    """
    base = roots.resolve(folder.folder)
    if not base.is_dir():
        raise FileNotFoundError(f"height folder {folder.name}: {folder.folder} is not a folder")
    known = (
        {t.path: t for t in previous.tiles} if previous and previous.folder == folder.folder else {}
    )
    tiles: list[Tile] = []
    problems: list[tuple[str, str]] = []
    reused = 0

    def unreadable(exc: OSError) -> None:
        rel = Path(exc.filename).relative_to(base).as_posix() if exc.filename else ""
        problems.append((f"{folder.folder}/{rel}".rstrip("/"), exc.strerror or str(exc)))

    # Only headers are read: GDAL need not list each tile's folder for side files.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        for dirpath, dirnames, filenames in os.walk(base, onerror=unreadable):
            dirnames.sort()
            for name in sorted(filenames):
                if not name.lower().endswith(SUFFIXES):
                    continue
                path = Path(dirpath, name)
                stored = f"{folder.folder}/{path.relative_to(base).as_posix()}"
                try:
                    if normalize(stored) != stored:
                        raise ValueError("the file name cannot be a stored path")
                    st = path.stat()
                    old = known.get(stored)
                    if old and (old.size, old.mtime_ns) == (st.st_size, st.st_mtime_ns):
                        tiles.append(old)
                        reused += 1
                    else:
                        tiles.append(_read_tile(path, stored, st))
                except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
                    problems.append(
                        (stored, str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
                    )
    return FolderIndex(folder.folder, tuple(tiles), tuple(problems), reused)


def index_path(cache: Path, folder: HeightFolder) -> Path:
    return cache / f"heights-{folder.name}.json"


def load_index(cache: Path, folder: HeightFolder) -> FolderIndex | None:
    """The index kept for ``folder``, or None when there is none for that folder."""
    try:
        data = json.loads(index_path(cache, folder).read_text("utf-8"))
        index = FolderIndex.from_json(data)
    except FileNotFoundError:
        return None
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):  # damaged: again
        return None
    return index if index is not None and index.folder == folder.folder else None


def update_index(folder: HeightFolder, roots: StorageRoots, cache: Path) -> FolderIndex:
    """Index ``folder`` again, reusing and then replacing the kept index."""
    cache.mkdir(parents=True, exist_ok=True)
    index = index_folder(folder, roots, load_index(cache, folder))
    body = json.dumps(index.to_json(), separators=(",", ":")).encode()
    atomic_write(index_path(cache, folder), lambda p: p.write_bytes(body))
    return index


@dataclass(frozen=True, slots=True)
class SourcePlan:
    name: str
    datum: Datum
    tiles: tuple[str, ...]  # stored paths
    geoid: str | None  # stored path
    covered: float  # share of the area this source's tiles cover


@dataclass(frozen=True, slots=True)
class HeightPlan:
    """What a job over ``bounds`` reads, and what no tile covers."""

    bounds: Bounds
    sources: tuple[SourcePlan, ...]  # in priority order; only sources with tiles here
    covered: float  # share of the area some tile covers
    gaps: tuple[Bounds, ...]  # the largest uncovered boxes, at most MAX_GAPS

    @property
    def complete(self) -> bool:
        return self.covered >= 1.0

    def height_sources(self, roots: StorageRoots) -> list[HeightSource]:
        """The sources for :meth:`HeightService.from_sources`, as files on this machine."""
        return [
            HeightSource(
                s.name,
                tuple(roots.resolve(t) for t in s.tiles),
                roots.resolve(s.geoid) if s.geoid else None,
            )
            for s in self.sources
        ]

    def to_json(self) -> dict[str, object]:
        return {
            "bounds": list(self.bounds),
            "complete": self.complete,
            "covered": round(self.covered, 6),
            "gaps": [list(g) for g in self.gaps],
            "sources": [
                {
                    "name": s.name,
                    "datum": s.datum,
                    "geoid": s.geoid,
                    "covered": round(s.covered, 6),
                    "tiles": list(s.tiles),
                }
                for s in self.sources
            ],
        }


def _check_bounds(bounds: Bounds) -> None:
    w, s, e, n = bounds
    if not (-180.0 <= w < e <= 180.0 and -90.0 <= s < n <= 90.0):
        raise ValueError(f"expected W < E within +-180 and S < N within +-90, got {bounds}")


def _overlaps(a: Bounds, b: Bounds) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _cells(bounds: Bounds) -> tuple[int, int]:
    w, s, e, n = bounds
    step = max(COVERAGE_CELL_DEG, max(e - w, n - s) / MAX_CELLS)
    return max(1, math.ceil((n - s) / step)), max(1, math.ceil((e - w) / step))


def _mask(tiles: Sequence[Tile], bounds: Bounds, shape: tuple[int, int]) -> np.ndarray:
    """Cells of ``bounds`` (row 0 north) whose centre is inside some tile's footprint."""
    w, s, e, n = bounds
    rows, cols = shape
    dx, dy = (e - w) / cols, (n - s) / rows
    out = np.zeros(shape, bool)
    for t in tiles:
        tw, ts, te, tn = t.bounds
        c0, c1 = math.ceil((tw - w) / dx - 0.5), math.floor((te - w) / dx - 0.5) + 1
        r0, r1 = math.ceil((n - tn) / dy - 0.5), math.floor((n - ts) / dy - 0.5) + 1
        out[max(r0, 0) : max(r1, 0), max(c0, 0) : max(c1, 0)] = True
    return out


def _gap_boxes(gap: np.ndarray, bounds: Bounds) -> list[Bounds]:
    """Uncovered cells as boxes: runs along each row, joined with the same run in the row
    below; the largest first."""
    w, s, e, n = bounds
    rows, cols = gap.shape
    dx, dy = (e - w) / cols, (n - s) / rows
    open_runs: dict[tuple[int, int], int] = {}  # (c0, c1) -> first row
    boxes: list[tuple[int, int, int, int]] = []  # r0, r1, c0, c1
    for r in range(rows + 1):
        runs: set[tuple[int, int]] = set()
        if r < rows:
            edges = np.flatnonzero(np.diff(np.concatenate(([0], gap[r].view(np.int8), [0]))))
            runs = {(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)}
        ended = [run for run in open_runs if run not in runs]
        boxes.extend((open_runs.pop(run), r, *run) for run in ended)
        for run in runs:
            open_runs.setdefault(run, r)
    boxes.sort(key=lambda b: (-(b[1] - b[0]) * (b[3] - b[2]), b))
    return [(w + c0 * dx, n - r1 * dy, w + c1 * dx, n - r0 * dy) for r0, r1, c0, c1 in boxes]


def plan_heights(
    config: HeightConfig, indexes: Mapping[str, FolderIndex], bounds: Bounds
) -> HeightPlan:
    """The sources over ``bounds`` in the config's order, and the uncovered parts.

    ``indexes`` maps each folder's name to its index; a folder with no index is an error,
    so a plan never quietly skips a source.
    """
    _check_bounds(bounds)
    shape = _cells(bounds)
    covered = np.zeros(shape, bool)
    sources: list[SourcePlan] = []
    for folder in config.folders:
        index = indexes.get(folder.name)
        if index is None or index.folder != folder.folder:
            raise ValueError(f"height folder {folder.name} has no index: index it first")
        here = [t for t in index.tiles if _overlaps(t.bounds, bounds)]
        if not here:
            continue
        mine = _mask(here, bounds, shape)
        covered |= mine
        geoid = None if folder.datum == "ellipsoid" else config.geoids[folder.datum]
        sources.append(SourcePlan(folder.name, folder.datum, tuple(t.path for t in here),
                                  geoid, float(mine.mean())))  # fmt: skip
    gaps = _gap_boxes(~covered, bounds) if not covered.all() else []
    return HeightPlan(bounds, tuple(sources), float(covered.mean()), tuple(gaps[:MAX_GAPS]))
