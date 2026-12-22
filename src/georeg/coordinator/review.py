"""The before/after review of a finished image (SRS FR-REV-002): web-map tiles of the image
through the supplier's RPC and through the corrected one, over tiles of the orthophoto.

It uses only what a run already wrote: the image as delivered, and the corrected RPC as the
``.RPB`` the export put beside the QA JSON (for an AOI clipped to the area, the clip and its
``.RPB``). A tile is drawn with the engine's own orthorectification
(:func:`georeg.geometry.ortho.orthorectify`) over the mission's DEM, so a shift between the
two halves and the orthophoto is the RPC's, not the viewer's.

Tiles are 256 px Web Mercator (EPSG:3857) tiles in the usual z/x/y scheme. Each file is
stretched between its 2nd and 98th percentiles over the whole file, found once from a
small read and kept, so neighbouring tiles match; pixels with no data are transparent.
"""

from __future__ import annotations

import functools
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final

import numpy as np
import rasterio
import rasterio.warp
from fastapi import Path as PathParam
from PIL import Image
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.enums import Resampling as RioResampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

from georeg.coordinator.chips import percentiles, png, to_8bit
from georeg.geometry.height import HeightService
from georeg.geometry.ortho import TargetGrid, orthorectify
from georeg.geometry.rpc import RpcModel, corners_to_ground
from georeg.jobs.model import PROVISIONAL
from georeg.parsers.raster import open_raster
from georeg.parsers.rpc import open_image, read_rpc
from georeg.parsers.rpc_write import read_rpc_file

TILE: Final = 256
MAX_ZOOM: Final = 24
#: Half the width of the Web Mercator world, metres.
_HALF: Final = 20037508.342789244
_MERCATOR: Final = CRS.from_epsg(3857)
#: The largest QA JSON a review reads.
MAX_QA_BYTES: Final = 5_000_000
#: Pixels read to find a file's stretch: enough for its percentiles, cheap from overviews.
_SAMPLE: Final = 1024


def _clear() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (TILE, TILE)).save(buf, format="PNG")
    return buf.getvalue()


#: A tile with nothing on it.
EMPTY_TILE: Final = _clear()


TileZ = Annotated[int, PathParam(ge=0, le=MAX_ZOOM)]
TileXY = Annotated[int, PathParam(ge=0)]


def tile_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """The tile's west, south, east, north in Web Mercator metres. ValueError if it does
    not exist."""
    n = 1 << z
    if not (0 <= z <= MAX_ZOOM and 0 <= x < n and 0 <= y < n):
        raise ValueError(f"no tile {z}/{x}/{y}")
    size = 2 * _HALF / n
    west, north = -_HALF + x * size, _HALF - y * size
    return west, north - size, west + size, north


@functools.lru_cache(maxsize=64)
def _levels(path: Path, mtime_ns: int, bands: tuple[int, ...]) -> tuple[tuple[float, float], ...]:
    """Each band's 2nd and 98th percentiles over the file; ``mtime_ns`` keys the cache, so
    a file written again is read again."""
    del mtime_ns
    with open_image(path) as src:
        scale = max(1.0, max(src.width, src.height) / _SAMPLE)
        shape = (len(bands), max(1, round(src.height / scale)), max(1, round(src.width / scale)))
        data = src.read(list(bands), out_shape=shape, resampling=RioResampling.average)
        valid = src.read_masks(bands[0], out_shape=shape[1:]) > 0
    return tuple(percentiles(band, valid) for band in data)


def levels(path: Path, bands: tuple[int, ...]) -> tuple[tuple[float, float], ...]:
    return _levels(path, path.stat().st_mtime_ns, bands)


def _png(values: np.ndarray, valid: np.ndarray, lv: tuple[tuple[float, float], ...]) -> bytes:
    """``values`` (k, h, w) stretched by ``lv``, transparent where not ``valid``."""
    out = np.stack([to_8bit(band, lo, hi) for band, (lo, hi) in zip(values, lv, strict=True)])
    return png(out, (valid * 255).astype(np.uint8))


@dataclass(frozen=True, slots=True)
class _Drawn:
    """An image as its tiles draw it: its model, its ground box over the whole height
    range the model covers (with a little slack, for an edge that bows between corners),
    and its heights over that box."""

    model: RpcModel
    box: tuple[float, float, float, float]
    heights: HeightService


#: Slack around the box, a ten-thousandth of a degree: about 10 m.
_SLACK: Final = 1e-4


@functools.lru_cache(maxsize=16)
def _drawn(image: Path, rpc: Path | None, dem: tuple[Path, ...], geoid: Path | None,
           stamp: tuple[int, ...]) -> _Drawn:  # fmt: skip
    """Read once per image, RPC and heights; ``stamp``, their mtimes, keys the cache."""
    del stamp
    with open_image(image) as src:
        size = (src.height, src.width)
        model = read_rpc(image, src) if rpc is None else read_rpc_file(rpc)
    heights = [model.height_off - model.height_scale, model.height_off,
               model.height_off + model.height_scale]  # fmt: skip
    lon, lat = corners_to_ground(model, size, heights, edges=True)
    box = (float(lon.min()) - _SLACK, float(lat.min()) - _SLACK,
           float(lon.max()) + _SLACK, float(lat.max()) + _SLACK)  # fmt: skip
    return _Drawn(model, box, HeightService.from_files(list(dem), geoid, box))


def drawn(image: Path, rpc: Path | None, dem: tuple[Path, ...], geoid: Path | None) -> _Drawn:
    """``image`` as its tiles draw it, through ``rpc`` (None: its own RPC)."""
    files = (image, rpc, *dem, geoid)
    stamp = tuple(f.stat().st_mtime_ns for f in files if f is not None)
    return _drawn(image, rpc, dem, geoid, stamp)


def image_tile(
    image: Path,
    z: int,
    x: int,
    y: int,
    *,
    rpc: Path | None,
    dem: list[Path],
    geoid: Path | None,
    whole: Path | None = None,
) -> bytes | None:
    """The tile of ``image`` orthorectified through ``rpc`` (a sidecar; None: the image's
    own RPC) over the DEM; None where the image is not. ``whole``: the image a clip was
    cut from, whose stretch it keeps so the two halves match."""
    d = drawn(image, rpc, tuple(dem), geoid)
    w, _, e, n = tile_bounds(z, x, y)
    # Only ground inside the image's box shows it: far from the image an RPC's
    # polynomials fold back into it. In Web Mercator the box is a rectangle of pixels.
    bw, bs, be, bn = rasterio.warp.transform_bounds("EPSG:4326", _MERCATOR, *d.box)
    px = (e - w) / TILE
    c0, c1 = max(0, int((bw - w) / px)), min(TILE, int(np.ceil((be - w) / px)))
    r0, r1 = max(0, int((n - bn) / px)), min(TILE, int(np.ceil((n - bs) / px)))
    if c0 >= c1 or r0 >= r1:
        return None
    grid = TargetGrid(_MERCATOR, from_origin(w, n, px, px), TILE, TILE)
    with open_image(image) as src:
        made = orthorectify(src, d.model, d.heights, grid)
    valid = np.zeros_like(made.valid)
    valid[r0:r1, c0:c1] = made.valid[r0:r1, c0:c1]
    if not valid.any():
        return None
    return _png(made.values[None], valid, levels(whole or image, (1,)))


def geo_tile(path: Path, z: int, x: int, y: int) -> bytes | None:
    """The tile of a georeferenced file (the orthophoto), in colour when it has three bands
    or more; None where it is not. ValueError when it has no CRS."""
    w, s, e, n = tile_bounds(z, x, y)
    with open_raster(path) as src:
        if src.crs is None:
            raise ValueError(f"{path.name} has no coordinate system")
        bands = (1, 2, 3) if src.count >= 3 else (1,)
        fw, fs, fe, fn = rasterio.warp.transform_bounds(src.crs, _MERCATOR, *src.bounds)
        if e < fw or w > fe or n < fs or s > fn:
            return None
        # The warped file is the tile itself: GDAL reads only the part it needs, from the
        # overview nearest the tile's pixel size.
        tile = from_origin(w, n, (e - w) / TILE, (n - s) / TILE)
        # An alpha band marks where the file is, also for a file with no nodata or mask:
        # its own, or one the warp adds.
        own = ColorInterp.alpha in src.colorinterp
        with WarpedVRT(src, crs=_MERCATOR, transform=tile, width=TILE, height=TILE,
                       resampling=RioResampling.bilinear, add_alpha=not own) as vrt:  # fmt: skip
            alpha = src.colorinterp.index(ColorInterp.alpha) + 1 if own else vrt.count
            data = vrt.read([*bands, alpha])
    valid = data[-1] > 0
    if not valid.any():
        return None
    return _png(data[:-1], valid, levels(path, bands))


def load_qa(path: Path) -> dict[str, Any]:
    """A run's QA JSON (``<image>_qa.json``). ValueError naming the file when it is not
    one."""
    if not path.name.endswith("_qa.json"):
        raise ValueError("a run's QA file is named <image>_qa.json")
    if path.stat().st_size > MAX_QA_BYTES:
        raise ValueError(f"{path.name} is too large")
    qa = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(qa, dict):
        raise ValueError(f"{path.name} is not a QA report")
    return qa


def review(
    output: Path, job_id: str, unit: str, store: Any, rpc: str | None = None
) -> dict[str, Any]:
    """What the review of ``unit`` (an image, or ``<image>@<area>``) of the job shows, from
    its QA JSON in ``output``: the image before (the supplier's RPC) and, when graded A to
    C, after (the corrected RPC), the orthophoto and the heights. ``store`` gives a path's
    stored form; ``rpc``, the supplier's RPC sidecar when the mission gave one (stored).
    ValueError when the image has no QA JSON yet."""
    qa_path = output / job_id / unit / f"{unit}_qa.json"
    if not qa_path.is_file():  # a joint mission's early result, until its final export
        qa_path = output / job_id / unit / PROVISIONAL / f"{unit}_qa.json"
    if not qa_path.is_file():
        raise ValueError(f"{unit} has no results yet")
    qa = load_qa(qa_path)
    job = qa.get("job") or {}
    out = qa.get("rpc_out") or {}
    after = None
    if out.get("rpb") and "path" in out["rpb"]:
        clip = (out.get("clip") or {}).get("path")
        after = {"image": clip or job.get("image"), "rpc": out["rpb"]["path"]}
    grade = qa.get("grade")
    return {
        "unit": unit,
        "qa": store(qa_path),
        "grade": grade.get("grade") if isinstance(grade, dict) else grade,
        "ce90_m": qa.get("ce90_m"),
        "provisional": qa.get("provisional") is True,  # replaced by the final export
        "before": {"image": job.get("image"), "rpc": rpc},
        "after": after,
        "ortho": job.get("ortho"),
        "dem": job.get("dem") or [],
        "geoid": job.get("geoid"),
        "area": job.get("area"),
    }
