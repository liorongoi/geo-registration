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
from pathlib import Path
from typing import Any, Final

import numpy as np
import rasterio
import rasterio.warp
from PIL import Image
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.enums import Resampling as RioResampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

from georeg.geometry.height import HeightService
from georeg.geometry.ortho import TargetGrid, ground_coordinates, orthorectify
from georeg.geometry.rpc import corners_to_ground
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


def tile_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """The tile's west, south, east, north in Web Mercator metres. ValueError if it does
    not exist."""
    n = 1 << z
    if not (0 <= z <= MAX_ZOOM and 0 <= x < n and 0 <= y < n):
        raise ValueError(f"no tile {z}/{x}/{y}")
    size = 2 * _HALF / n
    west, north = -_HALF + x * size, _HALF - y * size
    return west, north - size, west + size, north


def _lon_lat_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    w, s, e, n = tile_bounds(z, x, y)
    lw, ls, le, ln = rasterio.warp.transform_bounds(_MERCATOR, "EPSG:4326", w, s, e, n)
    return float(lw), float(ls), float(le), float(ln)


@functools.lru_cache(maxsize=64)
def _levels(path: Path, mtime_ns: int, bands: tuple[int, ...]) -> np.ndarray:
    """Each band's 2nd and 98th percentiles over the file, (k, 2); ``mtime_ns`` keys the
    cache, so a file written again is read again."""
    del mtime_ns
    with open_image(path) as src:
        scale = max(src.width, src.height) / _SAMPLE
        shape = (len(bands), max(1, round(src.height / max(scale, 1))),
                 max(1, round(src.width / max(scale, 1))))  # fmt: skip
        data = src.read(list(bands), out_shape=shape, resampling=RioResampling.average)
        valid = src.read_masks(bands[0], out_shape=shape[1:]) > 0
    out = np.zeros((len(bands), 2))
    for k, band in enumerate(data):
        good = band[valid & np.isfinite(band)]
        if good.size:
            out[k] = np.percentile(good, (2, 98))
    return out


def levels(path: Path, bands: tuple[int, ...]) -> np.ndarray:
    return _levels(path, path.stat().st_mtime_ns, bands)


def _png(values: np.ndarray, valid: np.ndarray, lv: np.ndarray) -> bytes:
    """``values`` (k, h, w) stretched by ``lv`` (k, 2), transparent where not ``valid``."""
    lo, hi = lv[:, 0, None, None], lv[:, 1, None, None]
    span = np.where(hi > lo, hi - lo, 1.0)
    with np.errstate(invalid="ignore"):
        rgb = np.clip((values - lo) * (255 / span), 0, 255)
    rgb = np.nan_to_num(rgb).astype(np.uint8)
    if len(rgb) == 1:
        rgb = np.repeat(rgb, 3, axis=0)
    rgba = np.concatenate([rgb, (valid * 255).astype(np.uint8)[None]])
    buf = io.BytesIO()
    Image.fromarray(np.moveaxis(rgba, 0, -1), "RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


@functools.lru_cache(maxsize=64)
def _outline(
    path: Path, mtime_ns: int, rpc: Path | None, rpc_mtime_ns: int
) -> tuple[float, float, float, float]:
    """The image's ground box (W, S, E, N degrees) through ``rpc`` (None: its own RPC) over
    the whole height range the RPC models, so terrain anywhere in it stays inside; the
    mtimes key the cache."""
    del mtime_ns, rpc_mtime_ns
    with open_image(path) as src:
        size = (src.height, src.width)
        model = read_rpc(path, src) if rpc is None else read_rpc_file(rpc)
    heights = [model.height_off - model.height_scale, model.height_off,
               model.height_off + model.height_scale]  # fmt: skip
    lon, lat = corners_to_ground(model, size, heights, edges=True)
    return float(np.min(lon)), float(np.min(lat)), float(np.max(lon)), float(np.max(lat))


#: Slack around that box, for an image edge that bows between its corners: a ten-thousandth
#: of a degree, about 10 m.
_MARGIN: Final = 1e-4


def _near(path: Path, rpc: Path | None) -> tuple[float, float, float, float]:
    """The image's ground box through ``rpc`` with the margin: where a tile may show it."""
    rpc_mtime = rpc.stat().st_mtime_ns if rpc is not None else 0
    w, s, e, n = _outline(path, path.stat().st_mtime_ns, rpc, rpc_mtime)
    return w - _MARGIN, s - _MARGIN, e + _MARGIN, n + _MARGIN


def _misses(path: Path, rpc: Path | None, box: tuple[float, float, float, float]) -> bool:
    w, s, e, n = _near(path, rpc)
    return box[2] < w or box[0] > e or box[3] < s or box[1] > n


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
    cut from, whose stretch it keeps so the two halves match (the clip's outline is its own,
    through ``rpc``, so ``whole`` needs no RPC of its own here)."""
    box = _lon_lat_bounds(z, x, y)
    if _misses(image, rpc, box):
        return None
    w, s, e, n = tile_bounds(z, x, y)
    grid = TargetGrid(_MERCATOR, from_origin(w, n, (e - w) / TILE, (n - s) / TILE), TILE, TILE)
    margin = (box[2] - box[0]) / 8
    bounds = (box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin)
    heights = HeightService.from_files(dem, geoid, bounds)
    with open_image(image) as src:
        model = read_rpc(image, src) if rpc is None else read_rpc_file(rpc)
        made = orthorectify(src, model, heights, grid)
    # Far from the image an RPC's polynomials fold back into it: only ground inside the
    # image's outline over its RPC's height range shows it.
    lon, lat = ground_coordinates(grid)
    w, s, e, n = _near(image, rpc)
    valid = made.valid & (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
    if not valid.any():
        return None
    return _png(made.values[None], valid, levels(whole or image, (1,)))


def geo_tile(path: Path, z: int, x: int, y: int) -> bytes | None:
    """The tile of a georeferenced file (the orthophoto), in colour when it has three bands
    or more; None where it is not. ValueError when it has no CRS."""
    w, s, e, n = tile_bounds(z, x, y)
    with rasterio.open(path) as src:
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
    return _png(data[:-1].astype(np.float64), valid, levels(path, bands))


def review(
    output: Path, job_id: str, unit: str, store: Any, rpc: str | None = None
) -> dict[str, Any]:
    """What the review of ``unit`` (an image, or ``<image>@<area>``) of the job shows, from
    its QA JSON in ``output``: the image before (the supplier's RPC) and, when graded A to
    C, after (the corrected RPC), the orthophoto and the heights. ``store`` gives a path's
    stored form; ``rpc``, the supplier's RPC sidecar when the mission gave one (stored).
    ValueError when the image has no QA JSON yet."""
    qa_path = output / job_id / unit / f"{unit}_qa.json"
    if not qa_path.is_file():
        raise ValueError(f"{unit} has no results yet")
    if qa_path.stat().st_size > MAX_QA_BYTES:
        raise ValueError(f"{qa_path.name} is too large")
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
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
        "before": {"image": job.get("image"), "rpc": rpc},
        "after": after,
        "ortho": job.get("ortho"),
        "dem": job.get("dem") or [],
        "geoid": job.get("geoid"),
        "area": job.get("area"),
    }
