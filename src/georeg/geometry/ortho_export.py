"""An orthorectified copy of a whole image: every band, through the (corrected) RPC and
the DEM, onto a north-up grid in the CRS the user chose (SRS FR-CRS-003), written as a
Cloud-Optimized GeoTIFF, or as a tiled or striped GeoTIFF when that layout is asked for.

The grid covers the image's footprint on the DEM. Its pixel is the image's own ground
sample distance at the scene centre unless the mission sets one, in metres on the ground;
it is converted to the CRS's units where the footprint lies (degrees for EPSG:4326, and
the map scale for Web Mercator), so the copy keeps the image's resolution in any CRS.

The work is done in blocks of the output: each block's ground positions, heights and image
positions are computed once and every band is resampled at them (Keys cubic, as GDAL's
"cubic"). Blocks the image does not reach are skipped. Pixels outside the image or over
its no-data are left out through the file's mask, so no valid pixel value is given up as a
no-data marker (Lior, 12 Dec: masked by default; a no-data value can be chosen per mission
or in the system's settings, :mod:`georeg.settings`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rasterio
import rasterio.shutil
import rasterio.warp
from rasterio.crs import CRS
from rasterio.errors import CRSError
from rasterio.io import DatasetReader, DatasetWriter
from rasterio.transform import Affine
from rasterio.windows import Window

from georeg.geometry.height import M_PER_DEG, HeightService
from georeg.geometry.ortho import WGS84, Resampling, TargetGrid, ground_coordinates, resample
from georeg.geometry.rpc import RpcModel, gsd_m
from georeg.parsers.rpc import open_image, quiet_georef

if TYPE_CHECKING:
    from georeg.settings import OrthoFormat

#: The COG tile, and the output block computed at once (a multiple of the tile), in pixels.
TILE = 512
BLOCK = 2 * TILE
#: Points per image edge used to trace the footprint.
_EDGE_POINTS = 33


@dataclass(frozen=True, slots=True)
class OrthoOutput:
    grid: TargetGrid
    #: The ground pixel size asked for (or the image's own), in metres.
    pixel_m: float
    #: Share of the grid's pixels the image covers.
    coverage: float


def target_crs(code: str) -> CRS:
    """``code`` (such as "EPSG:32636") as a CRS; ValueError if PROJ does not know it."""
    try:
        crs = CRS.from_user_input(code)
    except CRSError as exc:
        raise ValueError(f"unknown CRS {code!r}") from exc
    if not (crs.is_geographic or crs.is_projected):
        raise ValueError(f"{code} is not a map CRS")
    return crs


def _footprint(
    model: RpcModel, heights: HeightService, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of points along the image's edges, on the DEM."""
    h, w = size[0] - 1.0, size[1] - 1.0
    t = np.linspace(0.0, 1.0, _EDGE_POINTS)
    zero, top, right = np.zeros_like(t), np.full_like(t, h), np.full_like(t, w)
    line = np.concatenate([zero, t * h, top, (1 - t) * h])
    samp = np.concatenate([t * w, right, (1 - t) * w, zero])
    z = np.full(line.shape, model.height_off)
    for _ in range(4):  # the ray meets the terrain: a few passes settle the height
        g = model.image_to_ground(line, samp, z)
        dem = heights.heights(g.lon, g.lat)
        z = np.where(np.isfinite(dem), dem, z)  # over a DEM void: the last height stands
    ok = g.converged & np.isfinite(g.lon)
    if not ok.any():
        raise ValueError("the image edges do not project to the ground")
    lon, lat = g.lon[ok], g.lat[ok]
    # Continuous across the antimeridian (longitudes past 180 then), as the grid needs.
    return lon[0] + (lon - lon[0] + 180.0) % 360.0 - 180.0, lat


def _units_per_metre(crs: CRS, lon: float, lat: float) -> tuple[float, float]:
    """The CRS's units per ground metre east and north at (lon, lat)."""
    d = 1.0 / M_PER_DEG  # one metre north, in degrees
    e = d / math.cos(math.radians(lat))  # one metre east
    xs, ys = rasterio.warp.transform(WGS84, crs, [lon, lon + e, lon], [lat, lat, lat + d])
    return math.hypot(xs[1] - xs[0], ys[1] - ys[0]), math.hypot(xs[2] - xs[0], ys[2] - ys[0])


def ortho_grid(
    model: RpcModel,
    heights: HeightService,
    size: tuple[int, int],
    crs: CRS,
    pixel_m: float | None = None,
) -> tuple[TargetGrid, float]:
    """The north-up grid in ``crs`` that covers an image of ``size`` (rows, columns), with
    pixels of ``pixel_m`` metres on the ground (default: the image's own GSD); and that
    pixel size."""
    lon, lat = _footprint(model, heights, size)
    clon, clat = float(np.mean(lon)), float(np.mean(lat))
    if pixel_m is None:
        pixel_m = gsd_m(model, float(heights.heights([clon], [clat])[0]))
    if not (math.isfinite(pixel_m) and pixel_m > 0):
        raise ValueError(f"pixel size must be a positive number of metres, got {pixel_m}")
    sx, sy = _units_per_metre(crs, clon, clat)
    rx, ry = pixel_m * sx, pixel_m * sy
    x, y = rasterio.warp.transform(WGS84, crs, lon, lat)
    # Snap to whole pixels of the grid's own resolution, so tiles of one job line up.
    x0, x1 = math.floor(min(x) / rx) * rx, math.ceil(max(x) / rx) * rx
    y0, y1 = math.floor(min(y) / ry) * ry, math.ceil(max(y) / ry) * ry
    width, height = round((x1 - x0) / rx), round((y1 - y0) / ry)
    if width * height > 2**34:
        raise ValueError(f"an orthophoto of {width} x {height} pixels is too large")
    return TargetGrid(crs, Affine(rx, 0.0, x0, 0.0, -ry, y1), width, height), pixel_m


def _cast(values: np.ndarray, dtype: np.dtype, out: np.ndarray) -> None:
    """Resampled float ``values`` into ``out`` (of ``dtype``), rounded and kept in its range
    (cubic resampling overshoots at edges); NaN becomes 0, under the mask."""
    np.nan_to_num(values, copy=False, nan=0.0)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        np.clip(np.rint(values, out=values), info.min, info.max, out=values)
    out[...] = values


def _fits(value: float, dtype: np.dtype) -> bool:
    """Whether pixels of ``dtype`` can hold ``value`` exactly."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(value).is_integer() and info.min <= value <= info.max
    stored = dtype.type(value)
    return bool(np.isfinite(stored)) and float(stored) == value


# DEFLATE, which every GIS reads, at level 1: much faster to write than the default 6, for
# a file a little larger; compressed on every core.
_DEFLATE = {"COMPRESS": "DEFLATE", "BIGTIFF": "IF_SAFER", "NUM_THREADS": "ALL_CPUS"}
#: GDAL's creation options for each file layout (georeg.settings.OrthoFormat).
_LAYOUTS: dict[str, dict[str, str]] = {
    "COG": {"driver": "COG", **_DEFLATE, "LEVEL": "1", "PREDICTOR": "YES",
            "BLOCKSIZE": str(TILE), "RESAMPLING": "AVERAGE"},
    "GeoTIFF": {"driver": "GTiff", **_DEFLATE, "ZLEVEL": "1", "TILED": "YES",
                "BLOCKXSIZE": str(TILE), "BLOCKYSIZE": str(TILE)},
    # Strips as tall as the tiles written first: each tile is read once, each strip is one
    # large job for the compressor.
    "GeoTIFF-striped": {"driver": "GTiff", **_DEFLATE, "ZLEVEL": "1", "TILED": "NO",
                        "ROWSPERSTRIP": str(TILE)},
}  # fmt: skip


def _predictor(dtype: np.dtype) -> str:
    """The TIFF predictor for ``dtype`` pixels: floating point (3) for float32 and float64
    only, horizontal differencing (2) for integers, none (1) otherwise (GDAL refuses 3
    for float16)."""
    if dtype in (np.float32, np.float64):
        return "3"
    return "2" if dtype.kind in "iu" else "1"


def write_ortho(
    image: Path,
    model: RpcModel,
    heights: HeightService,
    out: Path,
    *,
    crs: str,
    pixel_m: float | None = None,
    work: Path,
    nodata: float | None = None,
    layout: OrthoFormat = "COG",
    progress: Callable[[float], None] | None = None,
    tags: Mapping[str, str] | None = None,
) -> OrthoOutput:
    """Orthorectify every band of ``image`` with ``model`` and ``heights`` into ``out``, in
    ``crs``: a COG, or a tiled or striped GeoTIFF with no overviews (``layout``); ``work``
    holds the intermediate tiled GeoTIFF. Pixels the image does not cover are masked, or
    given the value ``nodata`` if one is set. ``tags`` go in the file's metadata."""
    target = target_crs(crs)
    tmp = work / f"{out.stem}.ortho.tif"
    try:
        with open_image(image) as src:
            size = (src.height, src.width)
            grid, pixel_m = ortho_grid(model, heights, size, target, pixel_m)
            dtype = np.dtype(src.dtypes[0])
            if nodata is not None and not _fits(nodata, dtype):
                raise ValueError(f"no-data value {nodata:g} does not fit {dtype} pixels")
            options = _LAYOUTS[layout]
            if options["driver"] == "GTiff":  # the COG driver picks its predictor itself
                options = {**options, "PREDICTOR": _predictor(dtype)}
            profile = {"driver": "GTiff", "width": grid.width, "height": grid.height,
                       "count": src.count, "dtype": dtype, "crs": grid.crs,
                       "transform": grid.transform, "tiled": True, "blockxsize": TILE,
                       "blockysize": TILE, "compress": "ZSTD", "zstd_level": 1,
                       "bigtiff": "IF_SAFER", "num_threads": "ALL_CPUS",
                       "photometric": "MINISBLACK"}  # fmt: skip
            blocks = [Window(c, r, min(BLOCK, grid.width - c), min(BLOCK, grid.height - r))
                      for r in range(0, grid.height, BLOCK)
                      for c in range(0, grid.width, BLOCK)]  # fmt: skip
            if nodata is not None:
                profile["nodata"] = nodata
            covered = 0
            with (
                rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
                rasterio.open(tmp, "w", **profile) as dst,
            ):
                if tags:
                    dst.update_tags(**tags)
                for i, win in enumerate(blocks):
                    covered += _block(src, model, heights, grid.window(win), dst, win, nodata)
                    if progress is not None:
                        progress((i + 1) / len(blocks))
        with quiet_georef(), rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            rasterio.shutil.copy(tmp, out, **options)
    finally:
        tmp.unlink(missing_ok=True)  # the size of the orthophoto, or more
    return OrthoOutput(grid, pixel_m, covered / (grid.width * grid.height))


def _block(  # noqa: PLR0917 (a private step of write_ortho)
    src: DatasetReader,
    model: RpcModel,
    heights: HeightService,
    part: TargetGrid,
    dst: DatasetWriter,
    win: Window,
    nodata: float | None,
) -> int:
    """Write the block ``part`` (at ``win``) of the orthophoto; the number of its pixels
    the image covers, masked or set to ``nodata`` elsewhere. A block the image misses is
    not written: it reads as masked, or as the file's no-data value."""
    lon, lat = ground_coordinates(part)
    line, samp = model.ground_to_image(lon, lat, heights.heights(lon, lat))
    inside = (line > -1) & (line < src.height) & (samp > -1) & (samp < src.width)
    if not inside.any():
        return 0
    line[~inside] = np.nan  # outside: not read, not resampled
    dtype = np.dtype(src.dtypes[0])
    data = np.empty((src.count, *line.shape), dtype=dtype)
    mask = inside
    for b in range(src.count):
        values, valid = resample(src, line, samp, band=b + 1, method=Resampling.CUBIC)
        mask &= valid
        _cast(values, dtype, data[b])
    data[:, ~mask] = 0 if nodata is None else nodata
    dst.write(data, window=win)
    if nodata is None:
        dst.write_mask(mask.view(np.uint8) * np.uint8(255), window=win)
    return int(mask.sum())
