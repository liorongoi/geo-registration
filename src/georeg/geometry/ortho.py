"""Orthorectification: resample a Level-1 image onto a map grid through its RPC.

For every target pixel the ground position comes from the grid's CRS, its height from
the :class:`~georeg.geometry.height.HeightService`, and its image position from the RPC.
The image is then resampled there. Only the image window that the target grid touches is
read, so a 70 000-line scene costs no more than the tile being made.

Map-to-geographic conversion goes through PROJ on a coarse lattice of nodes (every
``step`` pixels) and is interpolated in between: the map projection is smooth, so at
32-pixel steps the error is far below a millimetre. Heights and the RPC are evaluated at
every pixel, because terrain is not smooth.

The verifier must orthorectify with different code (plan, "RPC and orthorectification"),
so this module is tested against GDAL's warper, which the verifier uses.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import numba
import numpy as np
import rasterio
import rasterio.warp
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.io import DatasetReader
from rasterio.transform import Affine
from rasterio.windows import Window

from georeg.geometry._kernels import F64, JIT, JIT_INLINE
from georeg.geometry.height import HeightService
from georeg.geometry.rpc import RpcModel

F32 = NDArray[np.float32]
WGS84: CRS = CRS.from_epsg(4326)


class Resampling(StrEnum):
    BILINEAR = "bilinear"
    #: Keys cubic convolution (a = -0.5), as GDAL's "cubic".
    CUBIC = "cubic"


@dataclass(frozen=True, slots=True)
class TargetGrid:
    """The output pixels: usually the reference orthophoto's own grid."""

    crs: CRS
    transform: Affine
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError("target grid must have at least one pixel")


@dataclass(frozen=True, slots=True)
class OrthoResult:
    #: Resampled values; NaN where ``valid`` is False.
    values: F32
    #: True where the image covered the pixel and every input was finite.
    valid: NDArray[np.bool_]
    #: Image coordinates (RPC convention) of every target pixel centre.
    line: F64
    samp: F64


# ---------------------------------------------------------------- kernels


def _upsample_kernel(coarse: F64, step: int, out: F64) -> None:
    """Bilinear upsampling of node values every ``step`` pixels (last node at the edge)."""
    rows, cols = out.shape
    nr, nc = coarse.shape
    for r in numba.prange(rows):
        fr = min(r / step, nr - 1.0)
        r0 = min(int(fr), max(nr - 2, 0))
        r1 = min(r0 + 1, nr - 1)
        ty = fr - r0
        for c in range(cols):
            fc = min(c / step, nc - 1.0)
            c0 = min(int(fc), max(nc - 2, 0))
            c1 = min(c0 + 1, nc - 1)
            tx = fc - c0
            top = coarse[r0, c0] * (1.0 - tx) + coarse[r0, c1] * tx
            bottom = coarse[r1, c0] * (1.0 - tx) + coarse[r1, c1] * tx
            out[r, c] = top * (1.0 - ty) + bottom * ty


@JIT_INLINE
def _keys(t: float) -> float:
    """Keys cubic convolution weight, a = -0.5."""
    t = abs(t)
    if t < 1.0:
        return (1.5 * t - 2.5) * t * t + 1.0
    if t < 2.0:
        return ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0
    return 0.0


@JIT_INLINE
def _lerp(a: float, b: float, t: float) -> float:
    """``a + t (b - a)`` that ignores the end with zero weight, so a NaN there is not spread."""
    if t == 0.0:
        return a
    if t == 1.0:
        return b
    return a * (1.0 - t) + b * t


def _resample_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    img: F32, row0: int, col0: int, line: F64, samp: F64, cubic: bool, out: F32,
    valid: NDArray[np.bool_],
) -> None:  # fmt: skip
    rows, cols = img.shape
    h, w = line.shape
    for i in numba.prange(h):
        for j in range(w):
            y = line[i, j] - row0
            x = samp[i, j] - col0
            out[i, j] = math.nan
            valid[i, j] = False
            # Pixel centres sit at integer coordinates; outside the image is invalid.
            if not (0.0 <= y <= rows - 1.0 and 0.0 <= x <= cols - 1.0):
                continue
            r = min(int(y), max(rows - 2, 0))
            c = min(int(x), max(cols - 2, 0))
            ty = y - r
            tx = x - c
            if cubic:
                acc = 0.0
                wsum = 0.0
                for dr in range(-1, 3):
                    rr = min(max(r + dr, 0), rows - 1)  # replicate the edge
                    wy = _keys(ty - dr)
                    for dc in range(-1, 3):
                        cc = min(max(c + dc, 0), cols - 1)
                        wgt = wy * _keys(tx - dc)
                        if wgt == 0.0:  # 0 * NaN would void a defined value
                            continue
                        acc += wgt * img[rr, cc]
                        wsum += wgt
                v = acc / wsum
            else:
                r1 = min(r + 1, rows - 1)
                c1 = min(c + 1, cols - 1)
                top = _lerp(img[r, c], img[r, c1], tx)
                bottom = _lerp(img[r1, c], img[r1, c1], tx)
                v = _lerp(top, bottom, ty)
            if math.isfinite(v):
                out[i, j] = v
                valid[i, j] = True


_upsample = cast(Callable[..., None], JIT(_upsample_kernel))
_resample = cast(Callable[..., None], JIT(_resample_kernel))


# ---------------------------------------------------------------- steps


def ground_coordinates(grid: TargetGrid, step: int = 32) -> tuple[F64, F64]:
    """Longitude and latitude (degrees, WGS 84) of every target pixel centre."""
    if step < 1:
        raise ValueError("step must be at least 1")
    t = grid.transform
    if grid.crs == WGS84 or grid.crs.to_epsg() == 4326:
        cols = t.c + (np.arange(grid.width) + 0.5) * t.a
        rows = t.f + (np.arange(grid.height) + 0.5) * t.e
        if t.b == 0 and t.d == 0:
            lon, lat = np.meshgrid(cols, rows)
            return lon, lat
    # Coarse nodes every `step` pixels plus the last pixel, projected exactly.
    nr = np.unique(np.r_[np.arange(0, grid.height, step), grid.height - 1])
    nc = np.unique(np.r_[np.arange(0, grid.width, step), grid.width - 1])
    cc, rr = np.meshgrid(nc + 0.5, nr + 0.5)
    x = t.c + cc * t.a + rr * t.b
    y = t.f + cc * t.d + rr * t.e
    lon_n, lat_n = rasterio.warp.transform(grid.crs, WGS84, x.ravel(), y.ravel())
    lon_n = np.asarray(lon_n).reshape(cc.shape)
    # Make longitudes continuous across the antimeridian before interpolating them.
    ref = lon_n.flat[0]
    lon_n = ref + (lon_n - ref + 180.0) % 360.0 - 180.0
    shape = (grid.height, grid.width)
    lon = np.empty(shape)
    lat = np.empty(shape)
    _upsample(_stretch(lon_n, nr, nc, step), step, lon)
    _upsample(_stretch(np.asarray(lat_n).reshape(cc.shape), nr, nc, step), step, lat)
    if np.abs(lon_n).max() > 180.0:
        lon = (lon + 180.0) % 360.0 - 180.0
    return lon, lat


def _stretch(nodes: F64, nr: NDArray[np.int64], nc: NDArray[np.int64], step: int) -> F64:
    """Extrapolate the last, shorter cell so every cell is ``step`` pixels wide.

    The last node sits on the last pixel, which may be closer than ``step`` to the node
    before it; the upsampler assumes uniform spacing, so the last node is moved linearly
    to where a full step would put it.
    """
    out = nodes.copy()
    if len(nr) > 1 and (gap := nr[-1] - nr[-2]) != step:
        out[-1] = nodes[-2] + (nodes[-1] - nodes[-2]) * step / gap
    if len(nc) > 1 and (gap := nc[-1] - nc[-2]) != step:
        out[:, -1] = out[:, -2] + (out[:, -1] - out[:, -2]) * step / gap
    return out


def image_coordinates(
    model: RpcModel, heights: HeightService, lon: F64, lat: F64
) -> tuple[F64, F64]:
    """Image (line, sample) of ground points at the terrain height there."""
    return model.ground_to_image(lon, lat, heights.heights(lon, lat))


def resample(
    src: DatasetReader,
    line: F64,
    samp: F64,
    *,
    band: int = 1,
    method: Resampling = Resampling.BILINEAR,
) -> tuple[F32, NDArray[np.bool_]]:
    """Resample one band of ``src`` at image positions (line, samp).

    ``line`` and ``samp`` are image pixels in the RPC convention (pixel centres at integer
    coordinates) and have the same shape, which is also the shape of both outputs. Only
    the image window under the finite positions is read. Returns float32 values, NaN where
    invalid, and a mask that is True where the position lies inside the image and every
    input pixel with a non-zero weight is valid. ``method`` may also be given by name.
    """
    method = Resampling(method)
    cubic = method == Resampling.CUBIC
    out = np.full(line.shape, np.nan, dtype=np.float32)
    valid = np.zeros(line.shape, dtype=bool)
    finite = np.isfinite(line) & np.isfinite(samp)
    if not finite.any():
        return out, valid
    pad = 2 if cubic else 1
    r0 = max(math.floor(float(line[finite].min())) - pad, 0)
    c0 = max(math.floor(float(samp[finite].min())) - pad, 0)
    r1 = min(math.ceil(float(line[finite].max())) + pad + 1, src.height)
    c1 = min(math.ceil(float(samp[finite].max())) + pad + 1, src.width)
    if r1 <= r0 or c1 <= c0:
        return out, valid
    window = Window(c0, r0, c1 - c0, r1 - r0)
    img = src.read(band, window=window, out_dtype="float32", masked=True).filled(np.nan)
    with np.errstate(all="ignore"):
        _resample(img, r0, c0, line, samp, cubic, out, valid)
    return out, valid


def orthorectify(
    src: DatasetReader,
    model: RpcModel,
    heights: HeightService,
    grid: TargetGrid,
    *,
    band: int = 1,
    method: Resampling = Resampling.BILINEAR,
) -> OrthoResult:
    """Orthorectify one band of ``src`` onto ``grid``.

    Every output array has the grid's shape (height, width). ``values`` are float32, NaN
    where ``valid`` is False; ``line`` and ``samp`` are the image positions (RPC
    convention, pixel centres at integer coordinates) of the target pixel centres.
    """
    lon, lat = ground_coordinates(grid)
    line, samp = image_coordinates(model, heights, lon, lat)
    values, valid = resample(src, line, samp, band=band, method=method)
    return OrthoResult(values, valid, line, samp)
