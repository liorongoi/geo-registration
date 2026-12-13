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
from rasterio.enums import Resampling as RioResampling
from rasterio.io import DatasetReader
from rasterio.transform import Affine
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from georeg.geometry._kernels import F32, F64, JIT, JIT_INLINE
from georeg.geometry.height import HeightService
from georeg.geometry.rpc import RpcModel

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

    def window(self, win: Window) -> TargetGrid:
        """The part of this grid in ``win`` (whole pixels), as a grid of its own."""
        return TargetGrid(self.crs, window_transform(win, self.transform), int(win.width),
                          int(win.height))  # fmt: skip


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
    """Bilinear upsampling of node values every ``step`` pixels (2+ nodes per axis)."""
    rows, cols = out.shape
    nr, nc = coarse.shape
    for r in numba.prange(rows):
        r0 = min(r // step, nr - 2)
        ty = r / step - r0
        for c in range(cols):
            c0 = min(c // step, nc - 2)
            tx = c / step - c0
            top = coarse[r0, c0] * (1.0 - tx) + coarse[r0, c0 + 1] * tx
            bottom = coarse[r0 + 1, c0] * (1.0 - tx) + coarse[r0 + 1, c0 + 1] * tx
            out[r, c] = top * (1.0 - ty) + bottom * ty


def _finite_bounds_kernel(line: F64, samp: F64, out: F64) -> None:
    """Per row of (line, samp): min line, max line, min samp, max samp of finite pairs."""
    h, w = line.shape
    for i in numba.prange(h):
        lo_l = lo_s = math.inf
        hi_l = hi_s = -math.inf
        for j in range(w):
            y = line[i, j]
            x = samp[i, j]
            if math.isfinite(y) and math.isfinite(x):
                lo_l = min(lo_l, y)
                hi_l = max(hi_l, y)
                lo_s = min(lo_s, x)
                hi_s = max(hi_s, x)
        out[i, 0] = lo_l
        out[i, 1] = hi_l
        out[i, 2] = lo_s
        out[i, 3] = hi_s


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
            v = math.nan
            # Pixel centres sit at integer coordinates; outside the image is invalid.
            if not (0.0 <= y <= rows - 1.0 and 0.0 <= x <= cols - 1.0):
                out[i, j] = v
                valid[i, j] = False
                continue
            r = min(int(y), max(rows - 2, 0))
            c = min(int(x), max(cols - 2, 0))
            ty = y - r
            tx = x - c
            if cubic:
                # Keys weights sum to 1, also with the edge replicated, so no normalising.
                wx = (_keys(tx + 1.0), _keys(tx), _keys(tx - 1.0), _keys(tx - 2.0))
                v = 0.0
                for dr in range(-1, 3):
                    wy = _keys(ty - dr)
                    if wy == 0.0:  # 0 * NaN would void a defined value
                        continue
                    rr = min(max(r + dr, 0), rows - 1)  # replicate the edge
                    for dc in range(-1, 3):
                        wgt = wy * wx[dc + 1]
                        if wgt != 0.0:
                            v += wgt * img[rr, min(max(c + dc, 0), cols - 1)]
            else:
                r1 = min(r + 1, rows - 1)
                c1 = min(c + 1, cols - 1)
                top = _lerp(img[r, c], img[r, c1], tx)
                bottom = _lerp(img[r1, c], img[r1, c1], tx)
                v = _lerp(top, bottom, ty)
            ok = math.isfinite(v)
            out[i, j] = v if ok else math.nan
            valid[i, j] = ok


_upsample = cast(Callable[..., None], JIT(_upsample_kernel))
_resample = cast(Callable[..., None], JIT(_resample_kernel))
_finite_bounds = cast(Callable[..., None], JIT(_finite_bounds_kernel))


# ---------------------------------------------------------------- steps


def ground_coordinates(grid: TargetGrid, step: int = 32) -> tuple[F64, F64]:
    """Longitude and latitude (degrees, WGS 84) of every target pixel centre."""
    if step < 1:
        raise ValueError("step must be at least 1")
    t = grid.transform
    # Nodes every `step` pixels, projected exactly. The last node may lie past the grid
    # edge (the projection is smooth there too), so every cell is `step` pixels wide.
    nr = step * np.arange(max(-(-(grid.height - 1) // step), 1) + 1)
    nc = step * np.arange(max(-(-(grid.width - 1) // step), 1) + 1)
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
    _upsample(lon_n, step, lon)
    _upsample(np.asarray(lat_n).reshape(cc.shape), step, lat)
    if np.abs(lon_n).max() > 180.0:
        lon = (lon + 180.0) % 360.0 - 180.0
    return lon, lat


#: An image band to read: a 1-based index, or (red, green, blue) indices of a colour
#: (pan-sharpened) image, read as one pan-like luminance band.
Band = int | tuple[int, int, int]


def read_band(
    src: DatasetReader,
    band: Band,
    window: Window,
    *,
    nodata: float | None = None,
    out_shape: tuple[int, int] | None = None,
) -> F32:
    """One band of ``src`` over ``window`` as float32, NaN where masked or equal to ``nodata``.

    NaN at the read, before any resampling, so every interpolation that touches a no-data
    pixel is invalid too. ``nodata`` is for products whose files do not declare theirs.
    With a smaller ``out_shape`` the window is read reduced by averaging, from the file's
    overviews when it has them. An (r, g, b) ``band`` is read as the luminance of the
    three, as an RGB orthophoto is (:func:`read_reference`), NaN where any is invalid.
    """
    avg = RioResampling.average  # used only when out_shape reduces the window
    data = src.read(band, window=window, out_dtype="float32", masked=True, out_shape=out_shape,
                    resampling=avg)  # fmt: skip
    img: F32 = data.filled(np.nan)
    if nodata is not None:
        img[img == np.float32(nodata)] = np.nan
    return _luminance(img) if img.ndim == 3 else img


def _luminance(rgb: F32) -> F32:
    """The pan-like luminance of (3, rows, cols) RGB, NaN where any band is NaN (the
    kernel is a weighted sum, so NaN carries through). One rule for image and reference."""
    from georeg.preprocess.radiometry import luminance  # noqa: PLC0415 (layering)

    return luminance(rgb)


def reference_window(ref: DatasetReader, grid: TargetGrid) -> Window:
    """The window of ``ref`` covering ``grid``, which must lie on ``ref``'s pixel grid."""
    t, g = ref.transform, grid.transform
    col, row = ~t @ (g.c, g.f)
    c, r = round(col), round(row)
    same = ref.crs == grid.crs and (g.a, g.b, g.d, g.e) == (t.a, t.b, t.d, t.e)
    if not same or abs(col - c) > 1e-6 or abs(row - r) > 1e-6:
        raise ValueError("the grid must lie on the orthophoto's pixel grid")
    return Window(c, r, grid.width, grid.height)


def read_reference(ref: DatasetReader, grid: TargetGrid) -> F32:
    """The orthophoto over ``grid`` as one float32 band, NaN outside or where masked.

    An RGB orthophoto is read as its pan-like luminance, so it compares with a pan image.
    """
    win = reference_window(ref, grid)
    # Boundless reads go through a VRT and are slower: only for windows past the edge.
    edge = (win.col_off < 0 or win.row_off < 0 or win.col_off + win.width > ref.width
            or win.row_off + win.height > ref.height)  # fmt: skip
    if ref.count >= 3:
        rgb = ref.read((1, 2, 3), window=win, out_dtype="float32", masked=True, boundless=edge)
        return _luminance(rgb.filled(np.nan))
    band: F32 = ref.read(1, window=win, out_dtype="float32", masked=True, boundless=edge)
    return np.ma.filled(band, np.nan)


def resample(
    src: DatasetReader,
    line: F64,
    samp: F64,
    *,
    band: Band = 1,
    method: Resampling | str = Resampling.BILINEAR,
    nodata: float | None = None,
) -> tuple[F32, NDArray[np.bool_]]:
    """Resample one band of ``src`` at image positions (line, samp).

    ``line`` and ``samp`` are image pixels in the RPC convention (pixel centres at integer
    coordinates) and have the same shape, which is also the shape of both outputs. Only
    the image window under the finite positions is read. Returns float32 values, NaN where
    invalid, and a mask that is True where the position lies inside the image and every
    input pixel with a non-zero weight is valid (not masked and not ``nodata``).
    ``method`` may also be given by name.
    """
    cubic = Resampling(method) == Resampling.CUBIC
    if line.ndim != 2 or line.shape != samp.shape:
        raise ValueError("line and samp must be 2-D arrays of the same shape")
    rows = np.empty((line.shape[0], 4))
    _finite_bounds(line, samp, rows)
    lo_l, lo_s = rows[:, 0].min(), rows[:, 2].min()
    hi_l, hi_s = rows[:, 1].max(), rows[:, 3].max()
    if not (math.isfinite(lo_l) and math.isfinite(lo_s)):
        return _nothing(line.shape)
    # A no-data value the file does not declare is also missing from its overviews,
    # which average it into its neighbours: such images are read at full resolution.
    k = decimation(line, samp) if nodata is None else 1
    pad = 2 if cubic else 1
    r0 = max(math.floor(lo_l) - pad, 0)
    c0 = max(math.floor(lo_s) - pad, 0)
    r1 = min(math.ceil(hi_l) + pad + 1, src.height)
    c1 = min(math.ceil(hi_s) + pad + 1, src.width)
    if r1 <= r0 or c1 <= c0:
        return _nothing(line.shape)
    out = np.empty(line.shape, dtype=np.float32)
    valid = np.empty(line.shape, dtype=bool)
    if k == 1:
        img = read_band(src, band, Window(c0, r0, c1 - c0, r1 - r0), nodata=nodata)
        with np.errstate(all="ignore"):
            _resample(img, r0, c0, line, samp, cubic, out, valid)
        return out, valid
    reduced = _reduced(src, band, k, (r0, c0, r1, c1), line, samp, pad)
    if reduced is None:
        return _nothing(line.shape)
    img, (lr, ls) = reduced
    with np.errstate(all="ignore"):
        _resample(img, 0, 0, lr, ls, cubic, out, valid)
    return out, valid


#: Whether a file's overviews match its pixels, by (file name, band, size): checked once
#: each. The size is in the key so a reused path (a /vsimem benchmark file rewritten at
#: another size) is checked again.
_OVERVIEWS_AGREE: dict[tuple[str, Band, int, int], bool] = {}

#: Where windows are tried, as fractions of the image (row, column): the centre first.
_PROBES = ((0.5, 0.5), (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75))


def overviews_agree(src: DatasetReader, band: Band = 1) -> bool:
    """Whether the overviews GDAL would read for ``src`` match its full-resolution pixels.

    Some products ship overviews that do not (Cartosat-3 sample: external Erdas
    ``.rrd`` overviews that read as all zeros, so every reduced tile came back empty).
    A window of up to 512 px, at the image centre or, if that has no data, at the first
    of four other places that has, is read at full resolution and averaged by each
    overview's factor, and read again reduced (from that overview). They disagree when an
    overview has data in fewer than half the places the image has, or is flat where the
    image is not; nothing finer is judged, since overviews made by nearest-neighbour
    sampling differ from block means by design. Files without overviews agree (GDAL then
    averages the pixels itself). Checked once per file and band. :func:`resample` reduces
    the pixels of a file whose overviews disagree itself.
    """
    key = (src.name, band, src.width, src.height)
    if key not in _OVERVIEWS_AGREE:
        factors = tuple(src.overviews(band[0] if isinstance(band, tuple) else band))
        _OVERVIEWS_AGREE[key] = _check_overviews(src, band, factors)
    return _OVERVIEWS_AGREE[key]


def _check_overviews(src: DatasetReader, band: Band, factors: tuple[int, ...]) -> bool:
    n = min(512, src.height, src.width)
    usable = [f for f in factors if n // f >= 2]
    if not usable:
        return True  # too small to tell; such images are read at full resolution anyway
    for fr, fc in _PROBES:
        r = min(max(int(fr * src.height) - n // 2, 0), src.height - n)
        c = min(max(int(fc * src.width) - n // 2, 0), src.width - n)
        full = read_band(src, band, Window(c, r, n, n))
        if np.isfinite(full).any():
            return all(_overview_agrees(src, band, (r, c), full, f) for f in usable)
    return True  # no data in any window to compare


def _overview_agrees(
    src: DatasetReader, band: Band, corner: tuple[int, int], full: F32, f: int
) -> bool:
    """Whether the ``f`` overview matches ``full`` (read at ``corner``) averaged by ``f``."""
    m = full.shape[0] // f * f
    mean = _block_mean(full[:m, :m], f)
    small = read_band(src, band, Window(corner[1], corner[0], m, m), out_shape=(m // f, m // f))
    have = np.isfinite(mean)
    if not have.any():
        return True  # no data in the part this factor compares
    both = have & np.isfinite(small)
    if both.sum() < 0.5 * have.sum():
        return False  # the overview has no data where the image has
    return bool(np.ptp(small[both]) > 0 or np.ptp(mean[have]) == 0)  # flat only if the image is


def _block_mean(img: F32, k: int) -> F32:
    """Means of the ``k`` x ``k`` blocks of ``img`` over their valid pixels (NaN where none),
    as GDAL's average reduction does. The shape must be a multiple of ``k``."""
    rows, cols = img.shape[0] // k, img.shape[1] // k
    blocks = img.reshape(rows, k, cols, k)
    nan = np.isnan(blocks)
    n = k * k - nan.sum(axis=(1, 3))
    # errstate, not catch_warnings: that one changes the filters of every thread.
    with np.errstate(invalid="ignore", divide="ignore"):  # all-NaN blocks
        mean: F32 = (np.where(nan, 0.0, blocks).sum(axis=(1, 3)) / n).astype(np.float32)
    return mean


def _reduced(  # noqa: PLR0917 (private helper of resample)
    src: DatasetReader,
    band: Band,
    k: int,
    span: tuple[int, int, int, int],
    line: F64,
    samp: F64,
    pad: int,
) -> tuple[F32, tuple[F64, F64]] | None:
    """The image under ``span`` reduced by ``k``, and (line, samp) in its pixels.

    The window is aligned to multiples of ``k``, so each reduced pixel is one overview
    pixel when the file has a ``k`` overview (otherwise GDAL averages ``k`` x ``k``
    blocks). A reduced pixel that is partly masked averages only its valid part; any
    pixel next to an invalid one is set invalid too, so a partly covered edge pixel does
    not pass as data. Positions inside the read area but beyond its outer reduced centres
    are clamped to them, so the image keeps (nearly) its full valid extent.
    """
    r0, c0, r1, c1 = span
    r0, c0 = max((r0 // k - pad) * k, 0), max((c0 // k - pad) * k, 0)
    # Whole reduced pixels only: at the image's last rows or columns a strip narrower
    # than k is left out (and positions there are invalid), so the reduction is exact.
    shape = (
        (min(-(-r1 // k) * k + pad * k, src.height) - r0) // k,
        (min(-(-c1 // k) * k + pad * k, src.width) - c0) // k,
    )
    if min(shape) < 2:
        return None
    r1, c1 = r0 + shape[0] * k, c0 + shape[1] * k
    win = Window(c0, r0, c1 - c0, r1 - r0)
    if overviews_agree(src, band):
        img = read_band(src, band, win, out_shape=shape)
    else:  # average the pixels here, in strips, so memory stays near the reduced tile's
        img = np.empty(shape, np.float32)
        step = max(1, (1 << 22) // (k * k * shape[1]))  # reduced rows per ~16 MB strip
        for i in range(0, shape[0], step):
            rows = min(step, shape[0] - i)
            strip = Window(c0, r0 + i * k, c1 - c0, rows * k)
            img[i : i + rows] = _block_mean(read_band(src, band, strip), k)
    bad = ~np.isfinite(img)
    if bad.any():
        from georeg.preprocess.masks import dilate  # noqa: PLC0415 (layering)

        img[dilate(bad, 1)] = np.nan
    with np.errstate(invalid="ignore"):
        lr = (line - r0 + 0.5) / k - 0.5
        ls = (samp - c0 + 0.5) / k - 0.5
        inside = (line >= r0) & (line <= r1 - 1) & (samp >= c0) & (samp <= c1 - 1)
    lr = np.where(inside, np.clip(lr, 0.0, shape[0] - 1.0), lr)
    ls = np.where(inside, np.clip(ls, 0.0, shape[1] - 1.0), ls)
    return img, (lr, ls)


#: Rows sampled to estimate how many image pixels one output pixel spans.
_STEP_ROWS = 16


def decimation(line: F64, samp: F64) -> int:
    """Power-of-two reduction to read the image at, for output positions (line, samp).

    When one output pixel spans ``s`` image pixels (``s`` >= 2), reading the image at
    full resolution wastes ``s``^2 of the I/O and memory and aliases. The image is read
    reduced by the largest power of two not above ``s`` (from overviews when the file has
    them), so the bilinear or cubic kernel still sees at least one sample per output pixel.
    """
    if line.shape[0] < 2 or line.shape[1] < 2:
        return 1
    step = max(line.shape[0] // _STEP_ROWS, 1)
    ln, sm = line[::step], samp[::step]
    with np.errstate(invalid="ignore"):
        along = np.hypot(np.diff(ln, axis=1), np.diff(sm, axis=1))
        across = np.hypot(np.diff(ln, axis=0), np.diff(sm, axis=0)) / step
    finite = [a[np.isfinite(a)] for a in (along, across)]
    if not all(f.size for f in finite):
        return 1
    s = min(float(np.median(f)) for f in finite)
    return 1 << int(math.log2(s)) if s >= 2.0 else 1


def _nothing(shape: tuple[int, ...]) -> tuple[F32, NDArray[np.bool_]]:
    return np.full(shape, np.nan, dtype=np.float32), np.zeros(shape, dtype=bool)


def orthorectify(
    src: DatasetReader,
    model: RpcModel,
    heights: HeightService,
    grid: TargetGrid,
    *,
    band: Band = 1,
    method: Resampling | str = Resampling.BILINEAR,
    nodata: float | None = None,
) -> OrthoResult:
    """Orthorectify one band of ``src`` onto ``grid``.

    Every output array has the grid's shape (height, width). ``values`` are float32, NaN
    where ``valid`` is False; ``line`` and ``samp`` are the image positions (RPC
    convention, pixel centres at integer coordinates) of the target pixel centres.
    """
    lon, lat = ground_coordinates(grid)
    line, samp = model.ground_to_image(lon, lat, heights.heights(lon, lat))
    values, valid = resample(src, line, samp, band=band, method=method, nodata=nodata)
    return OrthoResult(values, valid, line, samp)
