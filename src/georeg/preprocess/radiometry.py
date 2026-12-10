"""Radiometric harmonisation of an EO tile and its orthophoto tile (SRS FR-ENG-004).

The orthophoto is usually an 8-bit, colour-balanced RGB mosaic; the EO image is 11 or
12-bit panchromatic. Before matching, both become one comparable band (architecture,
"Radiometric harmonization"):

1. :func:`luminance`: the orthophoto's RGB as one band weighted toward the pan response.
2. :func:`percentile_stretch`: each tile stretched to its 2 to 98 percentiles, computed
   only where the validity raster is high, so cloud, water and shadow don't skew it.
3. :func:`match_histogram`: the EO tile's histogram matched to the orthophoto tile's.
4. :func:`clahe`: contrast-limited adaptive histogram equalisation on both.

:func:`harmonise` runs the four steps. It is per tile, not per scene, because the mosaic's
contrast changes across its seams. All outputs are float32 in [0, 1] with NaN where the
input was NaN. Parameter defaults are provisional (see ``RadiometryParams``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numba
import numpy as np
from numpy.typing import NDArray

from georeg.geometry._kernels import F32, F64, JIT

I64 = NDArray[np.int64]

#: Subsample size for percentiles and quantiles: ample for a 1-in-1000 tail.
_SAMPLE = 65_536


@dataclass(frozen=True, slots=True)
class RadiometryParams:
    """Harmonisation settings. Defaults are provisional, to be tuned on the benchmark."""

    #: Orthophoto R, G, B weights for the pan-like luminance band. Pan bands span about
    #: 450 to 900 nm, so red and green weigh more than blue (provisional).
    rgb_weights: tuple[float, float, float] = (0.4, 0.4, 0.2)
    #: Percentile stretch limits, from the architecture.
    low_pct: float = 2.0
    high_pct: float = 98.0
    #: Pixels whose validity weight is at least this count for percentiles and histograms.
    min_weight: float = 0.5
    #: CLAHE grid (tiles per axis) and clip limit, relative to a flat histogram; OpenCV's
    #: defaults are 8 x 8 and 40, 2 to 4 is common for matching.
    clahe_tiles: int = 8
    clahe_clip: float = 2.0
    #: Histogram bins for CLAHE.
    bins: int = 256

    def __post_init__(self) -> None:
        w = self.rgb_weights
        if min(w) < 0 or not sum(w) > 0:
            raise ValueError("rgb_weights must be non-negative with a positive sum")
        if not 0.0 <= self.low_pct < self.high_pct <= 100.0:
            raise ValueError("0 <= low_pct < high_pct <= 100 is required")
        if self.clahe_tiles < 1 or self.bins < 2 or self.clahe_clip <= 0:
            raise ValueError("clahe_tiles >= 1, bins >= 2 and clahe_clip > 0 are required")


# ---------------------------------------------------------------- helpers


def _valid_sample(img: F32, weight: F32 | None, min_weight: float) -> F32:
    """Finite pixels with ``weight >= min_weight``, from a regular subsample of the tile.

    A small or thin valid area can fall between the subsample's rows and columns; when
    the subsample finds too few valid pixels, every pixel is read instead.
    """

    def take(k: int) -> F32:
        x = img[::k, ::k]
        ok = np.isfinite(x)
        if weight is not None:
            ok &= weight[::k, ::k] >= min_weight
        return np.asarray(x[ok], dtype=np.float32)

    k = max(1, math.isqrt(img.size // _SAMPLE))
    sample = take(k)
    return take(1) if k > 1 and sample.size < _SAMPLE // 16 else sample


def _check_weight(img: F32, weight: F32 | None) -> None:
    if weight is not None and np.shape(weight) != img.shape:
        raise ValueError("image and weight must have the same shape")


# ---------------------------------------------------------------- steps


def luminance(rgb: NDArray[np.generic], params: RadiometryParams = RadiometryParams()) -> F32:
    """One band from an orthophoto's (3, rows, cols) RGB, weighted toward the pan response."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError("rgb must have shape (3, rows, cols)")
    w = np.asarray(params.rgb_weights, dtype=np.float64)
    out = np.empty(rgb.shape[1:], dtype=np.float32)
    _luminance(np.ascontiguousarray(rgb), w / w.sum(), out)
    return out


def percentile_stretch(
    img: F32, weight: F32 | None = None, params: RadiometryParams = RadiometryParams()
) -> F32:
    """Stretch ``img`` linearly so its valid ``low_pct`` and ``high_pct`` map to 0 and 1.

    Percentiles come from pixels whose ``weight`` (the validity raster) is at least
    ``min_weight``. Values outside are clipped to [0, 1]; NaN stays NaN. A tile with no
    valid pixels, or a flat one, comes back as all 0 (NaN where NaN).
    """
    _check_weight(img, weight)
    img = np.ascontiguousarray(img, dtype=np.float32)
    sample = _valid_sample(img, weight, params.min_weight)
    lo, hi = np.percentile(sample, [params.low_pct, params.high_pct]) if sample.size else (0, 0)
    if not hi > lo:
        return np.where(np.isnan(img), np.float32(np.nan), np.float32(0.0))
    out = np.empty_like(img)
    _stretch(img, float(lo), 1.0 / float(hi - lo), out)
    return out


def match_histogram(
    src: F32,
    ref: F32,
    src_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    params: RadiometryParams = RadiometryParams(),
) -> F32:
    """Map ``src`` values so their distribution over valid pixels matches ``ref``'s.

    Quantile mapping at 1024 levels, linear between them; values outside
    the source's range map to the reference's extremes. A run of equal source levels (a
    flat area) maps to the mean of the reference levels it spans. NaN stays NaN; other
    non-finite values become NaN.
    """
    _check_weight(src, src_weight)
    _check_weight(ref, ref_weight)
    s = _valid_sample(np.asarray(src, np.float32), src_weight, params.min_weight)
    r = _valid_sample(np.asarray(ref, np.float32), ref_weight, params.min_weight)
    if not (s.size and r.size):
        return np.array(src, dtype=np.float32)
    sq = _quantiles(s, 1024)
    rq = _quantiles(r, 1024)
    # Interpolation needs increasing x: a flat run in the source becomes one level, mapped
    # to the mean of the reference levels it spans (not its first, which biases it low).
    sq, first, counts = np.unique(sq, return_index=True, return_counts=True)
    rq_run: F64 = np.add.reduceat(rq, first) / counts
    src = np.ascontiguousarray(src, dtype=np.float32)
    out = np.empty_like(src)
    if sq.size == 1:
        out[:] = rq_run[0]
        out[~np.isfinite(src)] = np.nan
        return out
    # A dense table (65 536 steps) gives each pixel the quantile interval to start from,
    # so the lookup is O(1) however unevenly the levels are spaced (a heavy tail packs
    # most of them into a few table steps); the result is exact piecewise-linear.
    cells = 65_536
    step = (sq[-1] - sq[0]) / (cells - 1)
    cell = np.minimum(((sq - sq[0]) / step).astype(np.int64), cells - 1)
    start = np.cumsum(np.bincount(cell, minlength=cells)) - 1
    np.clip(start, 0, sq.size - 2, out=start)
    slope = np.diff(rq_run) / np.diff(sq)
    _quantile_map(src, float(step), start, sq, rq_run, slope, out)
    return out


def _quantiles(x: F32, n: int) -> F64:
    """``n`` evenly spaced quantiles of ``x`` (NumPy's default linear method), one sort."""
    xs = np.sort(x).astype(np.float64)
    pos = np.linspace(0.0, xs.size - 1.0, n)
    lo = pos.astype(np.int64)
    hi = np.minimum(lo + 1, xs.size - 1)
    out: F64 = xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
    return out


def _quantile_map_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    x: F32, step: float, start: I64, sq: F64, rq: F64, slope: F64, out: F32
) -> None:
    """Piecewise-linear map from levels ``sq`` to ``rq``, clamped at both ends.

    ``start[c]`` is about the interval holding ``sq[0] + c * step``; each pixel starts there
    and walks to its own interval. ``slope`` is each interval's gradient.
    """
    h, w = x.shape
    last = start.size - 1
    top = sq.size - 2
    lo = sq[0]
    hi = sq[top + 1]
    for i in numba.prange(h):
        for j in range(w):
            v = x[i, j]
            if not math.isfinite(v):
                out[i, j] = math.nan
                continue
            u = min(max(float(v), lo), hi)
            k = start[min(int((u - lo) / step), last)]
            while k < top and sq[k + 1] <= u:
                k += 1
            while k > 0 and sq[k] > u:
                k -= 1
            out[i, j] = rq[k] + (u - sq[k]) * slope[k]


_quantile_map = cast(Callable[..., None], JIT(_quantile_map_kernel))


def _clahe_hist_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    img: F32, ty: int, tx: int, bins: int, clip: float, luts: F32
) -> None:
    """Clipped, redistributed cumulative histogram of each tile, as a [0, 1] LUT."""
    h, w = img.shape
    th = -(-h // ty)
    tw = -(-w // tx)
    for t in numba.prange(ty * tx):
        a = t // tx
        b = t - a * tx
        hist = np.zeros(bins)
        n = 0
        for i in range(a * th, min((a + 1) * th, h)):
            for j in range(b * tw, min((b + 1) * tw, w)):
                v = img[i, j]
                if math.isfinite(v):
                    hist[min(max(int(v * bins), 0), bins - 1)] += 1.0
                    n += 1
        if n == 0:
            for k in range(bins):
                luts[a, b, k] = (k + 0.5) / bins  # identity
            continue
        limit = max(clip * n / bins, 1.0)
        excess = 0.0
        for k in range(bins):
            if hist[k] > limit:
                excess += hist[k] - limit
                hist[k] = limit
        add = excess / bins
        acc = 0.0
        for k in range(bins):
            acc += hist[k] + add
            luts[a, b, k] = acc / n


def _clahe_apply_kernel(img: F32, luts: F32, out: F32) -> None:
    """Bilinear blend of the four nearest tiles' LUTs at each pixel."""
    h, w = img.shape
    ty, tx, bins = luts.shape
    th = -(-h // ty)
    tw = -(-w // tx)
    # Column blend positions are the same on every row: work them out once.
    b0s = np.empty(w, np.int64)
    wxs = np.empty(w)
    for j in range(w):
        fx = min(max((j + 0.5) / tw - 0.5, 0.0), tx - 1.0)
        b0s[j] = min(int(fx), max(tx - 2, 0))
        wxs[j] = fx - b0s[j]
    b_step = 1 if tx > 1 else 0
    for i in numba.prange(h):
        fy = min(max((i + 0.5) / th - 0.5, 0.0), ty - 1.0)
        a0 = min(int(fy), max(ty - 2, 0))
        a1 = min(a0 + 1, ty - 1)
        wy = fy - a0
        for j in range(w):
            v = img[i, j]
            if not math.isfinite(v):
                out[i, j] = math.nan
                continue
            k = min(max(int(v * bins), 0), bins - 1)
            b0 = b0s[j]
            b1 = b0 + b_step
            wx = wxs[j]
            top = luts[a0, b0, k] * (1.0 - wx) + luts[a0, b1, k] * wx
            bottom = luts[a1, b0, k] * (1.0 - wx) + luts[a1, b1, k] * wx
            out[i, j] = top * (1.0 - wy) + bottom * wy


def _luminance_kernel(rgb: NDArray[np.generic], w: F64, out: F32) -> None:
    _, h, wd = rgb.shape
    for i in numba.prange(h):
        for j in range(wd):
            out[i, j] = w[0] * rgb[0, i, j] + w[1] * rgb[1, i, j] + w[2] * rgb[2, i, j]


def _stretch_kernel(img: F32, lo: float, scale: float, out: F32) -> None:
    """``clip((img - lo) * scale, 0, 1)`` in one pass; NaN stays NaN, inf becomes NaN."""
    h, w = img.shape
    for i in numba.prange(h):
        for j in range(w):
            v = img[i, j]
            if math.isfinite(v):
                out[i, j] = min(max((v - lo) * scale, 0.0), 1.0)
            else:
                out[i, j] = math.nan


_clahe_hist = cast(Callable[..., None], JIT(_clahe_hist_kernel))
_clahe_apply = cast(Callable[..., None], JIT(_clahe_apply_kernel))
_luminance = cast(Callable[..., None], JIT(_luminance_kernel))
_stretch = cast(Callable[..., None], JIT(_stretch_kernel))


def _tile_count(n: int, k: int) -> int:
    """Tiles of equal size ``ceil(n / k)`` along an axis of ``n``, none of them empty.

    Equal sizes matter: the clip limit scales with a tile's pixel count, so a short last
    tile would get a different table. 8 tiles over 10 rows become 5 tiles of 2 rows.
    """
    size = -(-n // min(k, n))
    return -(-n // size)


def clahe(img: F32, params: RadiometryParams = RadiometryParams()) -> F32:
    """Contrast-limited adaptive histogram equalisation of a [0, 1] image.

    The tile is split into ``clahe_tiles`` x ``clahe_tiles`` regions; each region's
    histogram is clipped at ``clahe_clip`` times the flat level, the excess spread evenly,
    and its cumulative histogram becomes a lookup table. Each pixel blends the tables of
    the four nearest region centres. NaN pixels are ignored and stay NaN.
    """
    img = np.ascontiguousarray(img, dtype=np.float32)
    if img.ndim != 2 or not img.size:
        raise ValueError("img must be a non-empty 2-D array")
    h, w = img.shape
    ty, tx = _tile_count(h, params.clahe_tiles), _tile_count(w, params.clahe_tiles)
    luts = np.empty((ty, tx, params.bins), dtype=np.float32)
    _clahe_hist(img, ty, tx, params.bins, params.clahe_clip, luts)
    out = np.empty_like(img)
    _clahe_apply(img, luts, out)
    return out


def harmonise(
    eo: F32,
    ortho: NDArray[np.generic],
    eo_weight: F32 | None = None,
    ortho_weight: F32 | None = None,
    params: RadiometryParams = RadiometryParams(),
) -> tuple[F32, F32]:
    """Harmonise an EO pan tile with an orthophoto tile on the same grid.

    ``ortho`` is either one band or (3, rows, cols) RGB. The weights are the two validity
    rasters. Returns both tiles as float32 in [0, 1], ready for matching.
    """
    band = luminance(ortho, params) if ortho.ndim == 3 else np.asarray(ortho, np.float32)
    if band.shape != np.shape(eo):
        raise ValueError("eo and ortho must cover the same grid (same rows and cols)")
    e = percentile_stretch(eo, eo_weight, params)
    o = percentile_stretch(band, ortho_weight, params)
    e = match_histogram(e, o, eo_weight, ortho_weight, params)
    return clahe(e, params), clahe(o, params)
