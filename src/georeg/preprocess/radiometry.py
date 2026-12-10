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


# ---------------------------------------------------------------- helpers


def _valid_sample(img: F32, weight: F32 | None, min_weight: float) -> F32:
    """Finite pixels with ``weight >= min_weight``, from a regular subsample of the tile."""
    k = max(1, math.isqrt(img.size // _SAMPLE))
    x = img[::k, ::k]
    ok = np.isfinite(x)
    if weight is not None:
        ok &= weight[::k, ::k] >= min_weight
    return np.asarray(x[ok], dtype=np.float32)


def _check_weight(img: F32, weight: F32 | None) -> None:
    if weight is not None and np.shape(weight) != img.shape:
        raise ValueError("image and weight must have the same shape")


# ---------------------------------------------------------------- steps


def luminance(rgb: NDArray[np.generic], params: RadiometryParams = RadiometryParams()) -> F32:
    """One band from an orthophoto's (3, rows, cols) RGB, weighted toward the pan response."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError("rgb must have shape (3, rows, cols)")
    w = np.asarray(params.rgb_weights, dtype=np.float32)
    w = w / w.sum()
    out: F32 = rgb[0].astype(np.float32) * w[0]
    out += rgb[1].astype(np.float32) * w[1]
    out += rgb[2].astype(np.float32) * w[2]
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
    img = np.asarray(img, dtype=np.float32)
    sample = _valid_sample(img, weight, params.min_weight)
    if not sample.size:
        return np.where(np.isnan(img), np.float32(np.nan), np.float32(0.0))
    lo, hi = np.percentile(sample, [params.low_pct, params.high_pct])
    scale = np.float32(1.0 / (hi - lo)) if hi > lo else np.float32(0.0)
    out = (img - np.float32(lo)) * scale
    return np.clip(out, 0.0, 1.0, out=out)


def match_histogram(
    src: F32,
    ref: F32,
    src_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    params: RadiometryParams = RadiometryParams(),
) -> F32:
    """Map ``src`` values so their distribution over valid pixels matches ``ref``'s.

    Quantile mapping at 1024 levels, linear between them; values outside
    the source's range map to the reference's extremes. NaN stays NaN.
    """
    _check_weight(src, src_weight)
    _check_weight(ref, ref_weight)
    s = _valid_sample(np.asarray(src, np.float32), src_weight, params.min_weight)
    r = _valid_sample(np.asarray(ref, np.float32), ref_weight, params.min_weight)
    if not (s.size and r.size):
        return np.array(src, dtype=np.float32)
    q = np.linspace(0.0, 1.0, 1024)
    sq = np.quantile(s, q)
    rq = np.quantile(r, q)
    # np.interp needs increasing x: flat runs in the source keep their first level.
    sq, first = np.unique(sq, return_index=True)
    src = np.ascontiguousarray(src, dtype=np.float32)
    out = np.empty_like(src)
    if sq.size == 1:
        out[:] = rq[first[0]]
        out[np.isnan(src)] = np.nan
        return out
    # The quantile map sampled densely (65 536 steps) so each pixel is one table lookup;
    # the table's own error is far below the 1024 quantile levels it samples.
    grid = np.linspace(sq[0], sq[-1], 65_536)
    lut = np.interp(grid, sq, rq[first])
    _lut(src, float(grid[0]), float(grid[1] - grid[0]), lut, out)
    return out


def _lut_kernel(x: F32, x0: float, step: float, lut: F64, out: F32) -> None:
    """Linear interpolation in a lookup table sampled every ``step`` from ``x0``."""
    h, w = x.shape
    last = lut.size - 1
    for i in numba.prange(h):
        for j in range(w):
            v = x[i, j]
            if not math.isfinite(v):
                out[i, j] = math.nan
                continue
            f = min(max((v - x0) / step, 0.0), float(last))
            k = min(int(f), last - 1)
            t = f - k
            out[i, j] = lut[k] * (1.0 - t) + lut[k + 1] * t


_lut = cast(Callable[..., None], JIT(_lut_kernel))


def _clahe_hist_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    img: F32, ty: int, tx: int, bins: int, clip: float, luts: F32
) -> None:
    """Clipped, redistributed cumulative histogram of each tile, as a [0, 1] LUT."""
    h, w = img.shape
    th = (h + ty - 1) // ty
    tw = (w + tx - 1) // tx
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
    th = (h + ty - 1) // ty
    tw = (w + tx - 1) // tx
    for i in numba.prange(h):
        fy = min(max((i + 0.5) / th - 0.5, 0.0), ty - 1.0)
        a0 = int(fy)
        a1 = min(a0 + 1, ty - 1)
        wy = fy - a0
        for j in range(w):
            v = img[i, j]
            if not math.isfinite(v):
                out[i, j] = math.nan
                continue
            k = min(max(int(v * bins), 0), bins - 1)
            fx = min(max((j + 0.5) / tw - 0.5, 0.0), tx - 1.0)
            b0 = int(fx)
            b1 = min(b0 + 1, tx - 1)
            wx = fx - b0
            top = luts[a0, b0, k] * (1.0 - wx) + luts[a0, b1, k] * wx
            bottom = luts[a1, b0, k] * (1.0 - wx) + luts[a1, b1, k] * wx
            out[i, j] = top * (1.0 - wy) + bottom * wy


_clahe_hist = cast(Callable[..., None], JIT(_clahe_hist_kernel))
_clahe_apply = cast(Callable[..., None], JIT(_clahe_apply_kernel))


def clahe(img: F32, params: RadiometryParams = RadiometryParams()) -> F32:
    """Contrast-limited adaptive histogram equalisation of a [0, 1] image.

    The tile is split into ``clahe_tiles`` x ``clahe_tiles`` regions; each region's
    histogram is clipped at ``clahe_clip`` times the flat level, the excess spread evenly,
    and its cumulative histogram becomes a lookup table. Each pixel blends the tables of
    the four nearest region centres. NaN pixels are ignored and stay NaN.
    """
    if params.clahe_tiles < 1 or params.bins < 2 or params.clahe_clip <= 0:
        raise ValueError("clahe_tiles >= 1, bins >= 2 and clahe_clip > 0 are required")
    img = np.ascontiguousarray(img, dtype=np.float32)
    h, w = img.shape
    ty, tx = min(params.clahe_tiles, h), min(params.clahe_tiles, w)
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
    band = luminance(ortho, params) if ortho.ndim == 3 else ortho.astype(np.float32)
    e = percentile_stretch(eo, eo_weight, params)
    o = percentile_stretch(band, ortho_weight, params)
    e = match_histogram(e, o, eo_weight, ortho_weight, params)
    return clahe(e, params), clahe(o, params)
