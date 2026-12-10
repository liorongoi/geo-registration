"""Masks and the validity-weight raster (architecture, "Masks and the validity-weight raster").

Each mask gives every pixel of a tile a weight from 0 to 1, and the validity raster is
their product. It feeds tile selection, matcher confidence and point weighting, and the
radiometric normalisation computes its percentiles only where validity is high.

This module holds the masks computed from the tile's own pixels: no-data and
saturation, cloud from a vendor or model mask (buffered), water from NDWI, and terrain
and building shadow from low luminance. Two tile-level measures decide routing rather
than weights: texture strength (smaller eigenvalue of the structure tensor) and
repetitiveness (autocorrelation side-peak ratio).

Masks that need more than one tile's pixels come later in Phase 1: cloud shadow (sun
geometry and cloud-height search), elevated objects (nDSM or segmentation), static water
layers and the change mask (after the first matching pass).

All thresholds are arguments. Their defaults are provisional (see ``MaskParams``) until
they are tuned on the benchmark.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numba
import numpy as np
import torch
from numpy.typing import NDArray

from georeg.geometry._kernels import JIT

F32 = NDArray[np.float32]
Bool = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class MaskParams:
    """Mask thresholds. Defaults are provisional, to be tuned on the benchmark."""

    #: Pixels this close to a cloud also get weight 0 (architecture: "a few pixels").
    cloud_buffer_px: int = 3
    #: McFeeters NDWI = (green - NIR) / (green + NIR) above this is open water.
    ndwi_water: float = 0.0
    #: A pixel is shadow when its luminance is below this fraction of the tile's median
    #: valid luminance.
    shadow_fraction: float = 0.4
    #: Weight inside shadow (architecture: "low weight").
    shadow_weight: float = 0.3
    #: Pixels within this distance of a shadow boundary get weight 0, since shadow edges
    #: move with the sun angle.
    shadow_edge_px: int = 2


# ---------------------------------------------------------------- kernels


def _dilate_rows_kernel(mask: Bool, r: int, out: Bool) -> None:
    """``out[i, j]`` is True when ``mask`` is True anywhere in ``[j - r, j + r]``."""
    h, w = mask.shape
    for i in numba.prange(h):
        last = -(10**9)  # column of the last True seen, scanning left to right
        for j in range(min(r, w)):
            if mask[i, j]:
                last = j
        for j in range(w):
            k = j + r
            if k < w and mask[i, k]:
                last = k
            out[i, j] = last >= j - r


def _dilate_cols_kernel(mask: Bool, r: int, out: Bool) -> None:
    """Column version of :func:`_dilate_rows_kernel`, parallel over columns."""
    h, w = mask.shape
    for j in numba.prange(w):
        last = -(10**9)
        for i in range(min(r, h)):
            if mask[i, j]:
                last = i
        for i in range(h):
            k = i + r
            if k < h and mask[k, j]:
                last = k
            out[i, j] = last >= i - r


def _nodata_kernel(img: F32, nodata: float, saturation: float, out: F32) -> None:
    h, w = img.shape
    for i in numba.prange(h):
        for j in range(w):
            v = img[i, j]
            ok = math.isfinite(v) and v != nodata and v < saturation
            out[i, j] = 1.0 if ok else 0.0


def _ndwi_kernel(green: F32, nir: F32, threshold: float, out: Bool) -> None:
    h, w = green.shape
    for i in numba.prange(h):
        for j in range(w):
            g = green[i, j]
            n = nir[i, j]
            s = g + n
            out[i, j] = s > 0.0 and (g - n) > threshold * s


def _shadow_kernel(dark: Bool, near_dark: Bool, near_lit: Bool, inside: float, out: F32) -> None:
    h, w = dark.shape
    for i in numba.prange(h):
        for j in range(w):
            if near_dark[i, j] and near_lit[i, j]:
                out[i, j] = 0.0  # on a shadow boundary
            elif dark[i, j]:
                out[i, j] = inside
            else:
                out[i, j] = 1.0


def _structure_kernel(img: F32, weight: F32) -> tuple[float, float, float, float]:
    """Weighted sums of Ix², Iy², IxIy over a tile (central differences), and the weight.

    A pixel counts only when it and its four neighbours have weight > 0, so gradients that
    reach into no-data or masked pixels (often filled with 0) do not add false texture.
    """
    h, w = img.shape
    sxx = np.zeros(h)
    syy = np.zeros(h)
    sxy = np.zeros(h)
    sw = np.zeros(h)
    for i in numba.prange(1, h - 1):
        for j in range(1, w - 1):
            wt = weight[i, j]
            if not (
                wt > 0.0
                and weight[i, j - 1] > 0.0
                and weight[i, j + 1] > 0.0
                and weight[i - 1, j] > 0.0
                and weight[i + 1, j] > 0.0
            ):
                continue
            gx = 0.5 * (img[i, j + 1] - img[i, j - 1])
            gy = 0.5 * (img[i + 1, j] - img[i - 1, j])
            if not (math.isfinite(gx) and math.isfinite(gy)):
                continue
            sxx[i] += wt * gx * gx
            syy[i] += wt * gy * gy
            sxy[i] += wt * gx * gy
            sw[i] += wt
    return sxx.sum(), syy.sum(), sxy.sum(), sw.sum()


_dilate_rows = cast(Callable[..., None], JIT(_dilate_rows_kernel))
_dilate_cols = cast(Callable[..., None], JIT(_dilate_cols_kernel))
_nodata = cast(Callable[..., None], JIT(_nodata_kernel))
_ndwi = cast(Callable[..., None], JIT(_ndwi_kernel))
_shadow = cast(Callable[..., None], JIT(_shadow_kernel))
_structure = cast(Callable[..., tuple[float, float, float, float]], JIT(_structure_kernel))


# ---------------------------------------------------------------- masks


def dilate(mask: Bool, radius: int) -> Bool:
    """True where ``mask`` is True within ``radius`` pixels (square neighbourhood)."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    mask = np.ascontiguousarray(mask, dtype=bool)
    if radius == 0:
        return mask.copy()
    rows = np.empty_like(mask)
    out = np.empty_like(mask)
    _dilate_rows(mask, radius, rows)
    _dilate_cols(rows, radius, out)
    return out


def nodata_weight(img: F32, *, nodata: float | None = None, saturation: float | None = None) -> F32:
    """0 where a pixel is NaN, equals ``nodata`` or is at or above ``saturation``; else 1."""
    out = np.empty(img.shape, dtype=np.float32)
    _nodata(
        np.ascontiguousarray(img, dtype=np.float32),
        # Rounded to float32 like the pixels, so a value such as -3.4e38 still matches.
        math.nan if nodata is None else float(np.float32(nodata)),
        math.inf if saturation is None else float(saturation),
        out,
    )
    return out


def cloud_weight(cloud: Bool, params: MaskParams = MaskParams()) -> F32:
    """0 on clouds and within ``cloud_buffer_px`` of them; else 1.

    ``cloud`` is a boolean mask from the vendor or a cloud model, on the tile's grid.
    """
    return (~dilate(cloud, params.cloud_buffer_px)).astype(np.float32)


def water_mask(green: F32, nir: F32, params: MaskParams = MaskParams()) -> Bool:
    """Open water from McFeeters NDWI on the multispectral green and NIR bands."""
    if green.shape != nir.shape:
        raise ValueError("green and nir must have the same shape")
    out = np.empty(green.shape, dtype=bool)
    with np.errstate(all="ignore"):
        _ndwi(
            np.ascontiguousarray(green, dtype=np.float32),
            np.ascontiguousarray(nir, dtype=np.float32),
            params.ndwi_water,
            out,
        )
    return out


def shadow_weight(lum: F32, valid: Bool, params: MaskParams = MaskParams()) -> F32:
    """Low weight in shadow, 0 on shadow boundaries, 1 elsewhere.

    Shadow is luminance below ``shadow_fraction`` of the tile's median over ``valid``
    pixels (estimated from every 4th pixel on each axis). Pixels within ``shadow_edge_px``
    of the boundary on either side get 0.
    """
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != lum.shape:
        raise ValueError("lum and valid must have the same shape")
    # The median from every 4th pixel per axis: 16x less work, and ample for a threshold.
    sample = lum[::4, ::4][valid[::4, ::4]]
    if sample.size < 256:  # small tile: use every pixel
        sample = lum[valid]
    if not sample.size:
        return np.ones(lum.shape, dtype=np.float32)
    threshold = params.shadow_fraction * float(np.median(sample))
    dark = (lum < threshold) & valid
    r = params.shadow_edge_px
    out = np.empty(lum.shape, dtype=np.float32)
    _shadow(dark, dilate(dark, r), dilate(~dark & valid, r), params.shadow_weight, out)
    return out


def validity(*weights: F32) -> F32:
    """The validity raster: the product of the mask weights."""
    if not weights:
        raise ValueError("at least one weight is needed")
    out = np.array(weights[0], dtype=np.float32)
    for w in weights[1:]:
        np.multiply(out, w, out=out)
    return out


# ---------------------------------------------------------------- tile measures


def texture_strength(img: F32, weight: F32 | None = None) -> float:
    """Smaller eigenvalue of the tile's mean structure tensor, in (DN / px)².

    Low values mean low texture in at least one direction (flat fields, water, or lines
    that only fix one axis). ``weight`` (for example the validity raster) weights each
    pixel's gradient; NaN pixels are skipped.
    """
    img = np.ascontiguousarray(img, dtype=np.float32)
    w = np.ones(img.shape, np.float32) if weight is None else np.asarray(weight, np.float32)
    if img.shape != w.shape:
        raise ValueError("img and weight must have the same shape")
    sxx, syy, sxy, sw = _structure(img, np.ascontiguousarray(w))
    if sw <= 0.0:
        return 0.0
    a, b, c = sxx / sw, syy / sw, sxy / sw
    return max(0.5 * (a + b) - math.sqrt(0.25 * (a - b) ** 2 + c * c), 0.0)


def _fast_len(n: int) -> int:
    """Smallest 2^a 3^b 5^c at or above ``n``: sizes the FFT is fast for."""
    best = 1 << max(n - 1, 0).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            m = p35
            while m < n:
                m *= 2
            best = min(best, m)
            p35 *= 3
        p5 *= 5
    return best


def side_peak_ratio(img: F32, exclude_px: int = 3) -> float:
    """Highest autocorrelation peak outside the centre, relative to the centre peak.

    Values near 1 mean the tile repeats itself (orchards, parking lots, crop rows), so a
    matcher may lock onto the wrong period. Lags up to half the tile on each axis count;
    each is normalised by its overlap so long lags are not penalised. Lags within
    ``exclude_px`` of zero are the main peak's own lobe and are ignored. NaN pixels count
    as the tile mean. Only local maxima count, so the slow fall-off of the main peak in
    smooth imagery is not mistaken for repetition.
    """
    if exclude_px < 0:
        raise ValueError("exclude_px must be non-negative")
    # A fresh contiguous copy: torch rejects negative strides and warns on read-only arrays.
    x = torch.from_numpy(np.array(img, dtype=np.float32, order="C"))
    finite = torch.isfinite(x)
    if not bool(finite.any()):
        return 0.0
    x = torch.where(finite, x - x[finite].mean(), 0.0)
    h, w = x.shape
    hy, hx = h // 2, w // 2
    # Padding by half the tile keeps lags up to h/2, w/2 free of circular wrap-around.
    sy, sx = _fast_len(h + hy), _fast_len(w + hx)
    f = torch.fft.rfft2(x, s=(sy, sx))
    ac = torch.fft.irfft2(f * f.conj(), s=(sy, sx))
    centre = float(ac[0, 0])
    if centre <= 0.0:
        return 0.0
    rows = torch.cat([ac[-hy:], ac[: hy + 1]]) if hy else ac[:1]
    block = torch.cat([rows[:, -hx:], rows[:, : hx + 1]], dim=1) if hx else rows[:, :1]
    oy = h - torch.arange(-hy, hy + 1).abs()
    ox = w - torch.arange(-hx, hx + 1).abs()
    block = block / (oy[:, None] * ox[None, :]).to(block.dtype) * (h * w / centre)
    # Keep only local maxima: at least every 3 x 3 neighbour (pad -inf). Shifted maxima are
    # far faster on the CPU than max_pool2d.
    ny, nx = block.shape
    pad = torch.nn.functional.pad(block, (1, 1, 1, 1), value=-math.inf)
    pooled = block.clone()
    for dy in range(3):
        for dx in range(3):
            torch.maximum(pooled, pad[dy : dy + ny, dx : dx + nx], out=pooled)
    block = torch.where(block >= pooled, block, -math.inf)
    e = exclude_px
    block[max(hy - e, 0) : hy + e + 1, max(hx - e, 0) : hx + e + 1] = -math.inf
    return max(float(block.max()), 0.0)
