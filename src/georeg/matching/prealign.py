"""Phase-correlation pre-alignment for the CPU route.

The CPU route (plan, Phase 1) runs phase correlation before classical features. One
phase correlation per tile pair gives the bulk offset between the EO and orthophoto
tiles; SIFT then searches around that offset, so offsets larger than its search radius
are still matched, and a tile whose correlation peak is clear needs no wider search.

Tiles are block-averaged by ``downsample`` first: the bulk offset needs no fine detail,
and a 1024² tile at factor 4 costs one 256² FFT pair. Shifts up to half the reduced tile
(512 px on a 1024² tile at factor 4) are found.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numba
import numpy as np
import torch

from georeg.geometry._kernels import F32, F64, JIT
from georeg.matching.phasecorr import phase_correlate


@dataclass(frozen=True, slots=True)
class PreAlign:
    """Bulk offset from the EO tile to the orthophoto tile."""

    #: (dx, dy) in full-resolution pixels: orthophoto position = EO position + offset.
    offset: tuple[float, float]
    #: Phase-correlation peak height, 0 to 1. Low values mean no reliable offset.
    peak: float


def _block_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    t: F32, w: F32, use_w: bool, k: int, s: F64, n: F64
) -> None:
    """Per block of ``k`` x ``k`` pixels: sum and count of the valid ones (finite, and
    weight > 0 when ``use_w``)."""
    bh, bw = s.shape
    for bi in numba.prange(bh):
        for bj in range(bw):
            acc = 0.0
            cnt = 0.0
            for i in range(bi * k, bi * k + k):
                for j in range(bj * k, bj * k + k):
                    v = t[i, j]
                    if math.isfinite(v) and (not use_w or w[i, j] > 0.0):
                        acc += v
                        cnt += 1.0
            s[bi, bj] = acc
            n[bi, bj] = cnt


_block = cast(Callable[..., None], JIT(_block_kernel))


def _reduce(tile: F32, weight: F32 | None, factor: int) -> torch.Tensor:
    """Block mean of the valid pixels; empty blocks get the mean of the valid pixels, so
    that they add no structure to the correlation."""
    t = np.ascontiguousarray(tile, dtype=np.float32)
    if t.ndim != 2:
        raise ValueError(f"tiles must be 2-D (one band), got shape {t.shape}")
    w = t if weight is None else np.ascontiguousarray(weight, dtype=np.float32)
    shape = (t.shape[0] // factor, t.shape[1] // factor)
    s, n = np.empty(shape), np.empty(shape)
    _block(t, w, weight is not None, factor, s, n)
    total = n.sum()
    fill = s.sum() / total if total > 0 else 0.0
    out = np.where(n > 0, s / np.maximum(n, 1.0), fill).astype(np.float32)
    return torch.from_numpy(out)


def prealign(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    downsample: int = 4,
) -> PreAlign:
    """The bulk offset between two tiles on one grid, from phase correlation."""
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    for wt in (eo_weight, ref_weight):
        if wt is not None and np.shape(wt) != np.shape(eo):
            raise ValueError("tile and weight must have the same shape")
    if downsample < 1:
        raise ValueError("downsample must be >= 1")
    a = _reduce(eo, eo_weight, downsample)
    b = _reduce(ref, ref_weight, downsample)
    if min(a.shape) < 3:
        raise ValueError("tile too small for this downsample factor")
    res = phase_correlate(a, b)
    dy, dx = (float(v) * downsample for v in res.shift)
    return PreAlign((dx, dy), float(res.peak))
