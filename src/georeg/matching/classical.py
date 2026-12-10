"""Classical feature matching for the CPU route: SIFT, ratio test, per-tile MAGSAC++.

The CPU route (plan, Phase 1) runs phase correlation and classical features first and
learned matchers only on hard tiles, chosen per job. This module is the classical part:
OpenCV SIFT keypoints on the harmonised EO and orthophoto tiles, Lowe's ratio test, a
search-radius check (both tiles are already orthorectified onto one grid, so true matches
lie within the RPC's error of each other), and MAGSAC++ fitting a local affine per tile,
the second of the four outlier layers (SRS FR-ENG-008).

Inputs are harmonised tiles (float32 in [0, 1], NaN for no-data) and their validity
rasters. Coordinates are (x, y) = (column, row) pixel centres of the tile grid.

Parameter defaults are provisional (see ``SiftParams``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from georeg.geometry._kernels import F32, F64

_MIN_FIT = 3  # an affine needs three point pairs


@dataclass(frozen=True, slots=True)
class SiftParams:
    """Settings for SIFT matching. Defaults are provisional, to be tuned on the benchmark."""

    #: Most keypoints kept per tile, strongest first (0 = no limit).
    max_features: int = 4000
    #: Lowe's ratio: best match distance below this fraction of the second best.
    ratio: float = 0.8
    #: Largest offset in pixels between matched points; the expected RPC error plus margin.
    max_shift_px: float = 32.0
    #: MAGSAC++ residual threshold for a local affine, in pixels.
    ransac_px: float = 1.5
    #: Pixels whose validity weight is below this are not searched for keypoints.
    min_weight: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.ratio <= 1.0:
            raise ValueError("ratio must be in (0, 1]")
        if self.max_shift_px <= 0 or self.ransac_px <= 0 or self.max_features < 0:
            raise ValueError("max_shift_px and ransac_px must be > 0, max_features >= 0")


@dataclass(frozen=True, slots=True)
class TileMatches:
    """Tie points between an EO tile and its orthophoto tile, after outlier rejection."""

    #: (n, 2) EO and orthophoto positions, (x, y) pixel centres on the tile grid.
    eo_xy: F64
    ref_xy: F64
    #: (n,) match quality in (0, 1]: 1 - best / second-best descriptor distance.
    score: F64
    #: The tile's local affine (2 x 3, EO to orthophoto) from MAGSAC++, or None when there
    #: were too few matches to fit one.
    affine: F64 | None

    @property
    def count(self) -> int:
        return int(self.eo_xy.shape[0])


def _empty() -> TileMatches:
    z = np.zeros((0, 2))
    return TileMatches(z, z.copy(), np.zeros(0), None)


def _to_u8(
    tile: F32, weight: F32 | None, min_weight: float
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """8-bit image (NaN as 0) and the detection mask (255 where valid)."""
    t = np.asarray(tile, dtype=np.float32)
    valid = np.isfinite(t)
    if weight is not None:
        if np.shape(weight) != t.shape:
            raise ValueError("tile and weight must have the same shape")
        valid &= np.asarray(weight) >= min_weight
    with np.errstate(invalid="ignore"):
        x = np.where(valid, np.clip(t, 0.0, 1.0), 0.0)
    img = (x * 255.0 + 0.5).astype(np.uint8)
    return img, valid.astype(np.uint8) * 255


def sift_match(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    params: SiftParams = SiftParams(),
) -> TileMatches:
    """Match an EO tile to its orthophoto tile with SIFT and keep the MAGSAC++ inliers."""
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    a, ma = _to_u8(eo, eo_weight, params.min_weight)
    b, mb = _to_u8(ref, ref_weight, params.min_weight)
    sift = cv2.SIFT.create(nfeatures=params.max_features)
    ka, da = sift.detectAndCompute(a, ma)
    kb, db = sift.detectAndCompute(b, mb)
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return _empty()
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [
        (m.queryIdx, m.trainIdx, 1.0 - m.distance / max(n.distance, 1e-12))
        for m, n in (p for p in pairs if len(p) == 2)
        if m.distance < params.ratio * n.distance
    ]
    if len(good) < _MIN_FIT:
        return _empty()
    qi, ti, score = (np.array(v) for v in zip(*good, strict=True))
    pa = np.array([ka[i].pt for i in qi], dtype=np.float64)
    pb = np.array([kb[i].pt for i in ti], dtype=np.float64)
    near = np.hypot(*(pb - pa).T) <= params.max_shift_px
    pa, pb, score = pa[near], pb[near], score[near]
    if len(pa) < _MIN_FIT:
        return _empty()
    affine, inl = cv2.estimateAffine2D(
        pa, pb, method=cv2.USAC_MAGSAC, ransacReprojThreshold=params.ransac_px
    )
    if affine is None:
        return _empty()
    keep = inl.ravel().astype(bool)
    return TileMatches(pa[keep], pb[keep], score[keep].astype(np.float64), affine)
