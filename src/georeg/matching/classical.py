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
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from georeg.geometry._kernels import F32, F64

_MIN_FIT = 3  # an affine needs three point pairs
#: Keypoints closer than this many ``KeyPoint.size`` to an invalid pixel are dropped: their
#: Gaussian-weighted orientation and descriptor windows would encode the no-data edge, and
#: tiles on one grid share that edge, so such keypoints match each other at zero shift.
#: The full descriptor support is about 5.4 sizes; 1.5 removed the edge matches on
#: synthetic footprints while keeping most true matches. Provisional, like ``SiftParams``.
_SUPPORT = 1.5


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
        if self.max_shift_px <= 0:
            raise ValueError("max_shift_px must be > 0")
        if self.ransac_px <= 0:
            raise ValueError("ransac_px must be > 0")
        if self.max_features < 0:
            raise ValueError("max_features must be >= 0 (0 = no limit)")
        if not 0.0 <= self.min_weight <= 1.0:
            raise ValueError("min_weight must be in [0, 1]")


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
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.bool_]]:
    """8-bit image, the detection mask (255 where valid) and the validity raster.

    The valid pixels are stretched to the full 8-bit range so that low-contrast tiles keep
    their texture; invalid pixels are 0.
    """
    t = np.asarray(tile, dtype=np.float32)
    if t.ndim != 2:
        raise ValueError(f"tiles must be 2-D (one band), got shape {t.shape}")
    valid = np.isfinite(t)
    if weight is not None:
        if np.shape(weight) != t.shape:
            raise ValueError("tile and weight must have the same shape")
        valid &= np.asarray(weight) >= min_weight
    with np.errstate(invalid="ignore"):
        x = np.clip(t, 0.0, 1.0)
    lo = float(np.min(x, where=valid, initial=1.0))
    hi = float(np.max(x, where=valid, initial=0.0))
    gain = 255.0 / (hi - lo) if hi > lo else 0.0
    img = np.where(valid, (x - lo) * gain + 0.5, 0.0).astype(np.uint8)
    return img, valid.astype(np.uint8) * 255, valid


def _detect(
    sift: cv2.SIFT, img: NDArray[np.uint8], mask: NDArray[np.uint8], valid: NDArray[np.bool_]
) -> tuple[F64, NDArray[np.float32] | None]:
    """Keypoint positions (n, 2) and descriptors, dropping keypoints whose descriptor
    support reaches invalid pixels (their descriptors would encode the no-data edge)."""
    kps, found = sift.detectAndCompute(img, mask)
    desc = cast("NDArray[np.float32] | None", found)
    if desc is None or not kps:
        return np.zeros((0, 2)), None
    xy = np.array([k.pt for k in kps], dtype=np.float64)
    if not valid.all():
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        r = np.array([k.size for k in kps]) * _SUPPORT
        col, row = np.rint(xy).astype(np.intp).T
        ok = dist[row, col] > r
        xy, desc = xy[ok], desc[ok]
    return xy, desc


def _unique_pairs(pa: F64, pb: F64, score: F64) -> tuple[F64, F64, F64]:
    """One-to-one pairs: per EO point and per orthophoto point keep the best-scoring pair.

    SIFT emits one keypoint per dominant orientation at the same position, and several EO
    keypoints can pick the same orthophoto keypoint; duplicates would be counted as
    independent tie points downstream.
    """
    order = np.argsort(-score, kind="stable")
    pa, pb, score = pa[order], pb[order], score[order]
    for side in (0, 1):
        _, first = np.unique((pa, pb)[side], axis=0, return_index=True)
        first.sort()
        pa, pb, score = pa[first], pb[first], score[first]
    return pa, pb, score


def sift_match(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    params: SiftParams = SiftParams(),
) -> TileMatches:
    """Match an EO tile to its orthophoto tile with SIFT and keep the MAGSAC++ inliers.

    ``eo`` and ``ref`` are 2-D tiles of the same shape; the weights, if given, are their
    validity rasters in [0, 1]. Tie points are one-to-one.
    """
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    a, ma, va = _to_u8(eo, eo_weight, params.min_weight)
    b, mb, vb = _to_u8(ref, ref_weight, params.min_weight)
    sift = cv2.SIFT.create(nfeatures=params.max_features)
    xa, da = _detect(sift, a, ma, va)
    xb, db = _detect(sift, b, mb, vb)
    if da is None or db is None or len(xa) < 2 or len(xb) < 2:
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
    pa, pb = xa[qi], xb[ti]
    near = np.hypot(*(pb - pa).T) <= params.max_shift_px
    pa, pb, score = _unique_pairs(pa[near], pb[near], score[near].astype(np.float64))
    if len(pa) < _MIN_FIT:
        return _empty()
    fit, inl = cv2.estimateAffine2D(
        pa, pb, method=cv2.USAC_MAGSAC, ransacReprojThreshold=params.ransac_px
    )
    affine = cast("F64 | None", fit)  # None when MAGSAC++ finds no model
    if affine is None:
        return _empty()
    keep = inl.ravel().astype(bool)
    return TileMatches(pa[keep], pb[keep], score[keep], affine)
