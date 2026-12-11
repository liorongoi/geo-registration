"""Classical feature matching for the CPU route: SIFT, ratio test, per-tile MAGSAC++.

The CPU route (plan, Phase 1) runs phase correlation and classical features first and
learned matchers only on hard tiles, chosen per job. This module is the classical part:
OpenCV SIFT keypoints on the harmonised EO and orthophoto tiles, guided matching (both
tiles are already orthorectified onto one grid, so true matches lie within the RPC's error
of each other, and each EO keypoint is compared only with orthophoto keypoints that
close to it), Lowe's ratio test among those candidates, and MAGSAC++ fitting a local
affine per tile, the second of the four outlier layers (SRS FR-ENG-008).

Inputs are harmonised tiles (float32 in [0, 1], NaN for no-data) and their validity
rasters. Coordinates are (x, y) = (column, row) pixel centres of the tile grid.

Parameter defaults are provisional (see ``SiftParams``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import cv2
import numba
import numpy as np
from numpy.typing import NDArray

from georeg.geometry._kernels import F32, F64, JIT, Bool

MIN_FIT = 3  # an affine needs three point pairs
#: Most grid cells per side in guided matching. Cells are at least ``max_shift_px`` wide;
#: this cap keeps the cell index small when the search radius is tiny next to the tile.
_MAX_CELLS = 256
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
    #: Lowe's ratio: best match distance below this fraction of the second best among the
    #: orthophoto keypoints within ``max_shift_px``. A keypoint with fewer than two
    #: candidates there is not matched, since its uniqueness cannot be tested.
    ratio: float = 0.8
    #: Search radius in pixels: the expected RPC error plus margin.
    max_shift_px: float = 32.0
    #: MAGSAC++ residual threshold for a local affine, in pixels.
    ransac_px: float = 1.5
    #: Fewest MAGSAC++ inliers for a tile's affine to count. Guided matching compares each
    #: keypoint with only a few candidates, so chance matches pass the ratio test more
    #: often; on unrelated synthetic tiles MAGSAC++ found 3 to 6 chance inliers.
    min_inliers: int = 8
    #: Pixels whose validity weight is below this are not searched for keypoints.
    min_weight: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.ratio <= 1.0:
            raise ValueError("ratio must be in (0, 1]")
        if self.max_shift_px <= 0:
            raise ValueError("max_shift_px must be > 0")
        if self.ransac_px <= 0:
            raise ValueError("ransac_px must be > 0")
        if self.min_inliers < MIN_FIT:
            raise ValueError(f"min_inliers must be >= {MIN_FIT} (an affine needs three pairs)")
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


def no_matches() -> TileMatches:
    """A tile pair without tie points."""
    z = np.zeros((0, 2))
    return TileMatches(z, z.copy(), np.zeros(0), None)


def fit_local_affine(
    pa: F64, pb: F64, score: F64, *, ransac_px: float, min_inliers: int
) -> TileMatches:
    """Candidate pairs, kept if MAGSAC++ fits a local affine (EO to orthophoto) with at
    least ``min_inliers`` inliers: the second outlier layer (SRS FR-ENG-008)."""
    if len(pa) < min_inliers:
        return no_matches()
    fit, inl = cv2.estimateAffine2D(pa, pb, method=cv2.USAC_MAGSAC, ransacReprojThreshold=ransac_px)
    affine = cast("F64 | None", fit)  # None when MAGSAC++ finds no model
    if affine is None:
        return no_matches()
    keep = inl.ravel().astype(bool)
    if keep.sum() < min_inliers:
        return no_matches()
    return TileMatches(pa[keep], pb[keep], score[keep], affine)


def stretch(tile: F32, weight: F32 | None, min_weight: float) -> tuple[F32, Bool]:
    """The tile's valid pixels (finite, weight at least ``min_weight``) stretched to
    [0, 1] so that low-contrast tiles keep their texture, invalid pixels 0; and the
    valid mask. Values are clipped to [0, 1] first, as harmonised tiles are."""
    t = np.asarray(tile, dtype=np.float32)
    if t.ndim != 2:
        raise ValueError(f"tiles must be 2-D (one band), got shape {t.shape}")
    valid = np.isfinite(t)
    if weight is not None:
        if np.shape(weight) != t.shape:
            raise ValueError("tile and weight must have the same shape")
        valid &= np.asarray(weight) >= min_weight
    x = np.clip(t, 0.0, 1.0)
    lo = float(np.min(x, where=valid, initial=1.0))
    hi = float(np.max(x, where=valid, initial=0.0))
    gain = np.float32(1.0 / (hi - lo) if hi > lo else 0.0)
    out: F32 = np.where(valid, (x - lo) * gain, np.float32(0.0))
    return out, valid


def _to_u8(
    tile: F32, weight: F32 | None, min_weight: float
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """8-bit image (:func:`stretch` to the full 8-bit range) and the detection mask
    (nonzero where valid)."""
    x, valid = stretch(tile, weight, min_weight)
    img = (x * 255.0 + 0.5).astype(np.uint8)
    return img, valid.view(np.uint8)


def _detect(
    sift: cv2.SIFT, img: NDArray[np.uint8], mask: NDArray[np.uint8]
) -> tuple[F64, NDArray[np.float32] | None]:
    """Keypoint positions (n, 2) and descriptors, dropping keypoints whose descriptor
    support reaches invalid pixels (their descriptors would encode the no-data edge)."""
    kps, found = sift.detectAndCompute(img, mask)
    desc = cast("NDArray[np.float32] | None", found)
    if desc is None or not kps:
        return np.zeros((0, 2)), None
    xy = np.asarray(cv2.KeyPoint.convert(kps), dtype=np.float64)
    if not mask.all():
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_5)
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


def _guided_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    xa: F64,
    da: F32,
    xb: F64,
    db: F32,
    start: NDArray[np.intp],
    ncx: int,
    ncy: int,
    cell: float,
    radius: float,
    ratio: float,
    best: NDArray[np.intp],
    score: F64,
) -> None:
    """For each EO keypoint, the best and second-best orthophoto descriptors within
    ``radius`` pixels. ``best`` (preset to -1) and ``score`` are written only where the
    ratio test passes, which needs at least two candidates within the radius.

    ``xb``/``db`` are sorted by grid cell (``cell`` px squares, row-major) and the
    orthophoto keypoints of cell ``c`` are ``start[c]:start[c + 1]``; with ``cell >= radius``
    the 3 x 3 cells around a point hold every candidate.
    """
    r2 = radius * radius
    ndim = da.shape[1]
    for i in numba.prange(xa.shape[0]):
        cx = int(xa[i, 0] // cell)
        cy = int(xa[i, 1] // cell)
        d1 = np.inf
        d2 = np.inf
        j1 = -1
        for gy in range(max(cy - 1, 0), min(cy + 2, ncy)):
            for gx in range(max(cx - 1, 0), min(cx + 2, ncx)):
                c = gy * ncx + gx
                for j in range(start[c], start[c + 1]):
                    ox = xb[j, 0] - xa[i, 0]
                    oy = xb[j, 1] - xa[i, 1]
                    if ox * ox + oy * oy > r2:
                        continue
                    d = 0.0
                    for k in range(ndim):
                        t = da[i, k] - db[j, k]
                        d += t * t
                        if d >= d2:
                            break  # cannot be first or second best: skip the rest
                    if d < d1:
                        d2 = d1
                        d1 = d
                        j1 = j
                    elif d < d2:
                        d2 = d
        if d2 < np.inf and d1 < ratio * ratio * d2:  # d2 finite: two candidates seen
            best[i] = j1
            score[i] = 1.0 - math.sqrt(d1 / d2)


_guided = cast(Callable[..., None], JIT(_guided_kernel))


def _guided_match(
    xa: F64,
    da: NDArray[np.float32],
    xb: F64,
    db: NDArray[np.float32],
    params: SiftParams,
    *,
    prior: tuple[float, float] = (0.0, 0.0),
) -> tuple[F64, F64, F64]:
    """Ratio-test matches where each EO keypoint is compared only with the orthophoto
    keypoints within ``max_shift_px`` of its expected position, ``xa + prior``."""
    if len(xa) == 0 or len(xb) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    # Grid from the orthophoto keypoints' corner, so that no orthophoto cell index is
    # negative; the kernel only uses coordinate differences, so shifting both sets changes
    # nothing else. Shifted EO points may fall outside the grid: the kernel clips the 3 x 3
    # cell window to the grid, so they simply find no candidates.
    lo = xb.min(axis=0)
    xa_g, xb_g = xa + np.asarray(prior) - lo, xb - lo
    cell = max(params.max_shift_px, float(xb_g.max()) / _MAX_CELLS)
    cxy = (xb_g // cell).astype(np.intp)
    ncx = int(cxy[:, 0].max()) + 1
    ncy = int(cxy[:, 1].max()) + 1
    key = cxy[:, 1] * ncx + cxy[:, 0]
    order = np.argsort(key, kind="stable")
    start = np.searchsorted(key[order], np.arange(ncx * ncy + 1)).astype(np.intp)
    xb_s = xb[order]  # sorted by cell; ``best`` indexes this order
    best = np.full(len(xa), -1, np.intp)
    score = np.zeros(len(xa))
    _guided(
        xa_g,
        np.ascontiguousarray(da),
        xb_s - lo,
        db[order],
        start,
        ncx,
        ncy,
        cell,
        params.max_shift_px,
        params.ratio,
        best,
        score,
    )
    ok = best >= 0
    return xa[ok], xb_s[best[ok]], score[ok]


@dataclass(frozen=True, slots=True)
class TileFeatures:
    """SIFT keypoints of one tile: positions (n, 2) and descriptors (n, 128)."""

    xy: F64
    desc: NDArray[np.float32] | None


def detect_features(
    tile: F32, weight: F32 | None = None, params: SiftParams = SiftParams()
) -> TileFeatures:
    """SIFT keypoints of a tile, away from pixels whose weight is below ``min_weight``."""
    img, mask = _to_u8(tile, weight, params.min_weight)
    return TileFeatures(*_detect(cv2.SIFT.create(nfeatures=params.max_features), img, mask))


def match_features(
    eo: TileFeatures,
    ref: TileFeatures,
    *,
    params: SiftParams = SiftParams(),
    prior: tuple[float, float] = (0.0, 0.0),
) -> TileMatches:
    """Guided ratio-test matches around ``prior``, kept if MAGSAC++ finds a local affine
    with at least ``min_inliers`` inliers. Detection is separate, so one tile pair can be
    matched around several priors without detecting again."""
    if eo.desc is None or ref.desc is None:
        return no_matches()
    pa, pb, score = _unique_pairs(
        *_guided_match(eo.xy, eo.desc, ref.xy, ref.desc, params, prior=prior)
    )
    return fit_local_affine(
        pa, pb, score, ransac_px=params.ransac_px, min_inliers=params.min_inliers
    )


def sift_match(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    params: SiftParams = SiftParams(),
    prior: tuple[float, float] = (0.0, 0.0),
) -> TileMatches:
    """Match an EO tile to its orthophoto tile with SIFT and keep the MAGSAC++ inliers.

    ``eo`` and ``ref`` are 2-D tiles of the same shape; the weights, if given, are their
    validity rasters in [0, 1]. ``prior`` is the expected (dx, dy) offset from EO to
    orthophoto, for example from phase correlation; the search radius is centred on it.
    Tie points are one-to-one.
    """
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    return match_features(
        detect_features(eo, eo_weight, params),
        detect_features(ref, ref_weight, params),
        params=params,
        prior=prior,
    )
