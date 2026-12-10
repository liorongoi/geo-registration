from __future__ import annotations

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from georeg.geometry.synthetic import texture
from georeg.matching.classical import SiftParams, _guided_match, sift_match


def _scene(size: int, seed: int) -> np.ndarray:
    return texture((size, size), seed)


def _warp(img: np.ndarray, a: np.ndarray) -> np.ndarray:
    h, w = img.shape
    return cv2.warpAffine(img, a, (w, h), flags=cv2.INTER_CUBIC, borderValue=np.nan)


def test_recovers_shift_and_small_rotation() -> None:
    big = _scene(640, 1)
    t = np.deg2rad(1.0)
    a = np.array([[np.cos(t), -np.sin(t), 7.3], [np.sin(t), np.cos(t), -4.6]])
    ref = _warp(big, a)[64:576, 64:576]
    eo = big[64:576, 64:576]
    m = sift_match(eo, ref)
    assert m.count >= 50
    assert m.affine is not None
    # The tile affine maps EO tile coordinates to ref tile coordinates: same as `a` with
    # the crop offset applied.
    expect = a.copy()
    expect[:, 2] += a[:, :2] @ [64, 64] - [64, 64]
    np.testing.assert_allclose(m.affine[:, :2], expect[:, :2], atol=2e-3)
    np.testing.assert_allclose(m.affine[:, 2], expect[:, 2], atol=0.2)
    res = m.ref_xy - (m.eo_xy @ expect[:, :2].T + expect[:, 2])
    assert np.median(np.hypot(*res.T)) < 0.5
    assert np.all((m.score > 0) & (m.score <= 1))


def test_search_radius_and_validity_mask() -> None:
    big = _scene(512, 2)
    shifted = np.roll(big, (40, 0), axis=(0, 1))
    # A 40 px shift is beyond a 32 px search radius: nothing survives.
    assert sift_match(big, shifted).count == 0
    assert sift_match(big, shifted, params=SiftParams(max_shift_px=50)).count > 20
    # With the whole EO tile masked out, nothing is detected.
    zero = np.zeros_like(big)
    assert sift_match(big, big, eo_weight=zero).count == 0


def test_flat_and_nan_tiles_give_no_matches() -> None:
    flat = np.full((128, 128), 0.5, np.float32)
    m = sift_match(flat, flat)
    assert m.count == 0
    assert m.affine is None
    nan = np.full((128, 128), np.nan, np.float32)
    assert sift_match(nan, _scene(128, 3)).count == 0


def test_argument_checks() -> None:
    a = np.zeros((10, 10), np.float32)
    with pytest.raises(ValueError, match="same shape"):
        sift_match(a, a[:5])
    with pytest.raises(ValueError, match="same shape"):
        sift_match(a, a, eo_weight=a[:5])
    with pytest.raises(ValueError, match="ratio"):
        SiftParams(ratio=0.0)
    with pytest.raises(ValueError, match="max_shift_px"):
        SiftParams(max_shift_px=0.0)
    with pytest.raises(ValueError, match="ransac_px"):
        SiftParams(ransac_px=0.0)
    with pytest.raises(ValueError, match="max_features"):
        SiftParams(max_features=-1)
    with pytest.raises(ValueError, match="min_weight"):
        SiftParams(min_weight=1.5)
    with pytest.raises(ValueError, match="min_inliers"):
        SiftParams(min_inliers=2)
    with pytest.raises(ValueError, match="2-D"):
        sift_match(np.zeros((10, 10, 3), np.float32), np.zeros((10, 10, 3), np.float32))


def test_tie_points_are_one_to_one() -> None:
    big = _scene(512, 2)
    m = sift_match(big, np.roll(big, (3, 2), axis=(0, 1)))
    assert m.count > 50
    assert len(np.unique(m.eo_xy, axis=0)) == m.count
    assert len(np.unique(m.ref_xy, axis=0)) == m.count


def test_low_contrast_tile_is_stretched() -> None:
    low = 0.45 + 0.03 * _scene(512, 2)
    m = sift_match(low, np.roll(low, (3, 2), axis=(0, 1)))
    assert m.count > 50
    assert m.affine is not None
    np.testing.assert_allclose(m.affine[:, 2], [2, 3], atol=0.1)


def test_shared_nodata_edge_gives_no_matches() -> None:
    # Unrelated content inside one jagged no-data footprint: the only thing the tiles share
    # is the edge, which must not produce tie points.
    footprint = _scene(512, 9) > 0.5
    for seed in range(3):
        a, b = _scene(512, 10 + seed), _scene(512, 30 + seed)
        a[~footprint] = np.nan
        b[~footprint] = np.nan
        assert sift_match(a, b).count == 0


@settings(max_examples=10, deadline=None)
@given(dy=st.integers(-20, 20), dx=st.integers(-20, 20), seed=st.integers(0, 1000))
def test_recovers_any_shift_within_radius(dy: int, dx: int, seed: int) -> None:
    big = _scene(320, seed)
    eo = big[32:288, 32:288]
    ref = big[32 - dy : 288 - dy, 32 - dx : 288 - dx]
    m = sift_match(eo, ref)
    assert m.affine is not None
    np.testing.assert_allclose(m.affine[:, 2], [dx, dy], atol=0.2)
    np.testing.assert_allclose(m.affine[:, :2], np.eye(2), atol=2e-3)


def _guided_reference(
    xa: np.ndarray, da: np.ndarray, xb: np.ndarray, db: np.ndarray, p: SiftParams
) -> list[tuple[int, int]]:
    out = []
    for i in range(len(xa)):
        near = np.flatnonzero(np.hypot(*(xb - xa[i]).T) <= p.max_shift_px)
        if len(near) < 2:
            continue
        # As the kernel does: float32 differences and squares, summed in order in float64.
        d = np.cumsum(((db[near] - da[i]) ** 2).astype(np.float64), axis=1)[:, -1]
        first, second = np.argsort(d, kind="stable")[:2]
        if d[first] < p.ratio**2 * d[second]:
            out.append((i, int(near[first])))
    return out


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.floats(5.0, 80.0))
def test_guided_match_matches_brute_force(seed: int, radius: float) -> None:
    rng = np.random.default_rng(seed)
    p = SiftParams(max_shift_px=radius)
    xa, xb = rng.uniform(0, 256, (60, 2)), rng.uniform(0, 256, (80, 2))
    da, db = (rng.random((n, 8), dtype=np.float32) for n in (60, 80))
    pa, pb, score = _guided_match(xa, da, xb, db, p)
    ref = _guided_reference(xa, da, xb, db, p)
    np.testing.assert_array_equal(pa, xa[[i for i, _ in ref]])
    np.testing.assert_array_equal(pb, xb[[j for _, j in ref]])
    assert np.all((score > 0) & (score <= 1))


def test_guided_match_needs_two_candidates() -> None:
    xa = np.array([[10.0, 10.0]])
    da = np.ones((1, 4), np.float32)
    xb = np.array([[12.0, 10.0], [200.0, 200.0]])  # the second is far outside the radius
    db = np.ones((2, 4), np.float32)
    assert len(_guided_match(xa, da, xb, db, SiftParams())[0]) == 0
