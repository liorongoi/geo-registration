from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from georeg.preprocess.masks import (
    MaskParams,
    cloud_weight,
    dilate,
    nodata_weight,
    shadow_weight,
    side_peak_ratio,
    texture_strength,
    validity,
    water_weight,
)


def _dilate_reference(mask: np.ndarray, r: int) -> np.ndarray:
    out = np.zeros_like(mask)
    for i, j in zip(*np.nonzero(mask), strict=True):
        out[max(i - r, 0) : i + r + 1, max(j - r, 0) : j + r + 1] = True
    return out


@settings(max_examples=40, deadline=None)
@given(arrays(bool, st.tuples(st.integers(1, 12), st.integers(1, 12))), st.integers(0, 5))
def test_dilate_matches_reference(mask: np.ndarray, r: int) -> None:
    np.testing.assert_array_equal(dilate(mask, r), _dilate_reference(mask, r))


def test_dilate_rejects_negative_radius() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        dilate(np.zeros((2, 2), bool), -1)


def test_nodata_weight() -> None:
    img = np.array([[1.0, np.nan, 0.0], [4095.0, 5.0, np.inf]], np.float32)
    np.testing.assert_array_equal(
        nodata_weight(img, nodata=0.0, saturation=4095.0), [[1, 0, 0], [0, 1, 0]]
    )
    np.testing.assert_array_equal(nodata_weight(img), [[1, 0, 1], [1, 1, 0]])
    # A float64 nodata value that is not exactly representable in float32 still matches.
    low = np.array([[-3.4e38, 1.0]], np.float32)
    np.testing.assert_array_equal(nodata_weight(low, nodata=-3.4e38), [[0, 1]])


def test_cloud_weight_buffers() -> None:
    cloud = np.zeros((9, 9), bool)
    cloud[4, 4] = True
    w = cloud_weight(cloud, MaskParams(cloud_buffer_px=2))
    assert w.dtype == np.float32
    assert w[2:7, 2:7].max() == 0.0
    assert w.sum() == 81 - 25


def test_water_weight() -> None:
    green = np.array([[100.0, 100.0, 0.0]], np.float32)
    nir = np.array([[20.0, 300.0, 0.0]], np.float32)
    np.testing.assert_array_equal(water_weight(green, nir), [[0.0, 1.0, 1.0]])
    assert water_weight(green, nir, MaskParams(ndwi_water=0.9)).all()
    with pytest.raises(ValueError, match="same shape"):
        water_weight(green, nir[:, :2])


def test_shadow_weight() -> None:
    lum = np.full((20, 20), 1000.0, np.float32)
    lum[:, 10:] = 100.0  # right half in shadow
    valid = np.ones(lum.shape, bool)
    w = shadow_weight(lum, valid, MaskParams(shadow_fraction=0.4, shadow_edge_px=2))
    p = MaskParams()
    # The median is 550 here, so the threshold is 220: the right half is dark.
    np.testing.assert_array_equal(w[:, :8], 1.0)
    np.testing.assert_array_equal(w[:, 8:12], 0.0)  # boundary band, both sides
    np.testing.assert_array_equal(w[:, 12:], np.float32(p.shadow_weight))


def test_shadow_weight_ignores_invalid() -> None:
    lum = np.full((6, 6), 1000.0, np.float32)
    valid = np.ones(lum.shape, bool)
    valid[:, :3] = False
    lum[:, :3] = 0.0  # no-data, not shadow
    w = shadow_weight(lum, valid)
    np.testing.assert_array_equal(w[:, 3 + MaskParams().shadow_edge_px :], 1.0)
    np.testing.assert_array_equal(shadow_weight(lum, np.zeros_like(valid)), 1.0)
    # A float weight works as a validity mask; a mismatched shape is rejected.
    np.testing.assert_array_equal(shadow_weight(lum, valid.astype(np.float32)), w)
    with pytest.raises(ValueError, match="same shape"):
        shadow_weight(lum, valid[:3])


def test_validity_is_the_product() -> None:
    a = np.array([[1.0, 0.5]], np.float32)
    b = np.array([[0.3, 0.0]], np.float32)
    np.testing.assert_allclose(validity(a, b), [[0.3, 0.0]])
    assert validity(a) is not a
    with pytest.raises(ValueError, match="at least one"):
        validity()


def test_texture_strength() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 10.0, (64, 64)).astype(np.float32)
    flat = np.full((64, 64), 7.0, np.float32)
    stripes = np.tile(np.sin(np.arange(64) / 3.0) * 100.0, (64, 1)).astype(np.float32)
    assert 30.0 < texture_strength(noise) < 60.0  # central differences: variance sigma²/2
    assert texture_strength(flat) == 0.0
    # Stripes fix only one axis: the smaller eigenvalue is ~0.
    assert texture_strength(stripes) < 1e-3 * texture_strength(stripes.T + noise)
    # Zero weight everywhere, or on the noisy half only.
    assert texture_strength(noise, np.zeros_like(noise)) == 0.0
    half = noise.copy()
    half[:, 32:] = 7.0
    weight = np.zeros_like(noise)
    weight[:, 34:] = 1.0
    assert texture_strength(half, weight) == 0.0
    with pytest.raises(ValueError, match="same shape"):
        texture_strength(noise, weight[:10])
    # No-data filled with 0 next to a flat valid area adds no texture.
    corner = np.full((64, 64), 800.0, np.float32)
    corner[:32] = 0.0
    corner[:, :32] = 0.0
    valid = (corner > 0).astype(np.float32)
    assert texture_strength(corner, valid) == 0.0
    # NaN pixels are skipped.
    nan = noise.copy()
    nan[10, 10] = np.nan
    assert 30.0 < texture_strength(nan) < 60.0


def test_side_peak_ratio() -> None:
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 1.0, (64, 64))
    yy, xx = np.mgrid[:64, :64]
    grid = np.sin(2 * np.pi * xx / 8) + np.sin(2 * np.pi * yy / 8)  # an orchard
    assert side_peak_ratio(noise) < 0.3
    assert side_peak_ratio(grid) > 0.9
    nan = grid.copy()
    nan[:4] = np.nan
    assert side_peak_ratio(nan) > 0.8
    assert side_peak_ratio(np.full((8, 8), np.nan)) == 0.0
    assert side_peak_ratio(np.ones((8, 8))) == 0.0
    # Smooth, non-repeating imagery: the main peak's slow fall-off is not a side peak.
    ramp = np.tile(np.arange(64, dtype=np.float32), (64, 1))
    assert side_peak_ratio(ramp + ramp.T) < 0.3
    # Flipped (negative-stride) and read-only arrays are accepted.
    assert side_peak_ratio(grid[::-1]) > 0.9
    ro = grid.copy()
    ro.flags.writeable = False
    assert side_peak_ratio(ro) > 0.9
    with pytest.raises(ValueError, match="non-negative"):
        side_peak_ratio(grid, exclude_px=-1)
