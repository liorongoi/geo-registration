from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from georeg.preprocess.radiometry import (
    RadiometryParams,
    clahe,
    harmonise,
    luminance,
    match_histogram,
    percentile_stretch,
)

RNG = np.random.default_rng(0)


def test_luminance_weights_and_shape() -> None:
    rgb = np.stack([np.full((2, 2), v, np.uint8) for v in (100, 200, 50)])
    lum = luminance(rgb, RadiometryParams(rgb_weights=(1.0, 1.0, 0.0)))
    assert lum.dtype == np.float32
    np.testing.assert_allclose(lum, 150.0)
    with pytest.raises(ValueError, match="shape"):
        luminance(rgb[:2])


def test_percentile_stretch_uses_only_valid_pixels() -> None:
    img = np.linspace(0.0, 1000.0, 10_000, dtype=np.float32).reshape(100, 100)
    out = percentile_stretch(img)
    assert out.min() == 0.0
    assert out.max() == 1.0
    np.testing.assert_allclose(np.percentile(out, [2, 50, 98]), [0.0, 0.5, 1.0], atol=1e-3)
    # A bright cloud with weight 0 does not change the stretch of the rest.
    cloudy = img.copy()
    cloudy[:20] = 60_000.0
    weight = np.ones_like(img)
    weight[:20] = 0.0
    a = percentile_stretch(cloudy, weight)[20:]
    b = percentile_stretch(img[20:])
    np.testing.assert_allclose(a, b, atol=1e-3)
    assert a.max() == pytest.approx(1.0)


def test_percentile_stretch_degenerate() -> None:
    img = np.full((4, 4), 7.0, np.float32)
    img[0, 0] = np.nan
    out = percentile_stretch(img)
    assert np.isnan(out[0, 0])
    np.testing.assert_array_equal(out.ravel()[1:], 0.0)
    none = percentile_stretch(img, np.zeros_like(img))
    assert np.isnan(none[0, 0])
    np.testing.assert_array_equal(none.ravel()[1:], 0.0)
    with pytest.raises(ValueError, match="same shape"):
        percentile_stretch(img, np.ones((2, 2), np.float32))


def test_match_histogram_matches_distribution() -> None:
    src = RNG.uniform(0, 1, (200, 200)).astype(np.float32)
    ref = RNG.normal(0.5, 0.1, (150, 150)).astype(np.float32)
    out = match_histogram(src, ref)
    q = [5, 25, 50, 75, 95]
    np.testing.assert_allclose(np.percentile(out, q), np.percentile(ref, q), atol=5e-3)
    # Order is preserved.
    i = np.argsort(src.ravel())
    assert np.all(np.diff(out.ravel()[i]) >= -1e-6)


def test_match_histogram_nan_and_empty() -> None:
    src = RNG.uniform(0, 1, (20, 20)).astype(np.float32)
    src[0, 0] = np.nan
    ref = np.full((20, 20), 0.3, np.float32)
    out = match_histogram(src, ref)
    assert np.isnan(out[0, 0])
    np.testing.assert_allclose(out.ravel()[1:], 0.3)
    # Nothing valid in the reference: the source comes back unchanged.
    same = match_histogram(src, ref, ref_weight=np.zeros_like(ref))
    np.testing.assert_array_equal(same, src)
    # A flat source maps to one reference level.
    flat = match_histogram(np.full((5, 5), 0.2, np.float32), src[1:])
    assert np.unique(flat).size == 1


def test_clahe_single_tile_without_clip_is_equalisation() -> None:
    img = RNG.beta(2, 5, (256, 256)).astype(np.float32)
    p = RadiometryParams(clahe_tiles=1, clahe_clip=1e9)
    out = clahe(img, p)
    # Equalised: close to uniform.
    np.testing.assert_allclose(np.percentile(out, [10, 50, 90]), [0.1, 0.5, 0.9], atol=0.01)
    i = np.argsort(img.ravel())
    assert np.all(np.diff(out.ravel()[i]) >= -1e-6)


def test_clahe_clip_limits_contrast_gain() -> None:
    img = (0.5 + 0.01 * RNG.standard_normal((128, 128))).astype(np.float32)
    strong = clahe(img, RadiometryParams(clahe_clip=1e9))
    mild = clahe(img, RadiometryParams(clahe_clip=1.5))
    assert mild.std() < strong.std()


@settings(max_examples=25, deadline=None)
@given(st.integers(1, 40), st.integers(1, 40), st.integers(1, 9), st.floats(0.5, 10.0))
def test_clahe_output_range_and_nan(h: int, w: int, tiles: int, clip: float) -> None:
    img = np.random.default_rng(h * 41 + w).uniform(0, 1, (h, w)).astype(np.float32)
    img[0, 0] = np.nan
    out = clahe(img, RadiometryParams(clahe_tiles=tiles, clahe_clip=clip))
    assert out.shape == img.shape
    assert np.isnan(out[0, 0])
    rest = out.ravel()[1:]
    assert np.all((rest >= 0.0) & (rest <= 1.0 + 1e-6))


def test_clahe_all_nan_region_and_bad_params() -> None:
    img = np.full((16, 16), np.nan, np.float32)
    img[8:, 8:] = 0.25
    out = clahe(img, RadiometryParams(clahe_tiles=2))
    assert np.isnan(out[:8, :8]).all()
    assert np.isfinite(out[8:, 8:]).all()
    with pytest.raises(ValueError, match="required"):
        clahe(img, RadiometryParams(clahe_tiles=0))


def test_harmonise_brings_tiles_together() -> None:
    # The same scene: EO as 12-bit pan with a gamma, the orthophoto as 8-bit RGB.
    scene = RNG.uniform(0, 1, (128, 128)).astype(np.float32)
    eo = (4095 * scene**1.8).astype(np.float32)
    rgb = np.stack([(255 * scene).astype(np.uint8)] * 3)
    e, o = harmonise(eo, rgb)
    assert e.dtype == o.dtype == np.float32
    assert np.corrcoef(e.ravel(), o.ravel())[0, 1] > 0.98
    assert abs(float(np.median(e)) - float(np.median(o))) < 0.02
    # One-band orthophoto works too.
    e1, _ = harmonise(eo, rgb[0].astype(np.float32))
    np.testing.assert_allclose(e1, e, atol=1e-6)


def test_percentile_stretch_finds_thin_valid_area() -> None:
    # A one-pixel-wide valid column that the regular subsample steps over.
    img = np.random.default_rng(3).uniform(0, 1000, (2048, 2048)).astype(np.float32)
    weight = np.zeros_like(img)
    weight[:, 5] = 1.0
    out = percentile_stretch(img, weight)
    assert out[:, 5].max() == 1.0


def test_bad_params_are_rejected() -> None:
    img = np.ones((4, 4), np.float32)
    with pytest.raises(ValueError, match="low_pct"):
        percentile_stretch(img, params=RadiometryParams(low_pct=98.0, high_pct=2.0))
    with pytest.raises(ValueError, match="rgb_weights"):
        luminance(np.ones((3, 2, 2)), RadiometryParams(rgb_weights=(0.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="2-D"):
        clahe(np.ones((0, 4), np.float32))
    with pytest.raises(ValueError, match="same grid"):
        harmonise(img, np.ones((5, 5), np.float32))


def test_match_histogram_heavy_tail_and_flat_run() -> None:
    src = RNG.uniform(0, 1, (200, 200)).astype(np.float32)
    src[0, 0] = 1e6  # one outlier must not collapse the rest of the map
    ref = RNG.normal(0.5, 0.1, (200, 200)).astype(np.float32)
    out = match_histogram(src, ref)
    q = [5, 50, 95]
    np.testing.assert_allclose(np.percentile(out, q), np.percentile(ref, q), atol=5e-3)
    # Half the source is one value: it maps to the middle of the lower half of ref.
    flat = np.zeros((100, 100), np.float32)
    flat[:, 50:] = np.linspace(0, 1, 5000).reshape(100, 50)
    lin = np.linspace(0, 1, 10_000, dtype=np.float32).reshape(100, 100)
    assert match_histogram(flat, lin)[0, 0] == pytest.approx(0.25, abs=0.01)


def test_clahe_no_empty_tiles_on_ragged_sizes() -> None:
    # 8 tiles over 10 rows: 2-row tiles, so only 5 hold rows. With a constant image every
    # table agrees, so the output must be uniform (no blend with an empty tile's identity).
    img = np.full((10, 10), 0.3, np.float32)
    out = clahe(img, RadiometryParams(clahe_tiles=8))
    assert np.ptp(out) == 0.0
