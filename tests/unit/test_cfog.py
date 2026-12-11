from __future__ import annotations

import numpy as np
import pytest
import torch

from georeg.geometry.synthetic import fourier_shift, shifted_pair, texture
from georeg.matching import cfog
from georeg.matching.cfog import CfogParams, cfog_match, descriptor
from georeg.matching.cpu_route import CpuRouteParams, match_tile_cfog


def test_descriptor_ignores_contrast_sign_and_gain() -> None:
    img = torch.as_tensor(texture((128, 128), seed=1))
    valid = torch.ones_like(img, dtype=torch.bool)
    d = descriptor(img, valid, CfogParams())
    assert d.shape == (9, 128, 128)
    torch.testing.assert_close(descriptor(1 - 3 * img, valid, CfogParams()), d, atol=1e-4, rtol=0)
    norm = torch.sqrt((d * d).sum(0))
    assert float(norm[4:-4, 4:-4].min()) == pytest.approx(1.0, abs=1e-3)


def test_descriptor_has_no_edge_at_no_data() -> None:
    img = torch.as_tensor(texture((64, 64), seed=2))
    valid = torch.ones_like(img, dtype=torch.bool)
    valid[:, 32:] = False
    img[:, 32:] = 50.0  # a no-data fill far from the data must not make a gradient
    d = descriptor(img, valid, CfogParams())
    assert float(d[:, :, 32:].abs().max()) == 0.0
    # Next to the edge the channels are those of the data alone: the same as a tile
    # whose right half is a mirror of the left (no step at the edge either way).
    mirror = img.clone()
    mirror[:, 32:] = img[:, :32].flip(1)
    ref = descriptor(mirror, torch.ones_like(valid), CfogParams())
    gap = (d[:, 4:-4, 26:30] - ref[:, 4:-4, 26:30]).abs().max()
    assert float(gap) < 0.25


@pytest.mark.parametrize(("dx", "dy"), [(3.0, -3.0), (3.3, -2.7), (-5.5, 1.25)])
def test_sub_pixel_shift_across_reversed_contrast(dx: float, dy: float) -> None:
    ref = texture((512, 512), seed=3)
    eo = fourier_shift(ref, -dx, -dy)
    eo[:, 256:] = 1 - eo[:, 256:]  # the right half has its contrast reversed
    m = cfog_match(eo, ref)
    assert m.count > 50
    err = (m.ref_xy - m.eo_xy) - [dx, dy]
    assert np.abs(np.median(err, axis=0)).max() < 0.05
    assert m.score.min() >= CfogParams().min_score


def test_prior_narrows_the_search() -> None:
    eo, ref = shifted_pair(384, 40, -30, seed=5)
    assert cfog_match(eo, ref).count == 0  # 40 px is beyond the blind search
    m = cfog_match(eo, ref, prior=(39.4, -30.6))
    assert m.count > 10
    assert np.median(m.ref_xy - m.eo_xy, axis=0) == pytest.approx([40, -30], abs=0.05)


def test_flat_unrelated_and_masked_tiles_give_nothing() -> None:
    ref = texture((256, 256), seed=6)
    assert cfog_match(np.full_like(ref, 0.5), ref).count == 0
    assert cfog_match(texture((256, 256), seed=7), ref).count == 0
    eo = ref.copy()
    weight = np.zeros_like(ref)
    assert cfog_match(eo, ref, weight, None).count == 0  # no valid template
    nan = np.full_like(ref, np.nan)
    assert cfog_match(nan, ref).count == 0
    assert cfog_match(ref[:40, :40], ref[:40, :40]).count == 0  # too small for a template
    with pytest.raises(ValueError, match="same shape"):
        cfog_match(ref, ref[:100])


def test_cpu_route_searches_around_the_prealignment() -> None:
    eo, ref = shifted_pair(512, 45, 20, seed=8)
    r = match_tile_cfog(eo, ref)
    assert r.used_offset
    assert r.matches.count > 20
    assert np.median(r.matches.ref_xy - r.matches.eo_xy, axis=0) == pytest.approx(
        [45, 20], abs=0.05
    )
    # No trusted offset: the blind search around zero still finds a small shift.
    blind = match_tile_cfog(*shifted_pair(512, 6, -4, seed=9), params=CpuRouteParams(min_peak=1.0))
    assert not blind.used_offset
    assert blind.matches.count > 20
    with pytest.raises(ValueError, match="same shape"):
        match_tile_cfog(eo, ref[:10])


@pytest.mark.parametrize(
    "bad",
    [
        {"n_orient": 1},
        {"sigma": -1.0},
        {"template_px": 4},
        {"spacing_px": 0},
        {"search_px": 40},
        {"min_score": 2.0},
        {"min_score": 0.0},
        {"min_weight": 2.0},
        {"ratio": 0.0},
        {"unique_px": 0},
        {"min_valid": 1.5},
        {"ransac_px": 0.0},
        {"min_inliers": 2},
    ],
)
def test_params_are_checked(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must"):
        CfogParams(**bad)  # type: ignore[arg-type]


def test_blurred_imagery_with_broad_peaks_still_matches() -> None:
    """A soft EO tile (as a 2010 panchromatic scene against a sharp orthophoto) gives broad
    correlation peaks; their shoulders are not rivals in the uniqueness test."""
    import cv2  # noqa: PLC0415

    ref = texture((512, 512), seed=11)
    eo = cv2.GaussianBlur(fourier_shift(ref, -2.4, 1.6), (0, 0), 2.5)
    m = cfog_match(eo, ref)
    assert m.count > 40
    assert np.abs(np.median((m.ref_xy - m.eo_xy) - [2.4, -1.6], axis=0)).max() < 0.1


def test_without_smoothing() -> None:
    eo, ref = shifted_pair(256, 3, -2, seed=12)
    m = cfog_match(eo, ref, params=CfogParams(sigma=0.0))
    assert np.median(m.ref_xy - m.eo_xy, axis=0) == pytest.approx([3, -2], abs=0.05)


def test_cpu_and_device_blur_agree() -> None:
    """The OpenCV blur used on the CPU and the convolutions used on a GPU are one filter."""
    ch = torch.rand(3, 40, 50)
    torch.testing.assert_close(
        cfog._blur(ch, 0.8, opencv=True), cfog._blur(ch, 0.8, opencv=False), atol=1e-5, rtol=0
    )


def test_refine_moves_matches_to_the_sub_pixel_peak() -> None:
    eo = texture((256, 256), seed=4)
    ref = fourier_shift(eo, -5.3, 2.4)
    tiles = cfog.describe(eo, ref)
    g = torch.arange(40.0, 216.0, 16.0)
    pa = torch.cartesian_prod(g, g) + 0.3  # (x, y), not on the pixel grid
    pb = pa + torch.tensor([-5.0, 3.0])  # a pixel-level guess
    pb[0] += 6.0  # off by more than the radius: dropped
    ra, rb, score = cfog.refine(tiles, pa, pb)
    assert ra.shape[0] == pa.shape[0] - 1
    assert ((ra - pa[1:]).abs() <= 0.5).all()
    d = (rb - ra).numpy()
    assert np.median(d, axis=0) == pytest.approx([-5.3, 2.4], abs=0.05)
    assert ((score >= CfogParams().min_score) & (score <= 1.0)).all()


def test_refine_drops_matches_near_edges_or_no_data() -> None:
    eo = texture((128, 128), seed=5)
    valid = np.ones_like(eo)
    valid[:, 64:] = 0.0
    tiles = cfog.describe(eo, eo, None, valid)
    pa = torch.tensor([[3.0, 60.0], [40.0, 60.0], [100.0, 60.0], [40.0, 126.0]])
    ra, rb, _ = cfog.refine(tiles, pa, pa.clone())
    torch.testing.assert_close(ra, torch.tensor([[39.5, 59.5]]))  # at its template centre
    torch.testing.assert_close(rb, ra, atol=0.02, rtol=0)
    none = cfog.refine(tiles, pa[:1], pa[:1])
    assert [x.shape[0] for x in none] == [0, 0, 0]
