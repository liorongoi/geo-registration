"""Joint bias adjustment of a block of images (georeg.geometry.block)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from georeg.geometry.bias import AdjustedRpc, BiasOrder, RpcBias, fit_bias
from georeg.geometry.block import BlockFit, BlockImage, Control, Ties, adjust_block
from georeg.geometry.synthetic import block_observations, ground_points, synthetic_block

BLOCK = synthetic_block(4, seed=1)
NOISE_PX = 0.1


def _control(images: list[int], n: int = 60) -> Control:
    return block_observations(BLOCK, images, per_image=n, noise_px=NOISE_PX, seed=2)[0]


def _ties() -> tuple[Ties, np.ndarray]:
    _, ties, truth = block_observations(BLOCK, [], noise_px=NOISE_PX, seed=3)
    return ties, truth


def _error_px(i: int, bias: RpcBias, n: int = 400) -> float:
    """Largest image distance between the corrected vendor model and the true one."""
    adj = AdjustedRpc(BLOCK.vendor[i], bias)
    lon, lat, h = ground_points(BLOCK.true[i], n, seed=99)
    l1, s1 = adj.ground_to_image(lon, lat, h)
    l0, s0 = BLOCK.true[i].ground_to_image(lon, lat, h)
    return float(np.hypot(l1 - l0, s1 - s0).max())


def _images(prior_px: float | None = None, order: BiasOrder = BiasOrder.AFFINE) -> list[BlockImage]:
    return [BlockImage(m, order, prior_px) for m in BLOCK.vendor]


def test_the_vendor_models_are_off() -> None:
    assert min(_error_px(i, RpcBias()) for i in range(4)) > 1.0


def test_control_alone_corrects_every_image() -> None:
    """Control on every image and no ties: each bias is its own fit (the property test
    below), and corrects the image to the noise."""
    fit = adjust_block(_images(), _control([0, 1, 2, 3]))
    assert max(_error_px(i, fit.biases[i]) for i in range(4)) < 0.2
    assert fit.rmse_px == pytest.approx(NOISE_PX, rel=0.3)


def test_ties_carry_the_control_to_images_without_any() -> None:
    """Control on the end images only: the ties correct the two between them."""
    ties, truth = _ties()
    fit = adjust_block(_images(prior_px=10.0), _control([0, 3]), ties)
    assert fit.iterations < 20
    for i in range(4):
        assert _error_px(i, fit.biases[i]) < 0.25, i
    assert np.nanmax(fit.rmse_px) < 2 * NOISE_PX
    # The tie points end on the ground: within a metre across, a few metres in height.
    err = fit.ground - truth
    across = np.hypot(err[:, 0] * 111_320 * np.cos(np.radians(31.77)), err[:, 1] * 111_320)
    assert np.median(across) < 0.5


def test_without_control_the_images_agree_with_each_other() -> None:
    """Pipeline A alone: no orthophoto. The vendor priors hold the block; the ties make
    the images agree, so their tie residuals fall to the noise."""
    ties, _ = _ties()
    vendor = adjust_block(_images(prior_px=1e-6), None, ties)  # the vendor RPCs as they are
    fit = adjust_block(_images(prior_px=10.0), None, ties)
    assert np.sqrt(np.mean(vendor.tie_residuals**2)) > 1.0
    assert np.sqrt(np.mean(fit.tie_residuals**2)) < 2 * NOISE_PX


def test_outlying_ties_are_down_weighted() -> None:
    t, _ = _ties()
    bad = np.zeros(t.line.size, dtype=bool)
    bad[::17] = True
    line = np.where(bad, t.line + 25.0, t.line)
    ties = dataclasses.replace(t, line=line)
    fit = adjust_block(_images(prior_px=10.0), _control([0, 3]), ties)
    for i in range(4):
        assert _error_px(i, fit.biases[i]) < 0.25, i
    assert fit.tie_weights[bad].max() == 0.0  # rejected


def test_shift_only_images_keep_no_drift() -> None:
    fit = adjust_block(_images(prior_px=10.0, order=BiasOrder.SHIFT), _control([0]), _ties()[0])
    assert all(b.line[1:] == (0.0, 0.0) and b.samp[1:] == (0.0, 0.0) for b in fit.biases)


def test_an_image_with_nothing_to_fix_it_is_refused() -> None:
    with pytest.raises(ValueError, match=r"images \[1, 2, 3\] have no control"):
        adjust_block(_images(), _control([0]))
    with pytest.raises(ValueError, match="no control, no prior"):
        adjust_block(_images(), None, _ties()[0])


def test_inputs_are_checked() -> None:
    c = _control([0])
    t, _ = _ties()
    with pytest.raises(ValueError, match="at least one image"):
        adjust_block([])
    with pytest.raises(ValueError, match="prior_px"):
        adjust_block([BlockImage(BLOCK.vendor[0], prior_px=0.0)], c)
    with pytest.raises(ValueError, match="image index"):
        adjust_block(_images()[:1], _control([0, 1]))
    with pytest.raises(ValueError, match="weights"):
        adjust_block(_images(10.0), dataclasses.replace(c, weight=-c.weight))
    one = dataclasses.replace(t, point=t.point[:1], image=t.image[:1], line=t.line[:1],
                              samp=t.samp[:1], weight=t.weight[:1])  # fmt: skip
    with pytest.raises(ValueError, match="at least two images"):
        adjust_block(_images(10.0), None, one)
    same = dataclasses.replace(t, image=t.image.min() + 0 * t.image)  # both sightings in one
    with pytest.raises(ValueError, match="at least two images"):
        adjust_block(_images(10.0), None, same)
    nan = c.line.copy()
    nan[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        adjust_block(_images(10.0), dataclasses.replace(c, line=nan))
    with pytest.raises(ValueError, match="entries"):
        adjust_block(_images(10.0), dataclasses.replace(c, lat=c.lat[:-1]))
    with pytest.raises(ValueError, match=r"images \[1, 2, 3\] have no control"):
        adjust_block(_images(), c, dataclasses.replace(t, weight=0 * t.weight))
    with pytest.raises(ValueError, match="point index"):
        adjust_block(_images(10.0), None, dataclasses.replace(t, point=t.point + 10_000))
    with pytest.raises(ValueError, match="height_sigma_m"):
        adjust_block(_images(10.0), None, dataclasses.replace(t, height_sigma_m=0 * t.lon))
    with pytest.raises(ValueError, match="huber_px"):
        adjust_block(_images(10.0), c, huber_px=0.0)
    with pytest.raises(ValueError, match="too few points"):
        adjust_block(_images()[:1], _control([0], n=2))


def test_an_image_held_by_its_prior_alone_keeps_the_vendor_model() -> None:
    """An image with a prior and no points stays as delivered, with no residual RMS."""
    fit = adjust_block(_images(prior_px=10.0), _control([0]), iterations=3)
    assert fit.biases[1] == RpcBias()
    assert np.isnan(fit.rmse_px[1:]).all()
    assert fit.ground.shape == (0, 3)
    assert fit.tie_residuals.shape == (0, 2)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 2**16), images=st.integers(1, 4))
def test_control_on_every_image_is_the_per_image_fit(seed: int, images: int) -> None:
    """Without ties, every image's bias is its own fit_bias, for any block."""
    block = synthetic_block(images, seed=seed)
    c = block_observations(block, list(range(images)), per_image=20, seed=seed)[0]
    fit = adjust_block([BlockImage(m) for m in block.vendor], c)
    assert fit.converged
    for i in range(images):
        k = c.image == i
        own = fit_bias(block.vendor[i], c.lon[k], c.lat[k], c.height[k], c.line[k], c.samp[k])
        np.testing.assert_allclose(fit.biases[i].line, own.bias.line, atol=1e-6)
        np.testing.assert_allclose(fit.biases[i].samp, own.bias.samp, atol=1e-6)


def test_a_solve_that_runs_out_of_iterations_says_so() -> None:
    fit = adjust_block(_images(prior_px=10.0), _control([0, 3]), _ties()[0], iterations=2)
    assert not fit.converged
    assert fit.iterations == 2


def _shifts(fit: BlockFit) -> np.ndarray:
    return np.array([[b.line[0], b.samp[0]] for b in fit.biases])


def _split_ties(ties: Ties, groups: list[set[int]]) -> Ties:
    """``ties`` without the points that join two of ``groups``."""
    keep = np.array([any(set(ties.image[ties.point == k].tolist()) <= g for g in groups)
                     for k in range(ties.lon.size)])  # fmt: skip
    new = np.cumsum(keep) - 1
    seen = keep[ties.point]
    return Ties(new[ties.point[seen]], ties.image[seen], ties.line[seen], ties.samp[seen],
                ties.weight[seen], ties.lon[keep], ties.lat[keep], ties.height[keep],
                ties.height_sigma_m[keep])  # fmt: skip


@pytest.mark.parametrize(
    ("priors", "groups", "control"),
    [
        ((2.0,) * 4, [{0, 1, 2, 3}], None),
        ((500.0,) * 4, [{0, 1, 2, 3}], None),
        ((2.0, 2.0, 20.0, 20.0), [{0, 1, 2, 3}], None),
        ((None, 5.0, 5.0, 5.0), [{0, 1, 2, 3}], None),  # an image with no stated accuracy
        ((5.0,) * 4, [{0, 1}, {2, 3}], None),  # two strips with no tie between them
        ((5.0,) * 4, [{0, 1, 2, 3}], 0.0),  # control that counts for nothing
    ],
)
def test_a_block_with_no_control_keeps_the_vendors_mean_position(
    priors: tuple[float | None, ...], groups: list[set[int]], control: float | None
) -> None:
    """No orthophoto: the ties fix the images against each other, not the block on the
    ground. Each tied group's prior-weighted mean stays where the vendor put it, however
    weak the prior (it drifted 4 km on La Crau without this), and the images' differences
    within it are the true ones."""
    ties = _split_ties(_ties()[0], groups)
    base = _control([0])
    c = None if control is None else dataclasses.replace(base, weight=base.weight * control)
    images = [BlockImage(m, BiasOrder.AFFINE, p) for m, p in zip(BLOCK.vendor, priors, strict=True)]
    rel = adjust_block(images, c, ties)
    r, a = _shifts(rel), _shifts(adjust_block(_images(), _control([0, 1, 2, 3])))
    assert rel.converged
    for g in groups:
        k = sorted(g)
        w = np.array([0.0 if priors[i] is None else priors[i] ** -2 for i in k])  # type: ignore[operator]
        mean = np.average(r[k], axis=0, weights=w)
        np.testing.assert_allclose(mean, 0.0, atol=1e-6)
        if len(set(w[w > 0])) == 1:  # uneven priors pull the better-known images harder
            np.testing.assert_allclose(r[k] - mean, a[k] - np.average(a[k], axis=0, weights=w),
                                       atol=0.5)  # fmt: skip
    assert np.nanmax(rel.rmse_px) < NOISE_PX
