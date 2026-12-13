from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from georeg.geometry.bias import AdjustedRpc, BiasOrder, RpcBias, fit_bias, fold_bias
from georeg.geometry.rpc import RpcModel
from georeg.geometry.synthetic import ground_points, scene_model

MODEL = scene_model()
TRUE = RpcBias(line=(12.5, -3.0, 1.5), samp=(-7.25, 0.8, -2.0))


def _observed(n: int, bias: RpcBias = TRUE, noise: float = 0.0, seed: int = 1):  # type: ignore[no-untyped-def]
    lon, lat, h = ground_points(MODEL, n, seed)
    line, samp = AdjustedRpc(MODEL, bias).ground_to_image(lon, lat, h)
    rng = np.random.default_rng(seed)
    return lon, lat, h, line + rng.normal(0, noise, n), samp + rng.normal(0, noise, n)


def test_recovers_affine_bias_exactly() -> None:
    fit = fit_bias(MODEL, *_observed(50))
    np.testing.assert_allclose(fit.bias.line, TRUE.line, atol=1e-6)
    np.testing.assert_allclose(fit.bias.samp, TRUE.samp, atol=1e-6)
    assert fit.rmse_px < 1e-6


def test_noise_and_outliers() -> None:
    lon, lat, h, line, samp = _observed(400, noise=0.3, seed=2)
    line[:20] += 40.0  # 5% gross outliers
    fit = fit_bias(MODEL, lon, lat, h, line, samp)
    np.testing.assert_allclose(fit.bias.line, TRUE.line, atol=0.1)
    np.testing.assert_allclose(fit.bias.samp, TRUE.samp, atol=0.1)
    assert fit.weights[:20].max() < 0.05  # outliers down-weighted
    assert 0.2 < fit.rmse_px < 0.5
    plain = fit_bias(MODEL, lon, lat, h, line, samp, huber_px=1e9, iterations=1)
    assert abs(plain.bias.line[0] - TRUE.line[0]) > 1.0  # least squares alone is pulled


def test_shift_order_and_weights() -> None:
    shift = RpcBias(line=(4.0, 0.0, 0.0), samp=(-2.0, 0.0, 0.0))
    lon, lat, h, line, samp = _observed(10, shift)
    fit = fit_bias(MODEL, lon, lat, h, line, samp, order="shift")
    assert fit.bias.line == pytest.approx((4.0, 0.0, 0.0), abs=1e-9)
    assert fit.bias.samp == pytest.approx((-2.0, 0.0, 0.0), abs=1e-9)
    line[0] += 100.0
    w = np.ones(10)
    w[0] = 0.0  # a zero weight leaves the point out
    fit = fit_bias(MODEL, lon, lat, h, line, samp, order=BiasOrder.SHIFT, weights=w)
    assert fit.bias.line[0] == pytest.approx(4.0, abs=1e-9)
    assert np.isnan(fit.residuals[0]).all()


def test_adjusted_inverse_round_trips() -> None:
    adj = AdjustedRpc(MODEL, TRUE)
    lon, lat, h = ground_points(MODEL, 200, seed=5)
    line, samp = adj.ground_to_image(lon, lat, h)
    back = adj.image_to_ground(line, samp, h)
    assert back.converged.all()
    np.testing.assert_allclose(back.lon, lon, atol=1e-9)
    np.testing.assert_allclose(back.lat, lat, atol=1e-9)
    # Shapes broadcast as in RpcModel.
    one = adj.image_to_ground(line[:1].reshape(1, 1), samp[:1].reshape(1, 1), h[0])
    assert one.lon.shape == (1, 1)


def test_argument_checks() -> None:
    lon, lat, h, line, samp = _observed(3)
    with pytest.raises(ValueError, match="at least 4"):
        fit_bias(MODEL, lon, lat, h, line, samp)
    with pytest.raises(ValueError, match="huber_px"):
        fit_bias(MODEL, lon, lat, h, line, samp, huber_px=0.0)
    with pytest.raises(ValueError, match="weights"):
        fit_bias(MODEL, lon, lat, h, line, samp, order="shift", weights=[1.0, -1.0, 1.0])
    with pytest.raises(ValueError, match="'cubic'"):
        fit_bias(MODEL, lon, lat, h, line, samp, order="cubic")


def test_degenerate_layout_and_edge_cases() -> None:
    lon, lat, h, line, samp = _observed(20)
    n = 5  # one ground point repeated: the drift terms are undetermined
    rep = [np.full(n, a[0]) for a in (lon, lat, h, line, samp)]
    with pytest.raises(ValueError, match="degenerate"):
        fit_bias(MODEL, *rep)
    # No point within three Huber thresholds: the RMS is undefined, not zero.
    noisy = line + np.random.default_rng(0).normal(0, 1.0, 20)
    assert np.isnan(fit_bias(MODEL, lon, lat, h, noisy, samp, huber_px=1e-9).rmse_px)
    # Weights broadcast and flatten like the coordinates.
    grid = [a.reshape(4, 5) for a in (lon, lat, h, line, samp)]
    fit = fit_bias(MODEL, *grid, weights=np.ones((4, 5)))
    assert fit.weights.shape == (20,)
    assert type(fit.bias.line[0]) is float


@settings(max_examples=40, deadline=None)
@given(
    coef=st.lists(st.floats(-20, 20), min_size=6, max_size=6),
    seed=st.integers(0, 2**16),
)
def test_recovers_any_affine_bias(coef: list[float], seed: int) -> None:
    bias = RpcBias(line=(coef[0], coef[1], coef[2]), samp=(coef[3], coef[4], coef[5]))
    fit = fit_bias(MODEL, *_observed(30, bias, seed=seed))
    np.testing.assert_allclose(fit.bias.line, bias.line, atol=1e-6)
    np.testing.assert_allclose(fit.bias.samp, bias.samp, atol=1e-6)
    back = AdjustedRpc(MODEL, fit.bias)
    lon, lat, h, line, samp = _observed(30, bias, seed=seed)
    inv = back.image_to_ground(line, samp, h)
    np.testing.assert_allclose(inv.lon, lon, atol=1e-8)
    np.testing.assert_allclose(inv.lat, lat, atol=1e-8)


def _with_denominators(line_den: list[float], samp_den: list[float]) -> RpcModel:
    c = MODEL.coeffs.copy()
    c[:, [1, 3]] = 0.0
    c[0, [1, 3]] = 1.0
    c[1:4, 1], c[1:4, 3] = line_den, samp_den
    return MODEL.with_coeffs(c)


@pytest.mark.parametrize(
    ("model", "tol_px"),
    [
        # Equal denominators: the corrected model is exactly an RPC.
        (_with_denominators([2e-3, -1e-3, 5e-4], [2e-3, -1e-3, 5e-4]), 1e-6),
        # Different denominators: refitted, far below a pixel even for this large bias.
        (_with_denominators([2e-3, -1e-3, 5e-4], [-1.5e-3, 2e-3, -7e-4]), 0.005),
    ],
)
def test_fold_bias_projects_like_the_corrected_model(model: RpcModel, tol_px: float) -> None:
    adj = AdjustedRpc(model, TRUE)
    folded = fold_bias(adj)
    assert folded.max_error_px < tol_px
    lon, lat, h = ground_points(model, 500, seed=9)
    want, got = adj.ground_to_image(lon, lat, h), folded.model.ground_to_image(lon, lat, h)
    assert np.hypot(got[0] - want[0], got[1] - want[1]).max() < tol_px
    assert folded.model.line_off == model.line_off  # offsets and scales are kept
    np.testing.assert_array_equal(folded.model.coeffs[:, 1], model.coeffs[:, 1])


def test_fold_without_bias_is_the_model() -> None:
    folded = fold_bias(AdjustedRpc(MODEL, RpcBias()))
    np.testing.assert_allclose(folded.model.coeffs, MODEL.coeffs, atol=1e-12)
    assert folded.max_error_px < 1e-8


def test_reframe_and_fold_for_a_crop() -> None:
    """An RPC for a crop: renormalised to the crop's box, with the bias in it."""
    lon, lat, h = ground_points(MODEL, 300, seed=4)
    box = (float(lon.mean()), float(lat.mean()), float(h.mean()),
           float(np.ptp(lon)) / 4, float(np.ptp(lat)) / 4, float(np.ptp(h)) / 2 + 1.0)  # fmt: skip
    origin = (1200.0, 800.0)
    framed = MODEL.reframed(box, (500.0, 600.0, 500.0, 600.0), origin)
    near = np.abs(lon - box[0]) < box[3]
    lo, la, hh = lon[near], lat[near], h[near]
    want = MODEL.ground_to_image(lo, la, hh)
    got = framed.ground_to_image(lo, la, hh)
    np.testing.assert_allclose(got[0] + origin[0], want[0], atol=1e-6)
    np.testing.assert_allclose(got[1] + origin[1], want[1], atol=1e-6)
    adj = AdjustedRpc(MODEL, TRUE)
    folded = fold_bias(adj, frame=framed, origin=origin)
    assert folded.max_error_px < 1e-3
    want = adj.ground_to_image(lo, la, hh)
    got = folded.model.ground_to_image(lo, la, hh)
    assert np.hypot(got[0] + origin[0] - want[0], got[1] + origin[1] - want[1]).max() < 1e-3


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**16))
def test_an_exact_fit_takes_as_few_points_as_fix_the_model(seed: int) -> None:
    """Three points not on a line fix the affine exactly, one point the shift; without
    ``exact`` they are too few."""
    lon, lat, h, line, samp = _observed(3, seed=seed)
    try:
        fit = fit_bias(MODEL, lon, lat, h, line, samp, exact=True)
    except ValueError as e:  # three random points may lie nearly on one line
        assert "nearly on one line" in str(e)  # noqa: PT017
    else:
        np.testing.assert_allclose(fit.bias.line, TRUE.line, atol=1e-5)
        np.testing.assert_allclose(fit.bias.samp, TRUE.samp, atol=1e-5)
    with pytest.raises(ValueError, match="at least 4"):
        fit_bias(MODEL, lon, lat, h, line, samp)
    shift = RpcBias(line=(4.0, 0.0, 0.0), samp=(-1.5, 0.0, 0.0))
    one = [a[:1] for a in _observed(3, bias=shift, seed=seed)]
    fit = fit_bias(MODEL, *one, order="shift", exact=True)
    assert fit.bias.line[0] == pytest.approx(4.0)
    assert fit.bias.samp[0] == pytest.approx(-1.5)
    with pytest.raises(ValueError, match="at least 2"):
        fit_bias(MODEL, *one, order="shift")


def test_three_points_nearly_on_a_line_do_not_fix_the_drift() -> None:
    lon, lat, h, line, samp = _observed(20)
    k = [0, 1]
    # a third point almost halfway between the first two: nearly one line
    mid = [(a[0] + a[1]) / 2 for a in (lon, lat, h)]
    pl, ps = AdjustedRpc(MODEL, TRUE).ground_to_image(*mid)
    pts = [np.r_[a[k], m] for a, m in zip((lon, lat, h, line, samp), (*mid, pl, ps), strict=True)]
    with pytest.raises(ValueError, match="nearly on one line"):
        fit_bias(MODEL, *pts, exact=True)
    assert fit_bias(MODEL, *pts, order="shift", exact=True).bias.line[1:] == (0.0, 0.0)
