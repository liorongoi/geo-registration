from __future__ import annotations

import numpy as np
import pytest

from georeg.geometry.bias import AdjustedRpc, BiasOrder, RpcBias, fit_bias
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
