from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.rpc import RPC
from rasterio.transform import RPCTransformer

from georeg.geometry import RpcModel
from georeg.geometry.rpc import COEFFS
from georeg.geometry.synthetic import SCENE, ground_points, scene_model
from georeg.parsers.rpc import rpc_to_gdal_metadata

MODEL = scene_model()


def _gdal_rpc(m: RpcModel) -> RPC:
    return RPC.from_gdal(rpc_to_gdal_metadata(m))


def test_forward_matches_gdal_with_half_pixel_convention() -> None:
    """GDAL reports pixel corners; RPC coordinates are pixel centres."""
    lon, lat, h = ground_points(MODEL, 500)
    line, samp = MODEL.ground_to_image(lon, lat, h)
    with RPCTransformer(_gdal_rpc(MODEL)) as t:
        rows, cols = t.rowcol(lon, lat, zs=h, op=lambda x: x)
    np.testing.assert_allclose(np.asarray(rows) - 0.5, line, atol=1e-6)
    np.testing.assert_allclose(np.asarray(cols) - 0.5, samp, atol=1e-6)


def test_inverse_agrees_with_gdal() -> None:
    """Also the cross-platform check (plan: Linux and Windows within 0.05 px).

    CI runs this on Linux, Windows and macOS with the same pinned rasterio wheel. Our model
    is pure float64 arithmetic, so agreeing with it on every platform means GDAL agrees
    with itself across platforms.
    """
    lon, lat, h = ground_points(MODEL, 200, seed=2)
    line, samp = MODEL.ground_to_image(lon, lat, h)
    # GDAL's inverse stops iterating at RPC_PIXEL_ERROR_THRESHOLD, 0.1 px by default; the
    # verifier and this check ask it for 0.001 px.
    with RPCTransformer(_gdal_rpc(MODEL), RPC_PIXEL_ERROR_THRESHOLD=0.001) as t:
        gx, gy = t.xy(line + 0.5, samp + 0.5, zs=h, offset="ul")
    inv = MODEL.image_to_ground(line, samp, h)
    np.testing.assert_allclose(np.asarray(gx), inv.lon, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gy), inv.lat, atol=1e-5)
    # The same in image pixels, the unit of the 0.05 px requirement.
    gl, gs = MODEL.ground_to_image(np.asarray(gx), np.asarray(gy), h)
    np.testing.assert_allclose(gl, line, atol=0.05, rtol=0)
    np.testing.assert_allclose(gs, samp, atol=0.05, rtol=0)


@settings(max_examples=60, deadline=None)
@given(
    u=st.floats(-1, 1), v=st.floats(-1, 1), w=st.floats(-1, 1),
    seed=st.integers(0, 2**16), nonlinear=st.sampled_from([0.0, 1e-4, 1e-3]),
)  # fmt: skip
def test_round_trip(u: float, v: float, w: float, seed: int, nonlinear: float) -> None:
    m = scene_model(seed, nonlinear)
    lon = m.lon_off + u * m.lon_scale
    lat = m.lat_off + v * m.lat_scale
    h = m.height_off + w * m.height_scale
    line, samp = m.ground_to_image(lon, lat, h)
    inv = m.image_to_ground(line, samp, h)
    assert inv.converged
    # 1e-9 degrees is about 0.1 mm on the ground.
    assert abs(float(inv.lon) - lon) < 1e-9
    assert abs(float(inv.lat) - lat) < 1e-9
    back_l, back_s = m.ground_to_image(inv.lon, inv.lat, h)
    assert abs(float(back_l - line)) < 1e-6
    assert abs(float(back_s - samp)) < 1e-6


def test_round_trip_many_points_converges_fast() -> None:
    lon, lat, h = ground_points(MODEL, 5_000, seed=3)
    line, samp = MODEL.ground_to_image(lon, lat, h)
    inv = MODEL.image_to_ground(line, samp, h)
    assert inv.converged.all()
    assert inv.iterations <= 6
    np.testing.assert_allclose(inv.lon, lon, atol=1e-10)
    np.testing.assert_allclose(inv.lat, lat, atol=1e-10)


def test_offset_point_maps_to_image_offset_for_affine_model() -> None:
    m = scene_model(nonlinear=0.0)
    line, samp = m.ground_to_image(m.lon_off, m.lat_off, m.height_off)
    assert line == pytest.approx(m.line_off + 0.001 * m.line_scale)
    assert samp == pytest.approx(m.samp_off - 0.002 * m.samp_scale)


def test_broadcasting_and_shape() -> None:
    lon, lat, _ = ground_points(MODEL, 12)
    line, samp = MODEL.ground_to_image(lon.reshape(3, 4), lat.reshape(3, 4), 250.0)
    assert line.shape == samp.shape == (3, 4)
    inv = MODEL.image_to_ground(line, samp, 250.0)
    assert inv.lon.shape == inv.converged.shape == (3, 4)
    np.testing.assert_allclose(inv.lon, lon.reshape(3, 4), atol=1e-10)


def test_empty_input() -> None:
    line, _ = MODEL.ground_to_image([], [], [])
    assert line.shape == (0,)
    inv = MODEL.image_to_ground([], [], [])
    assert inv.lon.shape == (0,)
    assert inv.iterations == 0


def test_non_finite_input_is_nan_and_not_converged() -> None:
    inv = MODEL.image_to_ground([np.nan, 17000.0], [100.0, np.inf], [0.0, 0.0])
    assert not inv.converged.any()
    assert np.isnan(inv.lon).all()
    assert np.isnan(inv.lat).all()


def test_iteration_cap_marks_points_unconverged() -> None:
    m = scene_model(nonlinear=1e-3)
    lon, lat, h = ground_points(m, 20, seed=4)
    line, samp = m.ground_to_image(lon, lat, h)
    inv = m.image_to_ground(line, samp, h, max_iter=1)
    assert not inv.converged.any()
    assert np.isnan(inv.lon).all()


def test_degenerate_model_does_not_converge() -> None:
    """A model whose line ignores lon and lat has a singular Jacobian."""
    one = np.r_[1.0, np.zeros(19)]
    lon_only = np.r_[0.0, 1.0, np.zeros(18)]
    coeffs = {"line_num": one, "line_den": one, "samp_num": lon_only, "samp_den": one}
    m = RpcModel.from_coefficients(coeffs, **SCENE)
    assert not m.image_to_ground(100.0, 100.0, 0.0).converged
    lat_den = np.r_[0.0, 0.0, 1.0, np.zeros(17)]
    coeffs = {"line_num": one, "line_den": lat_den, "samp_num": one, "samp_den": one}
    m0 = RpcModel.from_coefficients(coeffs, **SCENE)
    # The line denominator is zero at the start point.
    assert not m0.image_to_ground(100.0, 100.0, 0.0).converged


def test_divergence_is_reported() -> None:
    """Far outside the validity box the cubic terms dominate and Newton runs away."""
    m = scene_model(nonlinear=0.3, seed=11)
    inv = m.image_to_ground(1e12, -1e12, 0.0)
    assert not inv.converged
    assert math.isnan(float(inv.lon))


def test_model_is_immutable() -> None:
    with pytest.raises(ValueError, match="read-only"):
        MODEL.coeffs[0, 0] = 2.0
    with pytest.raises(AttributeError):
        MODEL.line_off = 1.0  # type: ignore[misc]


def test_err_values_default_to_nan() -> None:
    assert math.isnan(MODEL.err_bias)
    assert math.isnan(MODEL.err_rand)


def _coeffs() -> dict[str, np.ndarray]:
    return {k: MODEL.coeffs[:, i] for i, k in enumerate(COEFFS)}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"line_num": np.zeros(19)}, "expected 20 coefficients"),
        ({"samp_num": np.r_[np.nan, np.zeros(19)]}, "must be finite"),
        ({"samp_den": np.zeros(20)}, "all coefficients are zero"),
        ({"line_scale": 0.0}, "must be non-zero"),
        ({"lat_off": math.inf}, "must be finite"),
        ({"bogus": 1.0}, "unknown parameters: bogus"),
    ],
)
def test_validation(change: dict[str, object], message: str) -> None:
    coeffs = _coeffs() | {k: v for k, v in change.items() if k in COEFFS}
    scalars = SCENE | {k: v for k, v in change.items() if k not in COEFFS}
    with pytest.raises(ValueError, match=message):
        RpcModel.from_coefficients(coeffs, **scalars)  # type: ignore[arg-type]


def test_coefficient_names_checked() -> None:
    with pytest.raises(ValueError, match="coefficients must be exactly"):
        RpcModel.from_coefficients({"line_num": np.zeros(20)}, **SCENE)


def test_missing_scalar() -> None:
    scene = dict(SCENE)
    del scene["height_scale"]
    with pytest.raises(ValueError, match="missing offsets/scales: height_scale"):
        RpcModel.from_coefficients(_coeffs(), **scene)


@pytest.mark.parametrize(("tol", "it"), [(0.0, 5), (-1.0, 5), (math.nan, 5), (1e-6, 0)])
def test_inverse_argument_checks(tol: float, it: int) -> None:
    with pytest.raises(ValueError, match="tol_px"):
        MODEL.image_to_ground(0.0, 0.0, 0.0, tol_px=tol, max_iter=it)
