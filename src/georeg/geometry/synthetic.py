"""Synthetic RPC models with known geometry, for tests and benchmarks."""

from __future__ import annotations

import numpy as np

from georeg.geometry._kernels import F64
from georeg.geometry.rpc import N_TERMS, RpcModel

#: Offsets and scales of a WorldView-like scene, about 35 000 x 36 000 pixels.
SCENE: dict[str, float] = {
    "line_off": 17000.5,
    "samp_off": 17500.25,
    "lat_off": 31.77,
    "lon_off": 35.21,
    "height_off": 500.0,
    "line_scale": 17500.0,
    "samp_scale": 18000.0,
    "lat_scale": 0.08,
    "lon_scale": 0.09,
    "height_scale": 700.0,
}


def scene_model(seed: int = 7, nonlinear: float = 1e-4) -> RpcModel:
    """A near-affine pushbroom-like model with random higher-order terms of ``nonlinear``."""
    rng = np.random.default_rng(seed)

    def poly(main: dict[int, float]) -> F64:
        c = rng.normal(0.0, nonlinear, N_TERMS)
        for k, v in main.items():
            c[k] = v
        return c

    coeffs = {
        "line_num": poly({0: 0.001, 1: -0.03, 2: -1.02, 3: 0.005}),
        "line_den": poly({0: 1.0}),
        "samp_num": poly({0: -0.002, 1: 1.01, 2: 0.02, 3: -0.01}),
        "samp_den": poly({0: 1.0}),
    }
    return RpcModel.from_coefficients(coeffs, **SCENE)


def ground_points(model: RpcModel, n: int, seed: int = 1) -> tuple[F64, F64, F64]:
    """``n`` uniform (lon, lat, height) points inside the model's validity box."""
    u = np.random.default_rng(seed).uniform(-0.95, 0.95, (3, n))
    return (
        model.lon_off + u[0] * model.lon_scale,
        model.lat_off + u[1] * model.lat_scale,
        model.height_off + u[2] * model.height_scale,
    )
