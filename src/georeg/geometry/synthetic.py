"""Synthetic RPC models with known geometry, for tests and benchmarks."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.errors import NotGeoreferencedWarning
from rasterio.rpc import RPC

from georeg.geometry._kernels import F32, F64
from georeg.geometry.rpc import N_TERMS, RpcModel
from georeg.parsers.rpc import rpc_to_gdal_metadata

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


#: A small 1000 x 1000 pixel scene of about 1 m pixels, for end-to-end tests.
SMALL_SCENE: dict[str, float] = SCENE | {
    "line_off": 500.0,
    "samp_off": 500.0,
    "line_scale": 500.0,
    "samp_scale": 500.0,
    "lat_scale": 0.0045,
    "lon_scale": 0.0053,
    "height_scale": 500.0,
}


def scene_model(
    seed: int = 7, nonlinear: float = 1e-4, scene: dict[str, float] | None = None
) -> RpcModel:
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
    return RpcModel.from_coefficients(coeffs, **(SCENE if scene is None else scene))


def ground_points(model: RpcModel, n: int, seed: int = 1) -> tuple[F64, F64, F64]:
    """``n`` uniform (lon, lat, height) points inside the model's validity box."""
    u = np.random.default_rng(seed).uniform(-0.95, 0.95, (3, n))
    return (
        model.lon_off + u[0] * model.lon_scale,
        model.lat_off + u[1] * model.lat_scale,
        model.height_off + u[2] * model.height_scale,
    )


def open_rpc_image(
    path: str | Path, model: RpcModel, data: NDArray[np.generic]
) -> rasterio.DatasetReader:
    """Write ``data`` (bands, rows, cols) as a GeoTIFF with ``model`` as its RPC; open it.

    ``path`` may be a GDAL ``/vsimem/`` path for an in-memory image.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver="GTiff", width=data.shape[2],
                           height=data.shape[1], count=data.shape[0], dtype=data.dtype,
                           rpcs=RPC.from_gdal(rpc_to_gdal_metadata(model))) as dst:  # fmt: skip
            dst.write(data)
        return rasterio.open(path)


def texture(shape: tuple[int, int], seed: int = 0) -> F32:
    """Blobby texture in [0, 1], like terrain at about 1 m: features at 3, 9 and 27 px."""
    import cv2  # noqa: PLC0415 (only tests and benchmarks need it)

    rng = np.random.default_rng(seed)
    img = np.zeros(shape, np.float32)
    for s in (3, 9, 27):
        img += cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), s) * s
    img -= img.min()
    out: F32 = img / img.max()
    return out


def fourier_shift(img: F32, dx: float, dy: float) -> F32:
    """``img`` with its content moved by (``dx``, ``dy``) pixels, sub-pixel and wrapping
    round: what is at (x, y) in ``img`` is at (x + dx, y + dy) in the result."""
    ky, kx = np.fft.fftfreq(img.shape[0])[:, None], np.fft.fftfreq(img.shape[1])[None, :]
    out = np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real
    moved: F32 = out.astype(np.float32)
    return moved


def shifted_pair(size: int, dx: int, dy: int, seed: int = 0) -> tuple[F32, F32]:
    """Two ``size`` x ``size`` crops of one texture, an EO tile and an orthophoto tile, with
    orthophoto position = EO position + (dx, dy)."""
    m = max(abs(dx), abs(dy)) + 8
    big = texture((size + 2 * m, size + 2 * m), seed)
    eo = big[m : m + size, m : m + size]
    ref = big[m - dy : m - dy + size, m - dx : m - dx + size]
    return eo, ref
