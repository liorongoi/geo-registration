"""Synthetic RPC models with known geometry, for tests and benchmarks."""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.errors import NotGeoreferencedWarning
from rasterio.rpc import RPC
from rasterio.transform import from_origin

from georeg.geometry._kernels import F32, F64
from georeg.geometry.block import I64, Control, Ties
from georeg.geometry.height import M_PER_DEG, Grid, HeightService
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


def shifted_pair(size: int, dx: int, dy: int, seed: int = 0) -> tuple[F32, F32]:
    """Two ``size`` x ``size`` crops of one texture, an EO tile and an orthophoto tile, with
    orthophoto position = EO position + (dx, dy)."""
    m = max(abs(dx), abs(dy)) + 8
    big = texture((size + 2 * m, size + 2 * m), seed)
    eo = big[m : m + size, m : m + size]
    ref = big[m - dy : m - dy + size, m - dx : m - dx + size]
    return eo, ref


@dataclass(frozen=True, slots=True)
class SyntheticBlock:
    """A row of overlapping images with known errors, for the joint adjustment.

    ``true`` are the exact models; ``vendor`` the same with a bias of a few pixels (shift
    and drift), as delivered. Image ``i`` covers half of image ``i + 1``'s ground."""

    true: list[RpcModel]
    vendor: list[RpcModel]


def square_scene(side: int, gsd_m: float = 1.0) -> dict[str, float]:
    """A ``side`` x ``side`` pixel scene of ``gsd_m`` pixels, centred where :data:`SCENE` is
    (:data:`SMALL_SCENE` is ``square_scene(1000)``, to rounding)."""
    half = side / 2.0
    east = M_PER_DEG * math.cos(math.radians(SCENE["lat_off"]))
    return SCENE | {"line_off": half, "samp_off": half, "line_scale": half,
                    "samp_scale": half, "lat_scale": half * gsd_m / M_PER_DEG,
                    "lon_scale": half * gsd_m / east}  # fmt: skip


def synthetic_block(
    images: int,
    *,
    bias_px: float = 4.0,
    seed: int = 0,
    scene: dict[str, float] | None = None,
) -> SyntheticBlock:
    """``images`` scenes (``scene``, by default :data:`SMALL_SCENE`: 1000 x 1000 px of
    about 1 m) in a row, each overlapping the next by half; each views the ground from its
    own angle (its own height parallax), so tie points between them fix their ground
    heights only weakly, as in real blocks."""
    rng = np.random.default_rng(seed)
    base = SMALL_SCENE if scene is None else scene
    true: list[RpcModel] = []
    vendor: list[RpcModel] = []
    for i in range(images):
        lon = base["lon_off"] + i * base["lon_scale"]
        model = scene_model(seed=100 + i, scene=base | {"lon_off": lon})
        c = model.coeffs.copy()
        c[3, 0] += rng.uniform(-0.05, 0.05)  # line parallax: an along-track view angle
        model = model.with_coeffs(c)
        true.append(model)
        shift = rng.normal(0.0, bias_px, 2).tolist()  # floats, as an RPC file holds
        drift = rng.normal(0.0, bias_px / 4, 2).tolist()
        vendor.append(dataclasses.replace(
            model,
            line_off=model.line_off + shift[0],
            samp_off=model.samp_off + shift[1],
            line_scale=model.line_scale + drift[0],
            samp_scale=model.samp_scale + drift[1],
        ))  # fmt: skip
    return SyntheticBlock(true, vendor)


def block_observations(
    block: SyntheticBlock,
    control_images: list[int],
    *,
    per_image: int = 60,
    per_pair: int = 40,
    noise_px: float = 0.1,
    height_error_m: float = 3.0,
    seed: int = 0,
) -> tuple[Control, Ties, F64]:
    """Control points on ``control_images`` and tie points in each overlap of neighbours,
    seen by the true models with ``noise_px`` of noise; and the ties' true ground positions
    (points, 3). The ties start 5 m off across and up to ``height_error_m`` in height."""
    rng = np.random.default_rng(seed)
    true = block.true
    c_rows: list[tuple[I64, F64, F64, F64, F64, F64]] = []
    for i in control_images:
        lon, lat, h = ground_points(true[i], per_image, seed=seed + 1 + i)
        c_rows.append((np.full(per_image, i, np.int64), lon, lat, h,
                       *true[i].ground_to_image(lon, lat, h)))  # fmt: skip
    ci, clon, clat, ch, cl, cs = _stack(c_rows, 6)
    control = Control(ci.astype(np.int64), clon, clat, ch,
                      cl + rng.normal(0, noise_px, cl.size),
                      cs + rng.normal(0, noise_px, cs.size), np.ones(ci.size))  # fmt: skip
    t_rows: list[tuple[I64, I64, F64, F64]] = []
    s_rows: list[tuple[F64, F64, F64]] = []
    truth: list[F64] = []
    first = 0
    for i in range(len(true) - 1):
        b = true[i + 1]
        lon, lat, h = ground_points(true[i], per_pair * 4, seed=seed + 1000 + i)
        keep = np.flatnonzero(np.abs(lon - b.lon_off) < 0.9 * b.lon_scale)[:per_pair]
        lon, lat, h = lon[keep], lat[keep], h[keep]
        t_rows.extend(
            (first + np.arange(lon.size), np.full(lon.size, k, np.int64),
             *true[k].ground_to_image(lon, lat, h))
            for k in (i, i + 1)
        )  # fmt: skip
        truth.append(np.stack([lon, lat, h], axis=1))
        off = rng.normal(0, 5.0 / M_PER_DEG, (2, lon.size))
        s_rows.append((lon + off[0], lat + off[1],
                       h + rng.uniform(-height_error_m, height_error_m, lon.size)))  # fmt: skip
        first += lon.size
    tp, ti, tl, ts = _stack(t_rows, 4)
    slon, slat, sh = _stack(s_rows, 3)
    ties = Ties(tp.astype(np.int64), ti.astype(np.int64),
                tl + rng.normal(0, noise_px, tl.size), ts + rng.normal(0, noise_px, ts.size),
                np.ones(tp.size), slon, slat, sh,
                np.full(first, max(height_error_m, 1.0)))  # fmt: skip
    return control, ties, np.concatenate(truth) if truth else np.zeros((0, 3))


def _stack(rows: Sequence[tuple[NDArray[Any], ...]], width: int) -> list[NDArray[Any]]:
    """Each column of ``rows`` concatenated (empty arrays when there are no rows)."""
    if not rows:
        return [np.zeros(0) for _ in range(width)]
    return [np.concatenate(col) for col in zip(*rows, strict=True)]


def flat_heights(model: RpcModel, height: float | None = None) -> HeightService:
    """Flat terrain at ``height`` (default: the model's height offset), from 0.02 degrees
    west and north of the model's centre to 0.04 east and south: a block in a row."""
    h = model.height_off if height is None else height
    t = from_origin(model.lon_off - 0.02, model.lat_off + 0.02, 0.0005, 0.0005)
    return HeightService.from_dem(Grid(np.full((80, 120), h, np.float32), t), None)


def photograph(models: Sequence[RpcModel], height: float, seed: int = 0) -> list[F32]:
    """What each of ``models`` (exact models of 1000 x 1000 px images) sees of one textured
    flat ground at ``height``: images whose overlaps show the same ground, to match.

    The ground position is projected exactly every few pixels and interpolated between
    (the models are smooth: the interpolation is good to a thousandth of a pixel)."""
    import cv2  # noqa: PLC0415 (only tests and benchmarks need it)

    side, k = 1000, 112  # the image side; nodes per side, every 9 pixels
    nodes = np.linspace(0.0, side - 1.0, k)
    line, samp = (a.ravel() for a in np.meshgrid(nodes, nodes, indexing="ij"))
    grounds = [m.image_to_ground(line, samp, np.full(line.size, height)) for m in models]
    lon0 = min(float(g.lon.min()) for g in grounds)
    lat0 = max(float(g.lat.max()) for g in grounds)
    east = M_PER_DEG * np.cos(np.radians(lat0))  # metres per degree east; 1 m ground pixels
    cols = [upsample_nodes((g.lon - lon0) * east, nodes, side) for g in grounds]
    rows = [upsample_nodes((lat0 - g.lat) * M_PER_DEG, nodes, side) for g in grounds]
    size = (int(max(r.max() for r in rows)) + 2, int(max(c.max() for c in cols)) + 2)
    ground = (1000.0 + 400.0 * texture(size, seed)).astype(np.float32)
    return [np.asarray(cv2.remap(ground, c, r, cv2.INTER_LINEAR), np.float32)
            for c, r in zip(cols, rows, strict=True)]  # fmt: skip


def upsample_nodes(values: F64, nodes: F64, side: int) -> F32:
    """Bilinear interpolation of ``values`` (``nodes`` x ``nodes``, at those pixel
    positions on both axes, flattened) to every pixel of a ``side`` x ``side`` image."""
    k = nodes.size
    px = np.arange(float(side))
    i = np.clip(np.searchsorted(nodes, px, "right") - 1, 0, k - 2)
    f = (px - nodes[i]) / (nodes[i + 1] - nodes[i])
    v = values.reshape(k, k)
    across = v[:, i] * (1.0 - f) + v[:, i + 1] * f  # (k, side): along each node row
    out = across[i] * (1.0 - f)[:, np.newaxis] + across[i + 1] * f[:, np.newaxis]
    return out.astype(np.float32)
