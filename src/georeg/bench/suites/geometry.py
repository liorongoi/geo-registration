"""Geometry core benchmarks: RPC projection in both directions and DEM height lookups.

Orthorectification and every match check project grids of points through the RPC, so
these kernels sit on the hot path of every job. They run on the CPU in float64.
"""

from __future__ import annotations

import numpy as np
from rasterio.transform import from_origin

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry.height import Grid
from georeg.geometry.synthetic import ground_points, scene_model


def _size(ctx: BenchContext) -> int:
    # A 1024 x 1024 grid is one orthorectification tile of the coarse projection grid.
    return 65_536 if ctx.quick else 1_048_576


@register("geometry.rpc_forward", "RPC ground to image for 1 M points (float64, all cores).")
def rpc_forward(ctx: BenchContext) -> Workload:
    model = scene_model()
    n = _size(ctx)
    lon, lat, h = ground_points(model, n)

    def run() -> object:
        return model.ground_to_image(lon, lat, h)

    return Workload(run, items=n / 1e6, unit="Mpt", params={"points": n})


@register("geometry.rpc_inverse", "RPC image to ground at known height, 1 M points (Newton).")
def rpc_inverse(ctx: BenchContext) -> Workload:
    model = scene_model()
    n = _size(ctx)
    lon, lat, h = ground_points(model, n)
    line, samp = model.ground_to_image(lon, lat, h)

    def run() -> object:
        return model.image_to_ground(line, samp, h)

    return Workload(run, items=n / 1e6, unit="Mpt", params={"points": n})


@register(
    "geometry.height_sample", "Bilinear DEM heights for 1 M points on a 1-degree GLO-30 grid."
)
def height_sample(ctx: BenchContext) -> Workload:
    size = 900 if ctx.quick else 3600  # one GLO-30 tile is 3600 x 3600
    rng = np.random.default_rng(3)
    grid = Grid(
        rng.normal(500.0, 50.0, (size, size)).astype(np.float32),
        from_origin(35.0, 32.0, 1.0 / size, 1.0 / size),
    )
    n = _size(ctx)
    lon = rng.uniform(35.0, 36.0, n)
    lat = rng.uniform(31.0, 32.0, n)

    def run() -> object:
        return grid.sample(lon, lat)

    return Workload(run, items=n / 1e6, unit="Mpt", params={"points": n, "grid": size})
