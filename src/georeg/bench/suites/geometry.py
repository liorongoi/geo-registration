"""Geometry core benchmarks: RPC projection in both directions.

Orthorectification and every match check project grids of points through the RPC, so
these kernels sit on the hot path of every job. They run on the CPU in float64.
"""

from __future__ import annotations

from georeg.bench.registry import BenchContext, Workload, register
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
