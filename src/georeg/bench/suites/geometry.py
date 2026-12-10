"""Geometry core benchmarks: RPC projection, DEM height lookups and orthorectification.

Orthorectification and every match check project grids of points through the RPC, so
these kernels sit on the hot path of every job. They run on the CPU in float64.
"""

from __future__ import annotations

import warnings

import numpy as np
import rasterio.warp
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.rpc import RPC
from rasterio.transform import from_origin

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import Resampling, TargetGrid, orthorectify
from georeg.geometry.synthetic import SMALL_SCENE, ground_points, scene_model
from georeg.parsers.rpc import rpc_to_gdal_metadata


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


@register(
    "geometry.ortho_tile",
    "Orthorectify a 1 m image onto a UTM grid: coordinates, heights, RPC and cubic resampling.",
)
def ortho_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024  # output tile side, pixels
    model = scene_model(scene=SMALL_SCENE)
    rng = np.random.default_rng(4)
    image = rng.integers(0, 4096, (1, 1100, 1100), dtype=np.uint16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        mem = MemoryFile()
        with mem.open(driver="GTiff", width=1100, height=1100, count=1, dtype="uint16",
                      rpcs=RPC.from_gdal(rpc_to_gdal_metadata(model))) as dst:  # fmt: skip
            dst.write(image)
        src = mem.open()
    dem_t = from_origin(35.20, 31.78, 0.0005, 0.0005)
    dem = rng.normal(400.0, 20.0, (40, 40)).astype(np.float32)
    heights = HeightService.from_dem(Grid(dem, dem_t), None)
    utm = CRS.from_epsg(32636)
    res = 900.0 / size  # the tile spans ~900 m of the ~1 km scene
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), utm, [35.2055], [31.7745])
    grid = TargetGrid(utm, from_origin(x[0], y[0], res, res), size, size)

    def run() -> object:
        return orthorectify(src, model, heights, grid, method=Resampling.CUBIC)

    def close() -> None:
        src.close()
        mem.close()

    return Workload(run, items=size * size / 1e6, unit="Mpx", close=close,
                    params={"tile": size})  # fmt: skip
