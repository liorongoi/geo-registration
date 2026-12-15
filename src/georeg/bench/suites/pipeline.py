"""Pipeline benchmark: one image registered end to end (ortho, match, fit, verify, grade).

This is the per-image cost the cluster pays, so it bounds the throughput target; each
stage has its own benchmark to find where a slowdown comes from.
"""

from __future__ import annotations

import dataclasses
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import rasterio
import rasterio.shutil

from georeg.bench.registry import BenchContext, Workload, register


@register("pipeline.register_scene", "georeg register: one synthetic 1 Mpx image end to end.")
def register_scene(ctx: BenchContext) -> Workload:
    return _register_scene(ctx, vendor_ce90_m=10.0)


@register(
    "pipeline.register_fallback",
    "georeg register, 1 Mpx image that grades D: the default matcher, then its fallback.",
)
def register_fallback(ctx: BenchContext) -> Workload:
    # A 3 px correction is implausible for a 1 mm vendor CE90: grade D, so both run.
    return _register_scene(ctx, vendor_ce90_m=0.001)


@register(
    "pipeline.register_aoi_area",
    "georeg register, aoi-focus: another area of the 1 Mpx image, its tie points kept.",
)
def register_aoi_area(ctx: BenchContext) -> Workload:
    return _register_scene(ctx, vendor_ce90_m=10.0, kept_ties=True)


@register(
    "pipeline.register_tile_batches",
    "georeg register in 4 tile batches (Phase 5): each batch matched and kept, then joined "
    "for one fit; one machine, so the cost of the split over pipeline.register_scene.",
)
def register_tile_batches(ctx: BenchContext) -> Workload:
    return _register_scene(ctx, vendor_ce90_m=10.0, batches=4)


def _register_scene(  # noqa: PLR0915 (the scene, then the run)
    ctx: BenchContext, *, vendor_ce90_m: float, kept_ties: bool = False, batches: int = 1
) -> Workload:
    from rasterio.crs import CRS  # noqa: PLC0415 (keep suite import light)
    from rasterio.transform import from_origin  # noqa: PLC0415
    from rasterio.warp import transform  # noqa: PLC0415

    from georeg.aoi import Aoi, RpcScope  # noqa: PLC0415
    from georeg.geometry.height import Grid, HeightService  # noqa: PLC0415
    from georeg.geometry.ortho import TargetGrid, orthorectify  # noqa: PLC0415
    from georeg.geometry.synthetic import (  # noqa: PLC0415
        SMALL_SCENE,
        open_rpc_image,
        scene_model,
        texture,
    )
    from georeg.pipeline import RegisterParams, match_batch  # noqa: PLC0415
    from georeg.pipeline import register as register_image  # noqa: PLC0415

    model = scene_model(scene=SMALL_SCENE)
    biased = dataclasses.replace(model, line_off=model.line_off + 3.0)
    dem_t = from_origin(35.20, 31.78, 0.0005, 0.0005)
    heights = HeightService.from_dem(Grid(np.full((40, 40), 400.0, np.float32), dem_t), None)
    # Quick mode (CI smoke run, coverage job without compiled kernels): a quarter scene.
    n = 500 if ctx.quick else 1000
    data = (1000.0 + 400.0 * texture((n, n), seed=3)).astype(np.float32)
    img = "/vsimem/georeg-bench/register_eo.tif"
    ref = "/vsimem/georeg-bench/register_ref.tif"
    utm = CRS.from_epsg(32636)
    x, y = transform(CRS.from_epsg(4326), utm, [35.21], [31.77])
    half = n // 2 + 100
    grid = TargetGrid(utm, from_origin(x[0] - half, y[0] + half, 1.0, 1.0), 2 * half, 2 * half)
    with open_rpc_image(img, model, data[np.newaxis]) as src:
        ortho = orthorectify(src, model, heights, grid).values
    profile = {"driver": "GTiff", "count": 1, "dtype": "float32", "crs": utm}
    with rasterio.open(ref, "w", width=grid.width, height=grid.height,
                       transform=grid.transform, **profile) as dst:  # fmt: skip
        dst.write(ortho, 1)
    tile = 512 if ctx.quick else 1024
    params = RegisterParams(tile_px=tile, block_px=128, block_spacing_px=400, buffer_m=20.0)
    aoi, ties = None, None
    if kept_ties:  # the first area matched; time the next one, which reads its tie points
        params = dataclasses.replace(params, scope=RpcScope.AOI_FOCUS, block_px=64,
                                     block_spacing_px=200)  # fmt: skip
        aoi = Aoi.box(35.2070, 31.7670, 35.2130, 31.7730)
    if kept_ties or batches > 1:
        ties = Path(tempfile.mkdtemp(prefix="georeg-bench-ties-"))

    def run() -> object:
        if batches > 1:
            assert ties is not None  # noqa: S101 (made above)
            for f in ties.iterdir():  # the last run's: matched again
                f.unlink()
            for i in range(batches):
                match_batch(img, ref, heights, biased, ties, (i, batches), params=params,
                            device=ctx.device)  # fmt: skip
        return register_image(img, ref, heights, biased, vendor_ce90_m=vendor_ce90_m,
                              params=params, device=ctx.device, aoi=aoi,
                              ties=ties)  # fmt: skip

    def close() -> None:
        rasterio.shutil.delete(img)
        rasterio.shutil.delete(ref)
        if ties is not None:
            shutil.rmtree(ties, ignore_errors=True)

    if ties is not None:
        try:
            run()  # the first area: matches and keeps its tie points
        except BaseException:
            close()
            raise

    shape: dict[str, object] = {"mpx": n * n / 1e6, "tile": tile}
    if batches > 1:
        shape["batches"] = batches
    return Workload(run, items=1.0, unit="images", close=close, params=shape)


@register(
    "pipeline.aoi_weights",
    "AOI on a 40k x 40k px scene grid: rasterise, then weigh 50k tie points (aoi-focus).",
)
def aoi_weights(ctx: BenchContext) -> Workload:
    from rasterio.crs import CRS  # noqa: PLC0415 (keep suite import light)
    from rasterio.transform import from_origin  # noqa: PLC0415
    from rasterio.warp import transform  # noqa: PLC0415

    from georeg.aoi import Aoi  # noqa: PLC0415
    from georeg.geometry.ortho import TargetGrid  # noqa: PLC0415

    side = 10_000 if ctx.quick else 40_000
    utm = CRS.from_epsg(32636)
    x, y = transform(CRS.from_epsg(4326), utm, [35.21], [31.77])
    grid = TargetGrid(utm, from_origin(x[0] - side / 4, y[0] + side / 4, 0.5, 0.5), side, side)
    aoi = Aoi.box(35.20, 31.76, 35.22, 31.78)  # about 2 x 2 km
    rng = np.random.default_rng(0)
    px = x[0] + rng.uniform(-side / 4, side / 4, 50_000)
    py = y[0] + rng.uniform(-side / 4, side / 4, 50_000)

    def run() -> object:
        return aoi.raster(grid).weights(px, py, 0.1)

    return Workload(run, items=1.0, unit="AOIs", params={"side_px": side, "points": 50_000})


@register(
    "pipeline.prefetch_tiles",
    "The tiles of a 1 Mpx image prepared on the CPU (orthorectified, harmonised) ahead of "
    "a stand-in GPU matcher that takes 2 or 8 ms a tile in turn (Phase 5): how well the "
    "CPU keeps the GPU fed.",
)
def prefetch_tiles(ctx: BenchContext) -> Workload:
    import time  # noqa: PLC0415

    from rasterio.crs import CRS  # noqa: PLC0415
    from rasterio.transform import from_origin  # noqa: PLC0415
    from rasterio.warp import transform  # noqa: PLC0415

    from georeg.geometry.height import Grid, HeightService  # noqa: PLC0415
    from georeg.geometry.ortho import TargetGrid  # noqa: PLC0415
    from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model, texture  # noqa: PLC0415
    from georeg.pipeline import PREFETCH_TILES, RegisterParams, match_tiles  # noqa: PLC0415

    model = scene_model(scene=SMALL_SCENE)
    dem_t = from_origin(35.20, 31.78, 0.0005, 0.0005)
    heights = HeightService.from_dem(Grid(np.full((40, 40), 400.0, np.float32), dem_t), None)
    n = 500 if ctx.quick else 1000
    data = (1000.0 + 400.0 * texture((n, n), seed=4)).astype(np.float32)
    img = "/vsimem/georeg-bench/prefetch_eo.tif"
    utm = CRS.from_epsg(32636)
    x, y = transform(CRS.from_epsg(4326), utm, [35.21], [31.77])
    half = n // 2
    grid = TargetGrid(utm, from_origin(x[0] - half, y[0] + half, 1.0, 1.0), 2 * half, 2 * half)
    params = RegisterParams(tile_px=192, tile_overlap_px=16)
    ref = np.full((params.tile_px + 2 * 16,) * 2, 1000.0, np.float32)
    none = np.zeros((0, 2))

    class _Gpu:
        """A route that matches on the GPU, in 2 or 8 ms a tile in turn (as long as a tile takes
        to prepare, on average)."""

        matches_on_gpu = True
        tiles = 0

        def match_tile(self, *_: object) -> Any:
            self.tiles += 1
            time.sleep(0.002 if self.tiles % 2 else 0.008)
            return SimpleNamespace(eo_xy=none, ref_xy=none, score=np.zeros(0))

    def reference(tile: TargetGrid) -> tuple[Any, Any, None]:
        r = ref[: tile.height, : tile.width]
        return r, np.ones_like(r), None

    src = open_rpc_image(img, model, data[np.newaxis])

    def run() -> int:
        gpu = _Gpu()
        for _ in match_tiles(src, model, heights, grid, gpu, params, reference):  # type: ignore[arg-type]
            pass
        return gpu.tiles

    def close() -> None:
        src.close()
        rasterio.shutil.delete(img)

    tiles = run()  # how many, and the kernels compiled
    return Workload(run, items=float(tiles), unit="tiles", close=close,
                    params={"mpx": n * n / 1e6, "tile": params.tile_px,
                            "prefetch": PREFETCH_TILES})  # fmt: skip
