"""Geometry core benchmarks: RPC projection, DEM height lookups and orthorectification.

Orthorectification and every match check project grids of points through the RPC, so
these kernels sit on the hot path of every job. They run on the CPU in float64.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rasterio.shutil
import rasterio.warp
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.windows import Window

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry.bias import AdjustedRpc, RpcBias, fit_bias
from georeg.geometry.height import Grid, HeightService, HeightSource
from georeg.geometry.ortho import Band, Resampling, TargetGrid, orthorectify
from georeg.geometry.synthetic import SMALL_SCENE, ground_points, open_rpc_image, scene_model

if TYPE_CHECKING:
    from georeg.settings import OrthoFormat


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
    "geometry.height_sources",
    "Heights over a 1-degree GLO-30 tile with a void, filled from DTED with its own geoid.",
)
def height_sources(ctx: BenchContext) -> Workload:
    size = 900 if ctx.quick else 3600  # one GLO-30 tile is 3600 x 3600
    rng = np.random.default_rng(7)
    tmp = tempfile.TemporaryDirectory(prefix="georeg-bench-")  # removed when dropped, too

    def write(name: str, values: np.ndarray, west: float, north: float, step: float) -> Path:
        path = Path(tmp.name, name)
        with rasterio.open(path, "w", driver="GTiff", width=values.shape[1],
                           height=values.shape[0], count=1, dtype="float32", crs="EPSG:4326",
                           transform=from_origin(west, north, step, step), nodata=-9999.0,
                           tiled=True) as dst:  # fmt: skip
            dst.write(values, 1)
        return path

    glo = rng.normal(500.0, 50.0, (size, size)).astype(np.float32)
    glo[:, size // 2 :] = -9999.0  # half the tile is void: DTED fills it
    dted = rng.normal(500.0, 50.0, (121, 121)).astype(np.float32)
    geoid = np.full((20, 20), 20.0, np.float32)
    sources = [
        HeightSource("glo30", (write("glo.tif", glo, 35.0, 32.0, 1 / size),),
                     write("egm08.tif", geoid, 33.0, 34.0, 0.25)),
        HeightSource("dted", (write("dted.tif", dted, 35.0 - 1 / 240, 32.0 + 1 / 240, 1 / 120),),
                     write("egm96.tif", geoid - 2, 33.0, 34.0, 0.25)),
    ]  # fmt: skip
    box = (35.0, 31.0, 36.0, 32.0)

    def run() -> object:
        return HeightService.from_sources(sources, box)

    return Workload(run, items=size * size / 1e6, unit="Mpost", params={"grid": size},
                    close=tmp.cleanup)  # fmt: skip


@register(
    "geometry.points_on_terrain",
    "10,000 image positions of a WorldView-size scene to the ground on a GLO-30 tile from "
    "the height share, then back: one image_to_ground and one ground_to_image transform "
    "(not the MCP layer).",
)
def points_on_terrain(ctx: BenchContext) -> Workload:
    from georeg.connectors.height import HeightConfig, update_index  # noqa: PLC0415
    from georeg.geometry.synthetic import SCENE  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415
    from georeg.transforms import Camera, HeightShare, ground_to_image, image_to_ground  # noqa: PLC0415

    n, size = (1000, 900) if ctx.quick else (10_000, 3600)
    rng = np.random.default_rng(11)
    tmp = tempfile.TemporaryDirectory(prefix="georeg-bench-")
    base = Path(tmp.name)
    (base / "glo30").mkdir()
    # Terrain over the scene: smooth hills, 1-degree tile at 1 arc-second (GLO-30).
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    hills = (500 + 150 * np.sin(12 * x) * np.cos(9 * y)).astype(np.float32)
    with rasterio.open(base / "glo30" / "N31E035.tif", "w", driver="GTiff", width=size,
                       height=size, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(35.0, 32.0, 1 / size, 1 / size), nodata=-9999.0,
                       tiled=True) as dst:  # fmt: skip
        dst.write(hills, 1)
    roots = StorageRoots({"h": base})
    config = HeightConfig.model_validate(
        {"folders": [{"name": "glo30", "folder": "h:glo30", "datum": "ellipsoid"}]}
    )
    update_index(config.folders[0], roots, base / "cache")
    share = HeightShare(config, roots, base / "cache")
    model = scene_model(scene=SCENE)
    camera = Camera(model, (35000, 36000))
    line, samp = rng.uniform(0, 34999, n), rng.uniform(0, 35999, n)

    def run() -> object:
        g = image_to_ground(camera, line, samp, None, datum="ellipsoid", share=share)
        return ground_to_image(camera, g.lon, g.lat, None, datum="ellipsoid", share=share)

    return Workload(run, items=n / 1e3, unit="kpoint", params={"points": n, "grid": size},
                    close=tmp.cleanup)  # fmt: skip


@register(
    "geometry.steep_share",
    "Share of steep posts (slope past 20%) over a 1-degree GLO-30 grid, once per run.",
)
def steep_share(ctx: BenchContext) -> Workload:
    size = 900 if ctx.quick else 3600  # one GLO-30 tile is 3600 x 3600
    rng = np.random.default_rng(5)
    grid = Grid(
        rng.normal(500.0, 50.0, (size, size)).astype(np.float32),
        from_origin(35.0, 32.0, 1.0 / size, 1.0 / size),
    )

    def run() -> object:
        return grid.steep_share(0.2)

    return Workload(run, items=size * size / 1e6, unit="Mpost", params={"grid": size})


def _ortho_workload(ctx: BenchContext, name: str, bands: int, band: Band, seed: int) -> Workload:
    """Orthorectify ``band`` of a 1 m image of ``bands`` bands onto a UTM grid (cubic)."""
    size = 256 if ctx.quick else 1024  # output tile side, pixels
    model = scene_model(scene=SMALL_SCENE)
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 4096, (bands, 1100, 1100), dtype=np.uint16)
    path = f"/vsimem/georeg-bench/{name}.tif"
    src = open_rpc_image(path, model, image)
    dem_t = from_origin(35.20, 31.78, 0.0005, 0.0005)
    dem = rng.normal(400.0, 20.0, (40, 40)).astype(np.float32)
    heights = HeightService.from_dem(Grid(dem, dem_t), None)
    utm = CRS.from_epsg(32636)
    # The full tile spans ~900 m of the ~1 km scene; the quick one keeps 1 m pixels, so
    # both measure the full-resolution path (coarser grids read the image reduced).
    res = 1.0 if ctx.quick else 900.0 / size
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), utm, [35.2055], [31.7745])
    grid = TargetGrid(utm, from_origin(x[0], y[0], res, res), size, size)

    def run() -> object:
        return orthorectify(src, model, heights, grid, method=Resampling.CUBIC, band=band)

    def close() -> None:
        src.close()
        rasterio.shutil.delete(path)

    return Workload(run, items=size * size / 1e6, unit="Mpx", close=close,
                    params={"tile": size, "res": res})  # fmt: skip


@register(
    "geometry.ortho_tile",
    "Orthorectify a 1 m image onto a UTM grid: coordinates, heights, RPC and cubic resampling.",
)
def ortho_tile(ctx: BenchContext) -> Workload:
    return _ortho_workload(ctx, "ortho_tile", 1, 1, seed=4)


@register(
    "geometry.ortho_tile_rgb",
    "geometry.ortho_tile on a pan-sharpened (BGRN) image, matched on the R, G, B luminance.",
)
def ortho_tile_rgb(ctx: BenchContext) -> Workload:
    return _ortho_workload(ctx, "ortho_tile_rgb", 4, (3, 2, 1), seed=6)


@register("geometry.bias_fit", "Affine RPC bias fit with Huber reweighting, 20 000 tie points.")
def bias_fit(ctx: BenchContext) -> Workload:
    n = 2_000 if ctx.quick else 20_000
    model = scene_model()
    lon, lat, h = ground_points(model, n, seed=3)
    truth = RpcBias(line=(12.5, -3.0, 1.5), samp=(-7.25, 0.8, -2.0))
    line, samp = AdjustedRpc(model, truth).ground_to_image(lon, lat, h)
    rng = np.random.default_rng(3)
    line = line + rng.normal(0.0, 0.3, n)
    samp = samp + rng.normal(0.0, 0.3, n)
    line[: n // 20] += 40.0  # 5% outliers, so the reweighting has work to do

    def run() -> object:
        return fit_bias(model, lon, lat, h, line, samp)

    return Workload(run, items=n / 1e3, unit="k points", params={"points": n})


@register(
    "geometry.ortho_coarse",
    "Orthorectify a 0.12 m image onto a 2 m grid: the read comes reduced from overviews.",
)
def ortho_coarse(ctx: BenchContext) -> Workload:
    side = 4096 if ctx.quick else 8192  # image side, pixels; the scene stays ~1 km
    scene = SMALL_SCENE | {
        "line_off": side / 2, "samp_off": side / 2, "line_scale": side / 2, "samp_scale": side / 2,
    }  # fmt: skip
    model = scene_model(scene=scene)
    rng = np.random.default_rng(5)
    image = rng.integers(0, 4096, (1, side, side), dtype=np.uint16)
    path = "/vsimem/georeg-bench/ortho_coarse.tif"
    open_rpc_image(path, model, image).close()
    with rasterio.open(path, "r+") as dst:
        dst.build_overviews([2, 4, 8, 16, 32], rasterio.enums.Resampling.average)
    src = rasterio.open(path)
    dem_t = from_origin(35.20, 31.78, 0.0005, 0.0005)
    heights = HeightService.from_dem(Grid(np.full((40, 40), 400.0, np.float32), dem_t), None)
    utm = CRS.from_epsg(32636)
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), utm, [35.2055], [31.7745])
    grid = TargetGrid(utm, from_origin(x[0], y[0], 2.0, 2.0), 450, 450)

    def run() -> object:
        return orthorectify(src, model, heights, grid)

    def close() -> None:
        src.close()
        rasterio.shutil.delete(path)

    return Workload(run, items=grid.width * grid.height / 1e6, unit="Mpx", close=close,
                    params={"image": side, "grid": 450})  # fmt: skip


def _block_workload(ctx: BenchContext, controlled: bool) -> Workload:
    """The 50-image strip, with control on every image or with tie points only."""
    from georeg.geometry.block import BlockImage, adjust_block  # noqa: PLC0415
    from georeg.geometry.synthetic import block_observations, synthetic_block  # noqa: PLC0415

    n = 6 if ctx.quick else 50
    block = synthetic_block(n, seed=5)
    per_image, per_pair = 300, 200
    on = list(range(n)) if controlled else []
    control, ties, _ = block_observations(block, on, per_image=per_image, per_pair=per_pair,
                                          seed=6)  # fmt: skip
    images = [BlockImage(m, prior_px=10.0) for m in block.vendor]
    given = control if controlled else None

    def run() -> object:
        return adjust_block(images, given, ties)

    params: dict[str, object] = {"images": n, "control_per_image": per_image if on else 0,
                                 "ties_per_pair": per_pair}  # fmt: skip
    return Workload(run, items=n, unit="images", params=params)


@register(
    "geometry.block_adjust",
    "Joint bias adjustment of a 50-image strip: 300 control points per image, 200 tie "
    "points per overlap (SRS NFR-PER-002: 50 images in one solve).",
)
def block_adjust(ctx: BenchContext) -> Workload:
    return _block_workload(ctx, controlled=True)


@register(
    "geometry.block_adjust_relative",
    "The same 50-image strip with no orthophoto: tie points only, held at the vendor's "
    "mean position (the datum).",
)
def block_adjust_relative(ctx: BenchContext) -> Workload:
    return _block_workload(ctx, controlled=False)


@register(
    "geometry.pair_match",
    "Tie points between two overlapping 1000 x 1000 px images: both orthorectified over "
    "their overlap, harmonised and matched (the CPU route's matcher).",
)
def pair_match(ctx: BenchContext) -> Workload:
    from georeg.geometry.synthetic import flat_heights, photograph, synthetic_block  # noqa: PLC0415
    from georeg.matching.route import choose_route  # noqa: PLC0415
    from georeg.pairs import PairImage, match_pair, pair_grid  # noqa: PLC0415

    block = synthetic_block(2, seed=1)
    heights = flat_heights(block.true[0])
    pics = photograph(block.true, block.true[0].height_off, seed=3)
    srcs = [open_rpc_image(f"/vsimem/bench_pair{i}.tif", m, p[np.newaxis])
            for i, (m, p) in enumerate(zip(block.vendor, pics, strict=True))]  # fmt: skip
    a, b = (PairImage(s, m) for s, m in zip(srcs, block.vendor, strict=True))
    grid = pair_grid(a, b, heights)
    if grid is None:
        raise RuntimeError("the synthetic images do not overlap")
    if ctx.quick:  # a quarter of the overlap
        grid = grid.window(Window(0, 0, grid.width // 2, grid.height // 2))
    route = choose_route(ctx.device, "cpu")

    def run() -> object:  # one tile: the overlap is about 540 x 1000 px
        return match_pair(a, b, heights, grid, route)

    def close() -> None:
        for s in srcs:
            s.close()

    params: dict[str, object] = {"overlap": f"{grid.width}x{grid.height}",
                                 "matcher": route.matcher}  # fmt: skip
    return Workload(run, items=grid.width * grid.height / 1e6, unit="Mpx", close=close,
                    params=params)  # fmt: skip


@register(
    "geometry.ortho_export",
    "Orthorectified copy of a 4-band uint16 image, every band at full resolution, as a COG.",
)
def ortho_export(ctx: BenchContext) -> Workload:
    return _ortho_export(ctx, "COG")


@register(
    "geometry.ortho_export_striped",
    "The same orthorectified copy as a striped GeoTIFF with no overviews, for older tools.",
)
def ortho_export_striped(ctx: BenchContext) -> Workload:
    return _ortho_export(ctx, "GeoTIFF-striped")


def _ortho_export(ctx: BenchContext, layout: OrthoFormat) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from georeg.geometry.ortho_export import write_ortho  # noqa: PLC0415

    side = 256 if ctx.quick else 4096  # image side, pixels
    scene = SMALL_SCENE | {
        "line_off": side / 2, "samp_off": side / 2, "line_scale": side / 2, "samp_scale": side / 2,
    }  # fmt: skip
    model = scene_model(scene=scene)
    rng = np.random.default_rng(9)
    tmp = tempfile.TemporaryDirectory(prefix="georeg-bench-")
    folder = Path(tmp.name)
    image = folder / "image.tif"
    open_rpc_image(image, model, rng.integers(0, 4096, (4, side, side), dtype=np.uint16)).close()
    dem_t = from_origin(35.20, 31.78, 0.0005, 0.0005)
    heights = HeightService.from_dem(Grid(np.full((40, 40), 400.0, np.float32), dem_t), None)
    out = folder / "ortho.tif"

    def run() -> object:
        return write_ortho(image, model, heights, out, crs="EPSG:32636", work=folder,
                           layout=layout)  # fmt: skip

    return Workload(run, items=side * side * 4 / 1e6, unit="Mpx", close=tmp.cleanup,
                    params={"image": side, "bands": 4, "layout": layout})  # fmt: skip
