"""QA benchmarks: metrics and grade for one scene.

The grade runs after the solve and again after every fallback rung, on tens of thousands
of tie points, so it must stay a small fraction of the solve.
"""

from __future__ import annotations

import numpy as np
import rasterio.shutil

from georeg.bench.registry import BenchContext, Workload, register
from georeg.qa.grade import GradeInputs, grade
from georeg.qa.metrics import check_error, coverage, residual_pattern


@register("qa.grade_scene", "Check error, coverage, residual pattern and grade for a scene.")
def grade_scene(ctx: BenchContext) -> Workload:
    n = 2_000 if ctx.quick else 20_000
    shape = (30_000, 30_000)
    rng = np.random.default_rng(9)
    line, samp = rng.uniform(0, 30_000, (2, n))
    dx, dy = rng.normal(0.0, 0.6, (2, n))
    check = rng.normal(0.0, 1.0, (2, 400))

    def run() -> object:
        err = check_error(check[0], check[1])
        cov = coverage(line, samp, shape)
        pat = residual_pattern(line, samp, dx, dy, shape)
        return grade(
            GradeInputs(
                solved=True,
                verifier_ce90_m=err.ce90,
                estimated_ce90_m=err.ce90,
                coverage=cov,
                shift_only=False,
                correction_m=6.0,
                vendor_ce90_m=5.0,
                pattern_z=pat.z,
                pattern_m=pat.p90,
            )
        )

    return Workload(run, items=n / 1e3, unit="kpts", params={"points": n})


@register("qa.verify_blocks", "Verifier: GDAL ortho and area matching of check blocks.")
def verify_blocks(ctx: BenchContext) -> Workload:
    from rasterio.crs import CRS  # noqa: PLC0415 (keep suite import light)
    from rasterio.io import MemoryFile  # noqa: PLC0415
    from rasterio.transform import from_origin  # noqa: PLC0415
    from rasterio.warp import transform  # noqa: PLC0415

    from georeg.geometry.height import Grid, HeightService  # noqa: PLC0415
    from georeg.geometry.ortho import TargetGrid, orthorectify  # noqa: PLC0415
    from georeg.geometry.synthetic import (  # noqa: PLC0415
        SMALL_SCENE,
        open_rpc_image,
        scene_model,
        texture,
    )
    from georeg.qa.verify import CheckBlocks, Family, verify  # noqa: PLC0415

    model = scene_model(scene=SMALL_SCENE)
    dem_t = from_origin(35.20, 31.78, 0.0005, 0.0005)
    heights = HeightService.from_dem(Grid(np.full((40, 40), 400.0, np.float32), dem_t), None)
    data = (1000.0 + 400.0 * texture((1000, 1000), seed=3)).astype(np.float32)
    path = "/vsimem/georeg-bench/verify_eo.tif"
    src = open_rpc_image(path, model, data[np.newaxis])
    utm = CRS.from_epsg(32636)
    x, y = transform(CRS.from_epsg(4326), utm, [35.21], [31.77])
    grid = TargetGrid(utm, from_origin(x[0] - 300, y[0] + 300, 1.0, 1.0), 600, 600)
    ortho = orthorectify(src, model, heights, grid).values
    mem = MemoryFile()
    with mem.open(driver="GTiff", width=600, height=600, count=1, dtype="float32",
                  crs=utm, transform=grid.transform) as dst:  # fmt: skip
        dst.write(ortho, 1)
    ref = mem.open()
    size = 64 if ctx.quick else 128
    blocks = CheckBlocks.regular(grid, size=size, spacing=192)

    def run() -> object:
        return verify(
            src, model, heights, ref, blocks, correction=None, family=Family.AREA,
            device=ctx.device,
        )  # fmt: skip

    def close() -> None:
        ref.close()
        mem.close()
        src.close()
        rasterio.shutil.delete(path)

    n = len(blocks.windows)
    return Workload(run, items=n, unit="blocks", close=close, params={"blocks": n, "size": size})


@register("qa.pdf_report", "The per-image PDF report of a 1 km scene: every page and picture.")
def pdf_report(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import rasterio  # noqa: PLC0415
    from rasterio.transform import from_origin  # noqa: PLC0415

    from georeg.geometry.bias import AdjustedRpc, RpcBias, fold_bias  # noqa: PLC0415
    from georeg.geometry.synthetic import (  # noqa: PLC0415
        SMALL_SCENE,
        flat_heights,
        open_rpc_image,
        scene_model,
        texture,
    )
    from georeg.parsers.rpc_write import rpc_to_rpb  # noqa: PLC0415
    from georeg.qa import pdf  # noqa: PLC0415

    model = scene_model(scene=SMALL_SCENE)
    tmp = tempfile.TemporaryDirectory(prefix="georeg-bench-")
    share = Path(tmp.name)
    data = (1000.0 + 2000.0 * texture((1000, 1000), seed=4)).astype(np.uint16)
    open_rpc_image(share / "eo.tif", model, data[np.newaxis]).close()
    corrected = fold_bias(AdjustedRpc(model, RpcBias(line=(3.0, 0.5, 0.0)))).model
    (share / "eo.RPB").write_text(rpc_to_rpb(corrected), encoding="ascii")
    dem = flat_heights(model).grid
    with rasterio.open(share / "dem.tif", "w", driver="GTiff", width=dem.values.shape[1],
                       height=dem.values.shape[0], count=1, dtype="float32", crs="EPSG:4326",
                       transform=dem.transform) as dst:  # fmt: skip
        dst.write(dem.values, 1)
    ortho = (texture((800, 800), seed=5) * 255).astype(np.uint8)
    with rasterio.open(share / "ortho.tif", "w", driver="GTiff", width=800, height=800,
                       count=1, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(model.lon_off - 0.007, model.lat_off + 0.006,
                                             1.75e-5, 1.5e-5)) as dst:  # fmt: skip
        dst.write(ortho, 1)
    rng = np.random.default_rng(6)
    lon = model.lon_off + rng.uniform(-0.004, 0.004, 400)
    lat = model.lat_off + rng.uniform(-0.004, 0.004, 400)
    histogram = {"edges_m": [0, 0.25, 0.5], "counts": [300, 100]}
    qa = {"grade": "B", "ce90_m": 1.2, "target_ce90_m": 3.0, "gsd_m": 1.0,
          "verifier": {"family": "classical", "possible": True, "check_blocks": 25},
          "check_blocks": [{"lon": float(x), "lat": float(y), "east_m": 0.4, "north_m": -0.3,
                            "rejected": False} for x, y in zip(lon[:25], lat[:25], strict=True)],
          "tie_sample": [[float(x), float(y), 0.2, True] for x, y in zip(lon, lat, strict=True)],
          "tie_stats": {"count": 400, "kept": 400, "cells": 16, "cells_total": 16,
                        "hull_ratio": 0.8, "grid": [[25] * 4] * 4,
                        "residual_m": {"mean": 0.2, "median": 0.2, "rmse": 0.2, "p90": 0.3,
                                       "max": 0.5, "histogram": histogram}}}  # fmt: skip
    f = pdf.Inputs(image=share / "eo.tif", supplier_rpc=None, corrected_rpc=share / "eo.RPB",
                   after_image=share / "eo.tif", ortho=share / "ortho.tif",
                   dem=(share / "dem.tif",), geoid=None)  # fmt: skip
    reports = 1 if ctx.quick else 3

    def run() -> object:
        return [len(pdf.build(qa, f, unit="eo")) for _ in range(reports)]

    return Workload(run, items=reports, unit="reports", close=tmp.cleanup,
                    params={"reports": reports, "close_ups": pdf.CLOSE_UPS})  # fmt: skip
