"""High relief: a steep, off-nadir scene registers with an exact DEM, and the grade catches
a DEM height error, which moves the image by dh * tan(incidence)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
import rasterio.warp
from rasterio.crs import CRS
from rasterio.transform import from_origin

from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import TargetGrid, orthorectify
from georeg.geometry.rpc import RpcModel
from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model, texture
from georeg.matching import route as route_mod
from georeg.pipeline import RegisterParams, RegisterResult, open_image, register
from georeg.qa.grade import Grade


@pytest.fixture(autouse=True)
def _no_route_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default route and matcher (with its fallback), whatever the shell sets."""
    monkeypatch.delenv(route_mod.ENV_VAR, raising=False)
    monkeypatch.delenv(route_mod.MATCHER_ENV_VAR, raising=False)


#: DEM posts of about 50 m over the 1 km scene; 700 m of relief.
DEM_T = from_origin(35.20, 31.78, 0.0005, 0.0005)
_i, _j = np.mgrid[0:40, 0:40] / 40.0
RELIEF = (950.0 + 350.0 * np.sin(2 * np.pi * (1.3 * _i + 0.4 * _j))
          * np.cos(2 * np.pi * (0.9 * _j - 0.3 * _i))).astype(np.float32)  # fmt: skip
INCIDENCE_DEG = 30.0
PARAMS = RegisterParams(tile_px=512, block_px=128, block_spacing_px=400, buffer_m=20.0)


def _model() -> RpcModel:
    """A 1 m GSD scene viewed across-track at INCIDENCE_DEG."""
    m = scene_model(scene=SMALL_SCENE | {"height_off": 950.0, "height_scale": 450.0})
    c = m.coeffs.copy()
    c[3, 2] = math.tan(math.radians(INCIDENCE_DEG)) * m.height_scale / m.samp_scale
    return m.with_coeffs(c)


@pytest.fixture(scope="module")
def steep_scene(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, RpcModel]:
    """(biased image, orthophoto from the true model over the true DEM, vendor model)."""
    d = tmp_path_factory.mktemp("terrain")
    true = _model()
    vendor = dataclasses.replace(true, line_off=true.line_off + 3.0, samp_off=true.samp_off - 2.0)
    data = (1000.0 + 400.0 * texture((1000, 1000), seed=5)).astype(np.float32)
    open_rpc_image(d / "true.tif", true, data[None]).close()
    open_rpc_image(d / "eo.tif", vendor, data[None]).close()
    utm = CRS.from_epsg(32636)
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), utm, [35.21], [31.77])
    grid = TargetGrid(utm, from_origin(x[0] - 600, y[0] + 600, 1.0, 1.0), 1200, 1200)
    with open_image(d / "true.tif") as src:
        ortho = orthorectify(src, true, HeightService.from_dem(Grid(RELIEF, DEM_T), None), grid)
    profile = {"driver": "GTiff", "width": 1200, "height": 1200, "count": 1, "dtype": "float32"}
    with rasterio.open(d / "ref.tif", "w", crs=utm, transform=grid.transform, nodata=np.nan,
                       **profile) as dst:  # fmt: skip
        dst.write(ortho.values, 1)
    return d / "eo.tif", d / "ref.tif", vendor


def _register(scene: tuple[Path, Path, RpcModel], dem_error_m: float) -> RegisterResult:
    """Register the steep scene with a smooth DEM height error of +-dem_error_m."""
    img, ref, vendor = scene
    error = dem_error_m * np.sin(2 * np.pi * (2.1 * _i - 1.7 * _j))
    heights = HeightService.from_dem(Grid((RELIEF + error).astype(np.float32), DEM_T), None)
    return register(img, ref, heights, vendor, vendor_ce90_m=10.0, route="cpu", params=PARAMS)


def test_exact_dem_grades_a(steep_scene: tuple[Path, Path, RpcModel]) -> None:
    r = _register(steep_scene, 0.0)
    assert r.grade.grade is Grade.A, r.grade.reasons
    assert r.verify is not None
    assert r.verify.error.ce90 < 0.1


def test_dem_error_is_graded_down(steep_scene: tuple[Path, Path, RpcModel]) -> None:
    """15 m * tan(30 deg) is 8.7 m at the worst: well past the 3 m target, and graded so."""
    r = _register(steep_scene, 15.0)
    assert r.grade.grade >= Grade.B
    assert r.verify is not None
    assert r.verify.error.ce90 > PARAMS.grade.target_m
    # The default fails here, so the fallback was run too: matching cannot fix the DEM.
    assert "was also run" in r.warnings[-1]
