from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import rasterio
import rasterio.warp
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin
from rasterio.warp import Resampling as GdalResampling

from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import (
    Resampling,
    TargetGrid,
    ground_coordinates,
    orthorectify,
    resample,
)
from georeg.geometry.synthetic import SMALL_SCENE, scene_model
from georeg.parsers.rpc import rpc_to_gdal_metadata

MODEL = scene_model(scene=SMALL_SCENE)
UTM36N = CRS.from_epsg(32636)
SIZE = 1000

# Terrain: a 200 m slope across the scene, ellipsoidal heights (no geoid).
DEM_T = from_origin(35.20, 31.78, 0.0005, 0.0005)
_lon = DEM_T.c + (np.arange(40) + 0.5) * DEM_T.a
_lat = DEM_T.f + (np.arange(40) + 0.5) * DEM_T.e
DEM = 400.0 + 10000.0 * (_lon[np.newaxis, :] - 35.21) + 5000.0 * (_lat[:, np.newaxis] - 31.77)
HEIGHTS = HeightService.from_dem(Grid(DEM.astype(np.float32), DEM_T), None)


def _utm_grid(width: int = 300, height: int = 280, res: float = 1.0) -> TargetGrid:
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), UTM36N, [35.2085], [31.7725])
    return TargetGrid(UTM36N, from_origin(x[0], y[0], res, res), width, height)


def _image(path: Path, data: np.ndarray) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver="GTiff", width=SIZE, height=SIZE,
                           count=data.shape[0], dtype=data.dtype,
                           rpcs=rasterio.rpc.RPC.from_gdal(rpc_to_gdal_metadata(MODEL))
                           ) as dst:  # fmt: skip
            dst.write(data)
    return path


def _open(path: Path) -> rasterio.io.DatasetReader:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return rasterio.open(path)


@pytest.fixture(scope="module")
def ramps(tmp_path_factory: pytest.TempPathFactory) -> Path:
    rows, cols = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    return _image(tmp_path_factory.mktemp("img") / "ramps.tif", np.stack([rows, cols]))


def _direct_image_coords(grid: TargetGrid) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel PROJ transform, heights and RPC: the slow, obvious way."""
    c, r = np.meshgrid(np.arange(grid.width) + 0.5, np.arange(grid.height) + 0.5)
    x, y = grid.transform @ (c, r)
    lon, lat = rasterio.warp.transform(UTM36N, CRS.from_epsg(4326), x.ravel(), y.ravel())
    lon = np.asarray(lon).reshape(x.shape)
    lat = np.asarray(lat).reshape(x.shape)
    return MODEL.ground_to_image(lon, lat, HEIGHTS.heights(lon, lat))


@pytest.mark.parametrize("method", list(Resampling))
def test_ramps_recover_image_coordinates(ramps: Path, method: Resampling) -> None:
    """Bilinear and Keys cubic both reproduce linear ramps exactly."""
    grid = _utm_grid()
    with _open(ramps) as src:
        line_img = orthorectify(src, MODEL, HEIGHTS, grid, band=1, method=method)
        samp_img = orthorectify(src, MODEL, HEIGHTS, grid, band=2, method=method)
    assert line_img.valid.all()
    np.testing.assert_allclose(line_img.values, line_img.line, atol=2e-3)
    np.testing.assert_allclose(samp_img.values, samp_img.samp, atol=2e-3)


def test_coarse_lattice_matches_per_pixel_projection() -> None:
    grid = _utm_grid(width=301, height=97)  # neither a multiple of the step
    lon, lat = ground_coordinates(grid, step=32)
    line, samp = MODEL.ground_to_image(lon, lat, HEIGHTS.heights(lon, lat))
    d_line, d_samp = _direct_image_coords(grid)
    np.testing.assert_allclose(line, d_line, atol=1e-4)
    np.testing.assert_allclose(samp, d_samp, atol=1e-4)


def test_geographic_grid_is_exact() -> None:
    grid = TargetGrid(CRS.from_epsg(4326), from_origin(35.208, 31.772, 1e-5, 1e-5), 50, 40)
    lon, lat = ground_coordinates(grid)
    assert lon[0, 0] == pytest.approx(35.208 + 0.5e-5)
    assert lat[-1, 0] == pytest.approx(31.772 - 39.5e-5)


def test_agrees_with_gdal_warp(tmp_path: Path) -> None:
    """GDAL's warper is the verifier's independent orthorectification."""
    rng = np.random.default_rng(5)
    tex = rng.normal(0, 1, (SIZE // 8 + 2, SIZE // 8 + 2))
    smooth = np.kron(tex, np.ones((8, 8)))[:SIZE, :SIZE]
    smooth = (1000 + 100 * smooth).astype(np.float32)
    # Box-blur so bilinear differences between implementations stay small.
    k = np.ones(5) / 5
    smooth = np.apply_along_axis(np.convolve, 0, smooth, k, "same")
    smooth = np.apply_along_axis(np.convolve, 1, smooth, k, "same").astype(np.float32)
    img = _image(tmp_path / "tex.tif", smooth[np.newaxis])
    dem = tmp_path / "dem.tif"
    with rasterio.open(dem, "w", driver="GTiff", width=40, height=40, count=1,
                       dtype="float32", crs="EPSG:4326", transform=DEM_T) as dst:  # fmt: skip
        dst.write(DEM.astype(np.float32), 1)
    grid = _utm_grid()
    gdal = np.full((grid.height, grid.width), np.nan, np.float32)
    with _open(img) as src:
        ours = orthorectify(src, MODEL, HEIGHTS, grid)
        rasterio.warp.reproject(
            rasterio.band(src, 1), gdal, rpcs=src.rpcs, dst_crs=UTM36N,
            dst_transform=grid.transform, resampling=GdalResampling.bilinear,
            dst_nodata=np.nan, RPC_DEM=str(dem), RPC_DEMINTERPOLATION="bilinear",
        )  # fmt: skip
    both = ours.valid & np.isfinite(gdal)
    assert both.mean() > 0.95
    diff = np.abs(ours.values[both] - gdal[both])
    # Values span about +-30 around 1000; a 0.1 px offset would show as ~1.
    assert np.median(diff) < 0.05
    assert np.percentile(diff, 99) < 0.5


def test_partly_outside_is_invalid(ramps: Path) -> None:
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), UTM36N, [35.2105], [31.7725])
    grid = TargetGrid(UTM36N, from_origin(x[0], y[0], 2.0, 2.0), 300, 100)
    with _open(ramps) as src:
        res = orthorectify(src, MODEL, HEIGHTS, grid)
    assert 0 < res.valid.mean() < 1
    assert np.isnan(res.values[~res.valid]).all()
    inside = (res.line >= 0) & (res.line <= SIZE - 1) & (res.samp >= 0) & (res.samp <= SIZE - 1)
    np.testing.assert_array_equal(res.valid, inside)


def test_fully_outside_reads_nothing(ramps: Path) -> None:
    with _open(ramps) as src:
        values, valid = resample(src, np.full((3, 3), -50.0), np.full((3, 3), -50.0))
        assert not valid.any()
        values, valid = resample(src, np.full((2, 2), np.nan), np.zeros((2, 2)))
        assert not valid.any()
        assert np.isnan(values).all()


def test_nodata_pixels_are_invalid(tmp_path: Path) -> None:
    data = np.ones((1, SIZE, SIZE), np.float32)
    data[0, 400:600, 400:600] = np.nan
    img = _image(tmp_path / "holes.tif", data)
    line = np.array([[500.0, 100.0]])
    samp = np.array([[500.0, 100.0]])
    with _open(img) as src:
        values, valid = resample(src, line, samp, method=Resampling.CUBIC)
    assert valid.tolist() == [[False, True]]
    assert values[0, 1] == pytest.approx(1.0)


def test_cubic_at_the_image_edge(ramps: Path) -> None:
    line = np.array([[0.0, 999.0, 0.3]])
    samp = np.array([[0.0, 999.0, 998.7]])
    with _open(ramps) as src:
        values, valid = resample(src, line, samp, band=1, method=Resampling.CUBIC)
    assert valid.all()
    assert values[0, 0] == pytest.approx(0.0, abs=1e-4)
    assert values[0, 1] == pytest.approx(999.0, abs=1e-3)


def test_argument_checks() -> None:
    with pytest.raises(ValueError, match="at least one pixel"):
        TargetGrid(UTM36N, from_origin(0, 0, 1, 1), 0, 5)
    with pytest.raises(ValueError, match="step"):
        ground_coordinates(_utm_grid(), step=0)


@settings(max_examples=50, deadline=None)
@given(
    st.lists(st.floats(0.0, SIZE - 1.0), min_size=2, max_size=2),
    st.sampled_from(list(Resampling)),
)
def test_ramps_property(ramps: Path, pos: list[float], method: Resampling) -> None:
    """Both methods reproduce linear ramps inside the image.

    Cubic replicates the edge pixel, so it is exact only a pixel or more from the edge.
    """
    if method == Resampling.CUBIC:
        pos = [min(max(p, 1.0), SIZE - 2.0) for p in pos]
    line = np.array([[pos[0]]])
    samp = np.array([[pos[1]]])
    with _open(ramps) as src:
        rows, valid = resample(src, line, samp, band=1, method=method)
        cols, _ = resample(src, line, samp, band=2, method=method)
    assert valid.all()
    assert rows[0, 0] == pytest.approx(pos[0], abs=2e-3)
    assert cols[0, 0] == pytest.approx(pos[1], abs=2e-3)


def test_method_by_name(ramps: Path) -> None:
    line = np.array([[10.25]])
    samp = np.array([[10.75]])
    with _open(ramps) as src:
        by_name = resample(src, line, samp, method="cubic")  # type: ignore[arg-type]
        by_enum = resample(src, line, samp, method=Resampling.CUBIC)
        np.testing.assert_array_equal(by_name[0], by_enum[0])
        with pytest.raises(ValueError, match="nearest"):
            resample(src, line, samp, method="nearest")  # type: ignore[arg-type]


@pytest.mark.parametrize("method", list(Resampling))
def test_pixel_centre_next_to_nodata_is_valid(tmp_path: Path, method: Resampling) -> None:
    data = np.full((1, SIZE, SIZE), 7.0, np.float32)
    data[0, 101, :] = np.nan
    data[0, SIZE - 2, :] = np.nan
    img = _image(tmp_path / "row.tif", data)
    line = np.array([[100.0, SIZE - 1.0]])
    samp = np.array([[50.0, 50.0]])
    with _open(img) as src:
        values, valid = resample(src, line, samp, method=method)
    assert valid.all()
    np.testing.assert_allclose(values, 7.0)


def test_lattice_across_the_antimeridian() -> None:
    utm60 = CRS.from_epsg(32660)
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), utm60, [179.99], [-17.0])
    grid = TargetGrid(utm60, from_origin(x[0], y[0], 10.0, 10.0), 301, 40)
    lon, _ = ground_coordinates(grid, step=32)
    c, r = np.meshgrid(np.arange(grid.width) + 0.5, np.arange(grid.height) + 0.5)
    gx, gy = grid.transform @ (c, r)
    d_lon, _ = rasterio.warp.transform(utm60, CRS.from_epsg(4326), gx.ravel(), gy.ravel())
    d_lon = np.asarray(d_lon).reshape(gx.shape)
    assert (lon < 0).any()
    assert (lon > 0).any()
    diff = (lon - d_lon + 180.0) % 360.0 - 180.0
    assert np.abs(diff).max() < 1e-8  # ~1 mm; without unwrapping it is ~360
