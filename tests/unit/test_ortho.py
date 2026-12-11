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
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling as GdalResampling
from rasterio.windows import Window

from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import (
    Resampling,
    TargetGrid,
    ground_coordinates,
    orthorectify,
    read_band,
    resample,
)
from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model
from georeg.preprocess.radiometry import luminance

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
    open_rpc_image(path, MODEL, data).close()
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
        by_name = resample(src, line, samp, method="cubic")
        by_enum = resample(src, line, samp, method=Resampling.CUBIC)
        np.testing.assert_array_equal(by_name[0], by_enum[0])
        with pytest.raises(ValueError, match="nearest"):
            resample(src, line, samp, method="nearest")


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


# ---------------------------------------------------------------- reduced reads


@pytest.mark.parametrize(("res", "k"), [(1.0, 1), (2.5, 2), (5.0, 4), (9.0, 8)])
def test_coarse_grids_read_the_image_reduced(
    ramps: Path, res: float, k: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a ramp, the reduced read still lands each value on the right image position."""
    from georeg.geometry import ortho  # noqa: PLC0415

    shapes: list[object] = []
    real = ortho.read_band

    def spy(*args: object, **kw: object) -> object:
        shapes.append(kw.get("out_shape"))
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(ortho, "read_band", spy)
    grid = _utm_grid(int(300 / res), int(280 / res), res)
    with _open(ramps) as src:
        line, samp = MODEL.ground_to_image(*ground_coordinates(grid), 500.0)
        assert ortho.decimation(line, samp) == k
        values, valid = resample(src, line, samp)
    assert valid.mean() > 0.9
    np.testing.assert_allclose(values[valid], line[valid], atol=0.05 * k)
    assert (shapes[0] is None) == (k == 1)


def test_decimation_edge_cases() -> None:
    from georeg.geometry.ortho import decimation  # noqa: PLC0415

    assert decimation(np.zeros((1, 5)), np.zeros((1, 5))) == 1
    assert decimation(np.full((4, 4), np.nan), np.full((4, 4), np.nan)) == 1
    rows, cols = np.mgrid[0:64, 0:64].astype(np.float64)
    assert decimation(rows * 3.0, cols * 3.0) == 2
    assert decimation(rows * 0.5, cols * 0.5) == 1
    assert decimation(rows * 16.0, cols * 40.0) == 16  # the finer axis decides


def test_reduced_read_keeps_nodata_exact(tmp_path: Path) -> None:
    data = np.full((1, SIZE, SIZE), 500.0, np.float32)
    data[:, :, :300] = 0.0
    with _open(_image(tmp_path / "collar.tif", data)) as src:
        grid = _utm_grid(60, 56, 5.0)
        line, samp = MODEL.ground_to_image(*ground_coordinates(grid), 500.0)
        values, valid = resample(src, line, samp, nodata=0.0)
    # Nearest-neighbour reduction: every valid value is the image value, none blended.
    assert valid.any()
    np.testing.assert_array_equal(values[valid], 500.0)
    assert not valid[samp < 280].any()


@pytest.mark.parametrize("collar", [False, True])
def test_reduced_read_from_overviews(tmp_path: Path, collar: bool) -> None:
    """Overview pixels land on the right positions; partly masked ones are not data."""
    rows = np.mgrid[0:SIZE, 0:SIZE][0].astype(np.float32) + 1.0  # off the no-data value 0
    path = tmp_path / "ovr.tif"
    if collar:
        rows[:, :301] = 0.0
    _image(path, rows[np.newaxis])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "r+") as dst:
            if collar:
                dst.nodata = 0.0
            dst.build_overviews([2, 4, 8, 16], rasterio.enums.Resampling.average)
    # An origin off the 8-pixel lattice, so the read window must be aligned.
    grid = _utm_grid(33, 31, 9.0)
    grid = TargetGrid(grid.crs, grid.transform @ Affine.translation(0.37, 0.61), 33, 31)
    with _open(path) as src:
        line, samp = MODEL.ground_to_image(*ground_coordinates(grid), 500.0)
        values, valid = resample(src, line, samp)
    assert valid.mean() > (0.5 if collar else 0.9)
    np.testing.assert_allclose(values[valid], line[valid] + 1.0, atol=0.3)
    if collar:
        assert not valid[samp < 300].any()


def test_read_band_of_a_colour_image(tmp_path: Path) -> None:
    """(r, g, b) is read as the luminance of the three, NaN where any band is invalid."""
    rng = np.random.default_rng(0)
    data = rng.uniform(100, 200, (4, 6, 6)).astype(np.float32)
    data[0, 2, 3] = 0.0  # no-data in the blue band (band 1)
    path = tmp_path / "bgrn.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver="GTiff", width=6, height=6, count=4,
                           dtype="float32") as dst:  # fmt: skip
            dst.write(data)
        with rasterio.open(path) as src:
            got = read_band(src, (3, 2, 1), Window(0, 0, 6, 6), nodata=0.0)
            one = read_band(src, 3, Window(0, 0, 6, 6), nodata=0.0)
    want = luminance(data[[2, 1, 0]])
    assert np.isnan(got[2, 3])
    ok = np.ones((6, 6), bool)
    ok[2, 3] = False
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-6)
    np.testing.assert_array_equal(one, data[2])


def test_overviews_that_do_not_match_the_image_are_not_used(tmp_path: Path) -> None:
    """An external overview of zeros (as a Cartosat-3 sample's .rrd reads) is ignored:
    reduced reads would otherwise come back empty."""
    from georeg.geometry import ortho as ortho_mod  # noqa: PLC0415

    rng = np.random.default_rng(1)
    data = (1000 + 300 * rng.random((1, 256, 256))).astype(np.uint16)
    good, bad = tmp_path / "good.tif", tmp_path / "bad.tif"
    profile = {"driver": "GTiff", "width": 256, "height": 256, "count": 1, "dtype": "uint16",
               "nodata": 0}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        for path in (good, bad):
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(data)
        with rasterio.open(good, "r+") as dst:
            dst.build_overviews([2, 4], GdalResampling.average)
        # An external overview of the right size whose pixels are all zero (no data).
        with rasterio.open(str(bad) + ".ovr", "w", driver="GTiff", width=128, height=128,
                           count=1, dtype="uint16") as dst:  # fmt: skip
            dst.write(np.zeros((1, 128, 128), np.uint16))
        with rasterio.open(good) as g, rasterio.open(bad) as b:
            assert b.overviews(1) == [2]
            assert ortho_mod.overviews_agree(g)
            assert not ortho_mod.overviews_agree(b)
            line, samp = np.meshgrid(np.arange(0, 256, 4.0), np.arange(0, 256, 4.0), indexing="ij")
            values, valid = resample(b, line, samp)  # decimated: would read the overview
            assert valid[2:-2, 2:-2].all()
            assert np.nanmean(values) > 900


def test_overviews_are_checked_at_every_level_and_off_centre(tmp_path: Path) -> None:
    """A bad overview past the first level is found, and so is one under an image whose
    centre has no data; a file rewritten at the same path is checked again."""
    from georeg.geometry import ortho as ortho_mod  # noqa: PLC0415

    rng = np.random.default_rng(2)
    data = (1000 + 300 * rng.random((1, 256, 256))).astype(np.uint16)
    hole = data.copy()
    hole[:, 64:192, 64:192] = 0  # no data at the centre
    profile = {"driver": "GTiff", "width": 256, "height": 256, "count": 1, "dtype": "uint16",
               "nodata": 0}  # fmt: skip
    deep, centre = tmp_path / "deep.tif", tmp_path / "centre.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(deep, "w", **profile) as dst:
            dst.write(data)
            dst.build_overviews([2, 4], GdalResampling.average)
        with rasterio.open(deep, "r+", overview_level=1) as ov:  # zero the 4x overview only
            assert ov.shape == (64, 64)
            ov.write(np.zeros((1, 64, 64), np.uint16))
        with rasterio.open(centre, "w", **profile) as dst:
            dst.write(hole)
        with rasterio.open(str(centre) + ".ovr", "w", driver="GTiff", width=128, height=128,
                           count=1, dtype="uint16") as dst:  # fmt: skip
            dst.write(np.zeros((1, 128, 128), np.uint16))
        with rasterio.open(deep) as d, rasterio.open(centre) as c:
            assert d.overviews(1) == [2, 4]
            assert not ortho_mod.overviews_agree(d)
            assert not ortho_mod.overviews_agree(c)


def test_nearest_overviews_of_a_detailed_image_are_trusted(tmp_path: Path) -> None:
    """Nearest-neighbour overviews differ from block means by design; they are not bad."""
    from georeg.geometry import ortho as ortho_mod  # noqa: PLC0415

    noise = np.random.default_rng(2).integers(1, 4000, (1, 1024, 1024)).astype(np.uint16)
    path = tmp_path / "nearest.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver="GTiff", width=1024, height=1024, count=1,
                           dtype="uint16", nodata=0) as dst:  # fmt: skip
            dst.write(noise)
            dst.build_overviews([2, 4], GdalResampling.nearest)
        with rasterio.open(path) as src:
            assert ortho_mod.overviews_agree(src)
