from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import Affine, from_origin

from georeg.geometry.height import Grid, HeightService, read_geoid, read_grid


def _plane(transform: Affine, rows: int, cols: int, *abc: float) -> np.ndarray:
    """Values a + b*lon + c*lat at pixel centres."""
    a, b, c = abc
    lon = transform.c + (np.arange(cols) + 0.5) * transform.a
    lat = transform.f + (np.arange(rows) + 0.5) * transform.e
    return (a + b * lon[np.newaxis, :] + c * lat[:, np.newaxis]).astype(np.float32)


T = from_origin(35.0, 32.0, 0.01, 0.01)  # 100 x 100 posts over 35-36 E, 31-32 N
PLANE = Grid(_plane(T, 100, 100, 500.0, 20.0, -30.0), T)


def _write(path: Path, values: np.ndarray, transform: Affine, crs: str = "EPSG:4326",
           nodata: float | None = None) -> Path:  # fmt: skip
    with rasterio.open(path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0],
                       count=1, dtype=values.dtype, crs=crs, transform=transform,
                       nodata=nodata) as dst:  # fmt: skip
        dst.write(values, 1)
    return path


# ---------------------------------------------------------------- Grid


@settings(max_examples=50, deadline=None)
@given(lon=st.floats(35.005, 35.995), lat=st.floats(31.005, 31.995))
def test_bilinear_is_exact_on_planes(lon: float, lat: float) -> None:
    h = PLANE.sample(lon, lat)
    assert float(h) == pytest.approx(500.0 + 20.0 * lon - 30.0 * lat, abs=2e-4)


def test_pixel_centres_return_post_values() -> None:
    v = PLANE.sample(35.005 + 0.01 * 7, 32.0 - 0.005 - 0.01 * 3)
    assert float(v) == pytest.approx(float(PLANE.values[3, 7]), abs=1e-4)


def test_outside_and_half_pixel_border_is_nan() -> None:
    h = PLANE.sample([34.9, 35.001, 36.5, 35.5, np.nan], [31.5, 31.5, 31.5, 30.0, 31.5])
    assert np.isnan(h).all()


def test_last_post_is_inside() -> None:
    assert np.isfinite(PLANE.sample(35.995, 31.005))


def test_nodata_neighbours_give_nan() -> None:
    v = PLANE.values.copy()
    v[50, 50] = np.nan
    g = Grid(v, T)
    lon = 35.005 + 0.01 * 50
    lat = 32.0 - 0.005 - 0.01 * 50
    assert np.isnan(g.sample(lon + 0.004, lat))
    assert np.isfinite(g.sample(lon + 0.02, lat))


def test_shape_is_broadcast() -> None:
    lon = np.linspace(35.1, 35.9, 4)
    out = PLANE.sample(lon[np.newaxis, :], np.array([[31.2], [31.5], [31.8]]))
    assert out.shape == (3, 4)


def test_wrapping_grid_interpolates_across_antimeridian() -> None:
    t = from_origin(-180.0, 90.0, 1.0, 1.0)
    lon = -180.0 + np.arange(360) + 0.5
    v = np.tile(np.cos(np.radians(lon)).astype(np.float32), (180, 1))
    g = Grid(v, t, wrap_lon=True)
    # 179.9 E lies between the last post (179.5) and the first (-179.5).
    assert float(g.sample(179.9, 0.0)) == pytest.approx(np.cos(np.radians(179.5)), abs=1e-6)
    assert float(g.sample(-179.9, 0.0)) == pytest.approx(np.cos(np.radians(179.5)), abs=1e-6)
    assert float(g.sample(540.2, 0.0)) == pytest.approx(float(g.sample(180.2, 0.0)), abs=1e-6)


def test_wrapping_grid_first_post_stays_in_bounds() -> None:
    # (lon - x0) / dx - 0.5 is a tiny negative here, and fx % cols rounds up to cols.
    a = 1 / 24
    t = Affine(a, 0, -180 - a / 2, 0, -a, 90.0)
    v = np.zeros((3, 8640), np.float32)
    v[:, 0] = 7.0
    v[2, :] = 99.0
    g = Grid(v, t, wrap_lon=True)
    lon = np.nextafter(-180.0, -np.inf)
    assert float(g.sample(lon, 90.0 - a / 2)) == pytest.approx(7.0)


def test_grid_leaves_callers_array_writable() -> None:
    v = np.zeros((4, 4), np.float32)
    Grid(v, T)
    v[0, 0] = 1.0


def test_single_row_grid() -> None:
    g = Grid(np.array([[1.0, 3.0]], np.float32), from_origin(0.0, 1.0, 1.0, 1.0))
    assert float(g.sample(1.0, 0.5)) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("values", "transform", "message"),
    [
        (np.zeros((2, 2), np.float64), T, "float32"),
        (np.zeros(4, np.float32), T, "2-D"),
        (np.zeros((2, 2), np.float32), Affine(0.01, 0.001, 35, 0, -0.01, 32), "north-up"),
        (np.zeros((2, 2), np.float32), Affine(0.01, 0, 35, 0, 0.01, 32), "north-up"),
    ],
)
def test_grid_validation(values: np.ndarray, transform: Affine, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Grid(values, transform)


def test_grid_is_read_only_and_contiguous() -> None:
    g = Grid(np.zeros((4, 6), np.float32)[:, ::2], T)
    assert g.values.flags.c_contiguous
    with pytest.raises(ValueError, match="read-only"):
        g.values[0, 0] = 1.0


# ---------------------------------------------------------------- files


def test_read_grid_merges_tiles(tmp_path: Path) -> None:
    t_w = from_origin(35.0, 32.0, 0.01, 0.01)
    t_e = from_origin(36.0, 32.0, 0.01, 0.01)
    a = _write(tmp_path / "w.tif", _plane(t_w, 100, 100, 500, 20, -30), t_w)
    b = _write(tmp_path / "e.tif", _plane(t_e, 100, 100, 500, 20, -30), t_e)
    g = read_grid([a, b], (35.8, 31.2, 36.2, 31.8))
    lon = np.array([35.85, 35.999, 36.0, 36.15])
    np.testing.assert_allclose(g.sample(lon, 31.5), 500 + 20 * lon - 30 * 31.5, atol=2e-4)


def test_read_grid_keeps_source_posts_for_unaligned_bounds(tmp_path: Path) -> None:
    p = _write(tmp_path / "a.tif", _plane(T, 100, 100, 500, 20, -30), T)
    g = read_grid([p], (35.2037, 31.2041, 35.7963, 31.7959))
    lon = np.array([35.205, 35.4085, 35.79])
    np.testing.assert_allclose(g.sample(lon, 31.5), 500 + 20 * lon - 30 * 31.5, atol=2e-4)


def test_read_grid_nodata_becomes_nan(tmp_path: Path) -> None:
    v = _plane(T, 100, 100, 1, 0, 0)
    v[40:60, 40:60] = -32767
    p = _write(tmp_path / "d.tif", v, T, nodata=-32767)
    g = read_grid([p], (35.2, 31.2, 35.8, 31.8))
    assert np.isnan(g.sample(35.5, 31.5))
    assert float(g.sample(35.3, 31.3)) == pytest.approx(1.0)


def test_read_grid_rejects_projected_and_empty(tmp_path: Path) -> None:
    p = _write(tmp_path / "utm.tif", np.zeros((4, 4), np.float32),
               from_origin(500000, 3500000, 30, 30), crs="EPSG:32636")  # fmt: skip
    with pytest.raises(ValueError, match=r"utm\.tif: expected geographic"):
        read_grid([p], (0, 0, 1, 1))
    with pytest.raises(ValueError, match="no rasters"):
        read_grid([], (0, 0, 1, 1))


@pytest.mark.parametrize("extra_column", [False, True])
def test_read_geoid_wraps(tmp_path: Path, extra_column: bool) -> None:
    step = 0.5
    cols = 720 + extra_column
    x0 = -180.0 - (step / 2 if extra_column else 0.0)
    t = from_origin(x0, 90.0, step, step)
    p = _write(tmp_path / "geoid.tif", np.full((360, cols), 30.0, np.float32), t)
    g = read_geoid(p)
    assert g.wrap_lon
    assert g.values.shape == (360, 720)
    assert float(g.sample(179.99, 10.0)) == pytest.approx(30.0)


@pytest.mark.parametrize(
    ("bounds", "wraps"), [((10.0, 5.0, 11.0, 6.0), False), ((179.5, 5.0, 180.0, 6.0), True)]
)
def test_read_geoid_window(tmp_path: Path, bounds: tuple[float, ...], wraps: bool) -> None:
    t = from_origin(-180.0, 90.0, 0.5, 0.5)
    p = _write(tmp_path / "geoid.tif", _plane(t, 360, 720, 30.0, 0.01, 0.02), t)
    g = read_geoid(p, (bounds[0], bounds[1], bounds[2], bounds[3]))
    assert g.wrap_lon is wraps
    assert (g.values.size < 360 * 720) is not wraps
    lon, lat = bounds[0] + 0.1, bounds[1] + 0.4
    assert float(g.sample(lon, lat)) == pytest.approx(30.0 + 0.01 * lon + 0.02 * lat, abs=1e-4)


def test_read_regional_geoid_does_not_wrap(tmp_path: Path) -> None:
    p = _write(tmp_path / "regional.tif", np.zeros((10, 10), np.float32), T)
    assert not read_geoid(p).wrap_lon


# ---------------------------------------------------------------- HeightService


def test_height_service_adds_geoid(tmp_path: Path) -> None:
    dem = _write(tmp_path / "dem.tif", _plane(T, 100, 100, 500, 20, -30), T)
    tg = from_origin(30.0, 35.0, 0.25, 0.25)
    geoid = _write(tmp_path / "geoid.tif", _plane(tg, 40, 40, 17.0, 0.5, 0.2), tg)
    hs = HeightService.from_files([dem], geoid, (35.1, 31.1, 35.9, 31.9))
    lon = np.linspace(35.2, 35.8, 7)
    lat = np.linspace(31.2, 31.8, 7)
    expected = (500 + 20 * lon - 30 * lat) + (17.0 + 0.5 * lon + 0.2 * lat)
    np.testing.assert_allclose(hs.heights(lon, lat), expected, atol=1e-3)


def test_height_service_without_geoid_keeps_dem() -> None:
    assert HeightService.from_dem(PLANE, None).grid is PLANE


def test_height_service_from_ellipsoidal_dem_file(tmp_path: Path) -> None:
    dem = _write(tmp_path / "dem.tif", _plane(T, 100, 100, 500, 20, -30), T)
    hs = HeightService.from_files([dem], None, (35.1, 31.1, 35.9, 31.9))
    assert float(hs.heights(35.5, 31.5)) == pytest.approx(500 + 20 * 35.5 - 30 * 31.5, abs=1e-3)


def test_geoid_that_misses_the_dem_is_an_error() -> None:
    tg = from_origin(0.0, 10.0, 1.0, 1.0)
    far = Grid(np.zeros((10, 10), np.float32), tg)
    with pytest.raises(ValueError, match="geoid does not cover the DEM"):
        HeightService.from_dem(PLANE, far)
