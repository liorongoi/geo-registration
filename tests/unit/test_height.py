from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.transform import Affine, from_origin

from georeg.geometry.height import (
    M_PER_DEG,
    NO_SOURCE,
    Grid,
    HeightService,
    HeightSource,
    read_geoid,
    read_grid,
)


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


def test_read_grid_keeps_sea_level_without_nodata_tag(tmp_path: Path) -> None:
    # GLO-30 tiles have no nodata tag, and sea and coast posts are exactly 0 m.
    v = np.zeros((100, 100), np.float32)
    v[:, 50:] = 25.0
    p = _write(tmp_path / "coast.tif", v, T)
    g = read_grid([p], (35.2, 31.2, 35.8, 31.8))
    np.testing.assert_array_equal(g.sample(np.array([35.3, 35.7]), 31.5), [0.0, 25.0])
    assert not np.isnan(g.values).any()


def test_read_grid_rejects_projected_and_empty(tmp_path: Path) -> None:
    p = _write(tmp_path / "utm.tif", np.zeros((4, 4), np.float32),
               from_origin(500000, 3500000, 30, 30), crs="EPSG:32636")  # fmt: skip
    with pytest.raises(ValueError, match=r"utm\.tif: expected geographic"):
        read_grid([p], (0, 0, 1, 1))
    with pytest.raises(ValueError, match="no rasters"):
        read_grid([], (0, 0, 1, 1))


def _global_geoid(tmp_path: Path, extra_column: bool) -> Path:
    """A 0.5 degree global grid with values cos(lon) + 0.02 * lat."""
    step = 0.5
    cols = 720 + extra_column
    x0 = -180.0 - (step / 2 if extra_column else 0.0)
    t = from_origin(x0, 90.0, step, step)
    lon = x0 + (np.arange(cols) + 0.5) * step
    lat = 90.0 - (np.arange(360) + 0.5) * step
    v = np.cos(np.radians(lon))[np.newaxis, :] + 0.02 * lat[:, np.newaxis]
    return _write(tmp_path / "geoid.tif", v.astype(np.float32), t)


def _geoid_at(lon: float, lat: float) -> float:
    return float(np.cos(np.radians(lon)) + 0.02 * lat)


@pytest.mark.parametrize("extra_column", [False, True])
@pytest.mark.parametrize("bounds", [(10.0, 5.0, 11.0, 6.0), (179.6, 5.0, 180.4, 6.0),
                                    (-180.3, -6.0, -179.5, -5.0)])  # fmt: skip
def test_read_geoid_window(
    tmp_path: Path, extra_column: bool, bounds: tuple[float, float, float, float]
) -> None:
    g = read_geoid(_global_geoid(tmp_path, extra_column), bounds)
    assert g.values.shape[1] < 20  # a window, never the whole grid
    for lon in np.linspace(bounds[0], bounds[2], 9):
        lat = bounds[1] + 0.3
        # Bilinear on cos(lon) at 0.5 degree posts: error below 4e-5.
        assert float(g.sample(lon, lat)) == pytest.approx(_geoid_at(lon, lat), abs=1e-4)


def test_read_regional_geoid_is_clipped(tmp_path: Path) -> None:
    p = _write(tmp_path / "regional.tif", PLANE.values, T)
    g = read_geoid(p, (35.0, 31.0, 35.2, 31.2))
    assert g.transform.c == pytest.approx(35.0)
    assert g.values.shape[0] <= 23
    assert g.values.shape[1] <= 23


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


@settings(deadline=None)
@given(grade=st.floats(0.01, 2.0), lat=st.floats(-60.0, 60.0))
def test_steep_share_of_a_plane(grade: float, lat: float) -> None:
    """A plane rising ``grade`` per metre east, with a small margin either side of the line."""
    step = 1.0 / 3600  # GLO-30 posts
    lon = np.arange(40) * step
    metres_east = lon * M_PER_DEG * np.cos(np.radians(lat))
    for rise, steep in ((grade * 1.05, 1.0), (grade * 0.95, 0.0)):
        v = np.tile(rise * metres_east, (40, 1)).astype(np.float32)
        g = Grid(v, from_origin(0.0, lat + 20 * step, step, step))
        assert g.steep_share(grade) == pytest.approx(steep, abs=0.06)  # rows' latitudes vary


def test_steep_share_edge_cases() -> None:
    t = from_origin(0.0, 1.0, 0.01, 0.01)
    assert Grid(np.zeros((1, 5), np.float32), t).steep_share(0.2) == 0.0
    assert Grid(np.full((3, 3), np.nan, np.float32), t).steep_share(0.2) == 0.0
    half = np.zeros((4, 4), np.float32)
    half[:, 2:] = np.nan  # gradients next to no data are NaN and not counted
    assert Grid(half, t).steep_share(0.2) == 0.0


# ---------------------------------------------------------------- several sources

FINE = from_origin(35.0, 32.0, 0.01, 0.01)
COARSE = from_origin(34.5, 32.5, 0.05, 0.05)  # 40 x 40 posts over 34.5-36.5 E, 30.5-32.5 N
BOX = (35.1, 31.1, 35.9, 31.9)


def _sources(tmp_path: Path, fine: np.ndarray) -> list[HeightSource]:
    """A fine source above geoid A (``fine`` values, NaN as nodata) and a coarse one above
    geoid B; both describe the same ellipsoidal plane."""
    tg = from_origin(30.0, 35.0, 0.25, 0.25)
    geoid_a = _write(tmp_path / "a.tif", _plane(tg, 40, 40, 17.0, 0.5, 0.2), tg)
    geoid_b = _write(tmp_path / "b.tif", _plane(tg, 40, 40, -3.0, 0.1, 0.4), tg)
    coarse = _plane(COARSE, 40, 40, 500 + 17 + 3, 20 + 0.5 - 0.1, -30 + 0.2 - 0.4)
    return [
        HeightSource("glo30", (_write(tmp_path / "f.tif", fine, FINE, nodata=-9999.0),), geoid_a),
        HeightSource("dted", (_write(tmp_path / "c.tif", coarse, COARSE),), geoid_b),
    ]


def _ellipsoidal(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return (500 + 20 * lon - 30 * lat) + (17.0 + 0.5 * lon + 0.2 * lat)


def test_sources_fill_gaps_by_priority_with_their_own_geoid(tmp_path: Path) -> None:
    fine = _plane(FINE, 100, 100, 500, 20, -30)
    fine[:, 50:] = -9999.0  # the fine source has nothing east of 35.5 E
    hs = HeightService.from_sources(_sources(tmp_path, fine), BOX)
    assert hs.grid.transform.a == pytest.approx(0.01)  # the finest grid
    assert hs.sources == ("glo30", "dted")
    lon = np.linspace(35.15, 35.85, 15)
    lat = np.full(15, 31.5)
    np.testing.assert_allclose(hs.heights(lon, lat), _ellipsoidal(lon, lat), atol=1e-3)
    assert hs.source is not None
    cols = hs.grid.centres()[0]
    assert set(np.unique(hs.source[:, cols < 35.49])) == {0}
    assert set(np.unique(hs.source[:, (cols > 35.51) & (cols < 35.9)])) == {1}
    assert not hs.source.flags.writeable


def test_first_source_wins_where_both_have_data(tmp_path: Path) -> None:
    fine = _plane(FINE, 100, 100, 500, 20, -30) + np.float32(1.0)  # 1 m off the plane
    hs = HeightService.from_sources(_sources(tmp_path, fine), BOX)
    assert float(hs.heights(35.5, 31.5)) == pytest.approx(_ellipsoidal(35.5, 31.5) + 1, abs=1e-3)
    assert hs.source is not None
    assert set(np.unique(hs.source[1:-1, 1:-1])) == {0}


def test_coarse_source_first_keeps_the_fine_grid(tmp_path: Path) -> None:
    fine = _plane(FINE, 100, 100, 500, 20, -30)
    hs = HeightService.from_sources(_sources(tmp_path, fine)[::-1], BOX)
    assert hs.grid.transform.a == pytest.approx(0.01)
    assert hs.source is not None
    assert set(np.unique(hs.source[1:-1, 1:-1])) == {0}  # dted
    assert float(hs.heights(35.52, 31.47)) == pytest.approx(_ellipsoidal(35.52, 31.47), abs=1e-3)


def test_uncovered_posts_are_nan_with_no_source(tmp_path: Path) -> None:
    fine = _plane(FINE, 100, 100, 500, 20, -30)
    src = _sources(tmp_path, fine)[:1]
    hs = HeightService.from_sources(src, (35.5, 31.5, 36.3, 31.9))  # past the tile's east edge
    assert hs.source is not None
    cols = hs.grid.centres()[0]
    assert (hs.source[:, cols > 36.01] == NO_SOURCE).all()
    assert np.isnan(hs.heights(36.2, 31.7))


@pytest.mark.parametrize("n", [0, 256])
def test_source_count_is_checked(n: int) -> None:
    with pytest.raises(ValueError, match="height sources"):
        HeightService.from_sources([HeightSource(f"s{i}", (), None) for i in range(n)], BOX)


def test_source_names_must_differ() -> None:
    with pytest.raises(ValueError, match="repeat"):
        HeightService.from_sources([HeightSource("a", (), None)] * 2, BOX)
