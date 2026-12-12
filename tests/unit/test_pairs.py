from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from rasterio.crs import CRS
from rasterio.io import DatasetReader
from rasterio.transform import Affine, from_origin

from georeg.compute import select_device
from georeg.geometry.bias import AdjustedRpc
from georeg.geometry.block import BlockImage, Control, adjust_block
from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import TargetGrid
from georeg.geometry.synthetic import ground_points, open_rpc_image, photograph, synthetic_block
from georeg.matching.route import choose_route
from georeg.pairs import (
    MIN_OVERLAP_PX,
    PairImage,
    PairTies,
    block_ties,
    match_pair,
    overlap_grid,
    overlapping_pairs,
    pair_grid,
    utm_crs,
)
from georeg.pipeline import RegisterParams

BLOCK = synthetic_block(3, seed=1)
H = BLOCK.true[0].height_off
_T = BLOCK.true[0]
HEIGHTS = HeightService.from_dem(
    Grid(np.full((80, 120), H, np.float32), from_origin(_T.lon_off - 0.02, _T.lat_off + 0.02,
                                                        0.0005, 0.0005)), None
)  # fmt: skip
UTM = CRS.from_epsg(32636)


@pytest.fixture(scope="module")
def images() -> Iterator[list[PairImage]]:
    """The block's images, as seen through the true models, carrying the vendor RPCs."""
    pics = photograph(BLOCK.true, H, seed=3)
    srcs: list[DatasetReader] = [
        open_rpc_image(f"/vsimem/pairs{i}.tif", m, p[np.newaxis])
        for i, (m, p) in enumerate(zip(BLOCK.vendor, pics, strict=True))
    ]
    yield [PairImage(s, m) for s, m in zip(srcs, BLOCK.vendor, strict=True)]
    for s in srcs:
        s.close()


@pytest.fixture(scope="module")
def ties01(images: list[PairImage]) -> PairTies:
    grid = pair_grid(images[0], images[1], HEIGHTS)
    assert grid is not None
    return match_pair(images[0], images[1], HEIGHTS, grid, choose_route(select_device(), "cpu"),
                      RegisterParams())  # fmt: skip


def test_utm_zone() -> None:
    assert utm_crs(35.21, 31.77) == CRS.from_epsg(32636)
    assert utm_crs(-70.6, -33.4) == CRS.from_epsg(32719)
    assert utm_crs(179.9, 10.0) == CRS.from_epsg(32660)
    assert utm_crs(180.0, 10.0) == CRS.from_epsg(32601)


def test_neighbours_overlap_by_about_half(images: list[PairImage]) -> None:
    grid = pair_grid(images[0], images[1], HEIGHTS)
    assert grid is not None
    assert grid.crs == UTM
    assert grid.transform.a == pytest.approx(1.0, rel=0.05)  # the images' 1 m pixels
    assert 400 < grid.width < 650
    assert 900 < grid.height < 1100
    assert pair_grid(images[0], images[2], HEIGHTS) is None  # they only touch


def test_matches_tie_the_same_ground(ties01: PairTies) -> None:
    """Through the exact models, a match's pixel in one image is its pixel in the other."""
    assert ties01.count > 100
    g = BLOCK.true[0].image_to_ground(ties01.line_a, ties01.samp_a, np.full(ties01.count, H))
    lb, sb = BLOCK.true[1].ground_to_image(g.lon, g.lat, np.full(ties01.count, H))
    err = np.hypot(lb - ties01.line_b, sb - ties01.samp_b)
    assert np.median(err) < 0.1
    assert np.percentile(err, 90) < 0.2
    assert np.allclose(ties01.height, H)
    assert np.all((ties01.score > 0) & (ties01.score <= 1))


def test_ties_carry_control_to_an_image_without_any(ties01: PairTies) -> None:
    lon, lat, _ = ground_points(BLOCK.true[0], 200, seed=2)
    h = np.full(lon.size, H)
    line, samp = BLOCK.true[0].ground_to_image(lon, lat, h)
    control = Control(np.zeros(lon.size, np.int64), lon, lat, h, line, samp, np.ones(lon.size))
    images = [BlockImage(BLOCK.vendor[0]), BlockImage(BLOCK.vendor[1], prior_px=10.0)]
    fit = adjust_block(images, control, block_ties([(0, 1, ties01)], height_sigma_m=3.0))
    assert fit.converged
    lon, lat, _ = ground_points(BLOCK.true[1], 500, seed=9)
    h = np.full(lon.size, H)
    tl, ts = BLOCK.true[1].ground_to_image(lon, lat, h)
    vl, vs = BLOCK.vendor[1].ground_to_image(lon, lat, h)
    cl, cs = AdjustedRpc(BLOCK.vendor[1], fit.biases[1]).ground_to_image(lon, lat, h)
    assert np.median(np.hypot(vl - tl, vs - ts)) > 1.0  # the vendor model is off
    assert np.median(np.hypot(cl - tl, cs - ts)) < 0.1


def test_block_ties_number_each_match_as_a_point(ties01: PairTies) -> None:
    n = ties01.count
    t = block_ties([(0, 1, ties01), (1, 2, PairTies.empty()), (2, 1, ties01)], 2.0)
    assert t.lon.size == 2 * n
    assert t.point.size == 4 * n
    assert np.array_equal(np.bincount(t.point), np.full(2 * n, 2))  # two sightings each
    assert np.array_equal(t.image[:n], np.zeros(n))
    assert np.array_equal(t.image[n : 2 * n], np.ones(n))
    assert np.array_equal(t.image[2 * n : 3 * n], np.full(n, 2))
    assert np.array_equal(t.line[n : 2 * n], ties01.line_b)
    assert np.array_equal(t.weight[:n], ties01.score)
    assert np.all(t.height_sigma_m == 2.0)


def test_block_ties_of_nothing_and_bad_inputs(ties01: PairTies) -> None:
    assert block_ties([], 1.0).point.size == 0
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="height_sigma_m"):
            block_ties([], bad)
    for i, j in ((1, 1), (-1, 0)):
        with pytest.raises(ValueError, match="two different images"):
            block_ties([(i, j, ties01)], 1.0)


def test_matches_without_a_height_are_left_out(images: list[PairImage], ties01: PairTies) -> None:
    """A height model with a void over half the overlap: no match there, none with NaN."""
    grid = pair_grid(images[0], images[1], HEIGHTS)
    assert grid is not None
    dem = HEIGHTS.grid.values.copy()
    dem[:, :45] = np.nan  # west of about the middle of the overlap
    holed = HeightService.from_dem(Grid(dem, HEIGHTS.grid.transform), None)
    t = match_pair(images[0], images[1], holed, grid, choose_route(select_device(), "cpu"))
    assert 0 < t.count < ties01.count
    assert all(np.isfinite(getattr(t, f)).all() for f in ("lon", "height", "line_a", "samp_b"))


def _grid(x: int, y: int, w: int, h: int, res: float = 2.0) -> TargetGrid:
    return TargetGrid(UTM, Affine(res, 0.0, x * res, 0.0, -res, -y * res), w, h)


def test_overlap_of_two_grids() -> None:
    o = overlap_grid(_grid(0, 0, 500, 400), _grid(300, 100, 500, 500))
    assert o is not None
    assert (o.width, o.height) == (200, 300)
    assert o.transform == _grid(300, 100, 1, 1).transform
    assert overlap_grid(_grid(0, 0, 500, 400), _grid(500 - MIN_OVERLAP_PX + 1, 0, 500, 400)) is None
    assert overlap_grid(_grid(0, 0, 100, 100), _grid(2000, 0, 100, 100)) is None
    with pytest.raises(ValueError, match="CRS"):
        overlap_grid(_grid(0, 0, 100, 100), TargetGrid(CRS.from_epsg(32637), Affine.identity(),
                                                       100, 100))  # fmt: skip


def test_overlap_of_grids_with_slightly_different_pixels() -> None:
    """Images kilometres apart get pixel sizes a little apart (the map's scale): the overlap
    is in whole pixels of the first grid, inside the second."""
    a = _grid(0, 0, 5000, 5000)
    b = TargetGrid(UTM, Affine(2.00004, 0.0, 4000.3, 0.0, -1.99997, -3000.7), 5000, 5000)
    o = overlap_grid(a, b)
    assert o is not None
    assert o.transform.a == 2.0
    assert (o.transform.c, o.transform.f) == (4002.0, -3002.0)  # a's pixel edges, inside b
    assert (o.width, o.height) == (2999, 3499)


def test_overlapping_pairs() -> None:
    grids = [_grid(0, 0, 500, 500), _grid(250, 0, 500, 500), None, _grid(500, 0, 500, 500)]
    assert overlapping_pairs(grids) == [(0, 1), (1, 3)]


_spans = st.tuples(st.integers(-500, 500), st.integers(-500, 500), st.integers(1, 600),
                   st.integers(1, 600))  # fmt: skip


@given(_spans, _spans)
def test_overlap_is_symmetric_and_inside_both(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    ga, gb = _grid(*a), _grid(*b)
    ab, ba = overlap_grid(ga, gb), overlap_grid(gb, ga)
    assert (ab is None) == (ba is None)
    if ab is None or ba is None:
        return
    assert ab == ba
    for g in (ga, gb):
        assert g.transform.c <= ab.transform.c
        assert ab.transform.c + ab.width * 2.0 <= g.transform.c + g.width * 2.0
        assert ab.transform.f <= g.transform.f
        assert ab.transform.f - ab.height * 2.0 >= g.transform.f - g.height * 2.0
    assert min(ab.width, ab.height) >= MIN_OVERLAP_PX
