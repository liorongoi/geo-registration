"""The PDF report's own pieces: how far the correction moved the image, where the close-ups
go, the predicted error, and the tie-point numbers the QA JSON keeps for it."""

from __future__ import annotations

import math
from functools import partial
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from georeg.geometry.bias import AdjustedRpc, RpcBias, fold_bias
from georeg.geometry.height import M_PER_DEG
from georeg.geometry.rpc import gsd_m
from georeg.geometry.synthetic import SMALL_SCENE, scene_model
from georeg.qa import pdf, report

MODEL = scene_model(scene=SMALL_SCENE)
SQUARE = [(0.0, 0.0), (0.01, 0.0), (0.01, 0.01), (0.0, 0.01)]  # about 1.1 km on a side


def test_the_move_is_the_bias_on_the_ground() -> None:
    # Two pixels down the image everywhere: the move is two pixels' ground size.
    moved = fold_bias(AdjustedRpc(MODEL, RpcBias(line=(2.0, 0.0, 0.0)))).model
    shift = pdf._Shift(MODEL, moved, (0, 0), (1000, 1000))
    got = shift.moved()
    assert got is not None
    centre, east, north, corner = got
    assert centre == pytest.approx(2 * gsd_m(MODEL, MODEL.height_off), rel=0.05)
    assert corner == pytest.approx(centre, rel=0.1)
    assert math.hypot(east, north) == pytest.approx(centre)
    lon, lat, e, n = shift.field(3)
    assert len(lon) == 9
    assert np.hypot(e, n) == pytest.approx(centre, rel=0.1)
    assert math.hypot(*shift.at(float(lon[4]), float(lat[4]))) == pytest.approx(centre, rel=0.01)
    # A clip's corrected RPC counts its pixels from the clip's corner.
    assert pdf._Shift(MODEL, MODEL, (0, 0), (1000, 1000)).moved() == pytest.approx((0, 0, 0, 0))


def test_inside_a_ring() -> None:
    lon = np.array([0.005, 0.02, -0.001, 0.009])
    lat = np.array([0.005, 0.005, 0.005, 0.0099])
    assert pdf._inside(SQUARE, lon, lat).tolist() == [True, False, False, True]


def _blocks(points: list[tuple[float, float]], err: float = 0.5) -> list[dict[str, Any]]:
    return [{"lon": x, "lat": y, "east_m": err, "north_m": 0.0, "rejected": False}
            for x, y in points]  # fmt: skip


def test_close_ups_spread_over_the_check_points_inside_the_image() -> None:
    grid = [(0.001 * i, 0.001 * j) for i in range(11) for j in range(11)]
    qa = {"check_blocks": _blocks(grid)}
    side = 200.0
    spots = pdf._spots(qa, (0.0, 0.0, 0.01, 0.01), side, 4, SQUARE)
    assert len(spots) == 4
    assert spots[0] == pytest.approx((0.005, 0.005))  # the middle first
    half = side / 2 / M_PER_DEG
    for x, y in spots:  # each close-up wholly on the image
        assert half <= x <= 0.01 - half
        assert half <= y <= 0.01 - half
    for k, a in enumerate(spots):  # they overlap little
        for b in spots[k + 1 :]:
            assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) * M_PER_DEG > 0.75 * side * 0.99


def test_close_ups_fall_back_to_tie_points_then_the_middle() -> None:
    qa = {"tie_sample": [[0.002, 0.002, 0.1, True], [0.008, 0.008, 0.1, False]]}
    assert pdf._spots(qa, (0.0, 0.0, 0.01, 0.01), 200.0, 4, SQUARE) == [(0.002, 0.002)]
    assert pdf._spots({}, (0.0, 0.0, 0.01, 0.01), 200.0, 4, SQUARE) == [(0.005, 0.005)]
    assert pdf._spots({}, (0.0, 0.0, 0.001, 0.001), 200.0, 4, SQUARE) == []  # too small


def test_the_predicted_error_follows_the_check_points() -> None:
    v = pdf._View.around((0.0, 0.0, 0.01, 0.01))
    base = np.full((v.height, v.width, 3), 200, np.uint8)
    inside = np.ones((v.height, v.width), bool)
    # A good corner and a bad one; nothing near the far side.
    blocks = _blocks([(0.001, 0.009), (0.002, 0.009)], err=0.5)
    blocks += _blocks([(0.003, 0.009)], err=6.0)
    blocks.append({"lon": 0.002, "lat": 0.008, "east_m": 50.0, "north_m": 0.0, "rejected": True})
    qa = {"check_blocks": blocks, "target_ce90_m": 3.0, "ce90_m": 1.0}
    out = pdf._predicted(v, base, qa, inside)
    assert out is not None

    def at(lon: float, lat: float) -> np.ndarray:
        x, y = v.pixel(lon, lat)
        return out[int(y), int(x)]

    good, bad, far = at(0.001, 0.009), at(0.003, 0.009), at(0.009, 0.001)
    assert good[1] > good[0]  # green: the CE90 floor, under the target
    assert bad[0] > bad[1]  # red: twice the target
    assert far.tolist() == [230, 230, 230]  # no estimate
    assert pdf._predicted(v, base, {"target_ce90_m": 3.0}, inside) is None


@pytest.mark.parametrize(("x", "nice"), [(7.3, 5), (0.019, 0.01), (2, 2), (0, 1), (1e9, 1e9)])
def test_round_numbers(x: float, nice: float) -> None:
    assert pdf._nice(x) == pytest.approx(nice)


def test_the_tie_points_in_numbers() -> None:
    n = 40
    rng = np.random.default_rng(1)
    line = rng.uniform(0, 500, n)  # the top half of a 1000 x 1000 image only
    samp = rng.uniform(0, 1000, n)
    train = SimpleNamespace(count=n, line=line, samp=samp, lon=samp * 1e-5, lat=-line * 1e-5)
    res = np.zeros((n, 2))
    res[:, 0] = np.linspace(0.1, 1.0, n)  # pixels
    weights = np.ones(n)
    weights[-4:] = 0  # the fit gave the largest four no weight
    result = SimpleNamespace(train=train, tie_residuals_px=res, tie_weights=weights, gsd_m=0.5,
                             size=(1000, 1000))  # fmt: skip
    stats = report._tie_stats(result)  # type: ignore[arg-type]
    assert stats is not None
    assert (stats["count"], stats["kept"]) == (n, n - 4)
    assert sum(map(sum, stats["grid"])) == n - 4
    assert sum(stats["grid"][2]) + sum(stats["grid"][3]) == 0  # nothing in the bottom half
    assert stats["cells_total"] == 16
    r = stats["residual_m"]
    assert r["max"] == pytest.approx(res[n - 5, 0] * 0.5, abs=1e-3)
    assert sum(r["histogram"]["counts"]) == n - 4
    sample = report._tie_sample(result)  # type: ignore[arg-type]
    assert sample is not None
    assert len(sample) == n
    assert sample[-1][3] is False
    assert sample[0][2] == pytest.approx(0.05)


def test_check_points_at_one_place_still_give_an_estimate() -> None:
    v = pdf._View.around((0.0, 0.0, 0.01, 0.01))
    base = np.full((v.height, v.width, 3), 200, np.uint8)
    blocks = _blocks([(0.004, 0.005), (0.004, 0.005), (0.006, 0.005)])
    qa = {"check_blocks": blocks, "target_ce90_m": 3.0, "ce90_m": 0.5}
    out = pdf._predicted(v, base, qa, np.ones((v.height, v.width), bool))
    assert out is not None
    x, y = v.pixel(0.005, 0.005)
    assert out[int(y), int(x)].tolist() != [230, 230, 230]


def test_no_arrows_and_no_key_for_none() -> None:
    v = pdf._View.around((0.0, 0.0, 0.01, 0.01))
    marks = pdf._Marks()
    pdf._arrows(v, np.zeros((0, 2)), np.zeros((0, 2)), pdf._GREEN, marks)
    assert (marks.arrows, marks.key) == ([], None)


def test_a_report_says_how_much_of_the_log_it_holds() -> None:
    assert pdf.logged(b"... /Keywords (georeg-log:12) ...") == 12
    assert pdf.logged(b"%PDF-1.4 no keywords") is None


def test_an_areas_rings() -> None:
    square = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
    assert pdf.area_rings(None) == []
    assert pdf.area_rings(square) == [[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]]


@pytest.mark.parametrize(("east", "north", "word"),
                         [(0, 1, "north"), (-1, -1, "south-west"), (1, 0, "east")])  # fmt: skip
def test_which_way(east: float, north: float, word: str) -> None:
    assert pdf._towards(east, north).startswith(word + " ")


def _picture(grey: np.ndarray) -> np.ndarray:
    out = np.full((*grey.shape, 4), 255, np.uint8)
    out[..., :3] = np.clip(grey, 0, 255).astype(np.uint8)[..., None]
    return out


def test_close_ups_prefer_straight_edges_that_correlate(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(4)

    def blobs() -> np.ndarray:
        g = cv2.GaussianBlur(rng.random((200, 200)).astype(np.float32), (0, 0), 3)
        return _picture((g - g.min()) / np.ptp(g) * 255)

    flat = _picture(np.full((200, 200), 120.0))
    grid = np.full((200, 200), 90.0)
    grid[:, 20::45] = grid[25::50, :] = 230  # roads across the close-up
    roads = _picture(grid + rng.normal(0, 4, grid.shape))
    dots = blobs()
    pictures = {  # place: (the orthophoto, the image)
        (0.0, 0.0): (roads, blobs()),  # changed ground: edges, but nothing correlates
        (1.0, 0.0): (dots, dots),
        (2.0, 0.0): (roads, roads),
        (3.0, 0.0): (flat, flat),
    }

    class View:
        def __init__(self, box: tuple[float, ...]) -> None:
            self.at = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

        @classmethod
        def around(cls, box: tuple[float, ...]) -> View:
            return cls(box)

        def ground_px(self) -> float:
            return 0.5

        def draw(self, tile: str) -> np.ndarray:
            ortho, image = pictures[min(pictures, key=lambda p: math.dist(p, self.at))]
            return ortho if tile == "ortho" else image

    monkeypatch.setattr(pdf, "_View", View)
    scene = SimpleNamespace(
        side=10.0,
        ortho_tile="ortho",
        before="image",
        drawn={},
        shift=None,
        after=None,
        qa={},
        search=25.0,
    )
    scene._agrees = partial(pdf._Scene._agrees, scene)
    scene.check_near = partial(pdf._Scene.check_near, scene)
    monkeypatch.setattr(pdf, "CLOSE_UPS", 1)
    assert pdf._Scene._detailed(scene, list(pictures)) == [(2.0, 0.0)]  # type: ignore[arg-type]
    monkeypatch.setattr(pdf, "CLOSE_UPS", 2)  # in their order, spread as given
    assert pdf._Scene._detailed(scene, list(pictures)) == [(1.0, 0.0), (2.0, 0.0)]  # type: ignore[arg-type]
    # with nothing that qualifies, the one with most edges rather than none
    pictures[1.0, 0.0] = pictures[2.0, 0.0] = (flat, flat)
    assert pdf._Scene._detailed(scene, list(pictures)) == [(0.0, 0.0)]  # type: ignore[arg-type]


def test_square_borders_are_outlined() -> None:
    board = np.zeros((8, 8), bool)
    board[:, 4:] = True
    out = pdf._bordered(np.zeros((8, 8, 3), np.uint8), board)
    assert (out[:, 4] > 100).all()
    assert (out[:, :4] == 0).all()


def test_the_orthophoto_takes_a_grey_images_tones() -> None:
    rng = np.random.default_rng(1)
    image = np.full((32, 32, 4), 255, np.uint8)
    image[..., :3] = rng.integers(40, 80, (32, 32, 1))  # grey, dark, low contrast
    ortho = np.full((32, 32, 4), 255, np.uint8)
    ortho[..., :3] = rng.integers(0, 255, (32, 32, 3))  # colour, bright, high contrast
    out = pdf._matched(ortho, image)
    assert (out[..., 0] == out[..., 1]).all()
    assert (out[..., 1] == out[..., 2]).all()
    assert abs(out[..., 0].mean() - image[..., 0].mean()) < 2
    assert abs(out[..., 0].std() - image[..., 0].std()) < 2
    empty = image.copy()
    empty[..., 3] = 0
    assert (pdf._matched(ortho, empty) == ortho).all()


def test_the_offset_in_a_close_up_is_measured_east_and_north() -> None:
    rng = np.random.default_rng(2)
    grey = cv2.GaussianBlur(rng.random((200, 200)).astype(np.float32), (0, 0), 3)
    ortho = np.full((200, 200, 4), 255, np.uint8)
    ortho[..., :3] = (grey / grey.max() * 255).astype(np.uint8)[..., None]
    image = np.roll(ortho, (4, 6), axis=(0, 1))  # 4 pixels south, 6 east
    off = pdf._offset(image, ortho, 0.5)
    assert off is not None
    assert off == pytest.approx((3.0, -2.0), abs=0.3)
    assert pdf._offset(image, np.zeros_like(ortho), 0.5) is None  # no orthophoto there
    assert pdf._offset(image, ortho, 0.5, search_m=2.0) is None  # beyond the search


def test_a_sharp_image_is_softened_to_the_orthophoto_and_still_measures() -> None:
    rng = np.random.default_rng(3)
    sharp = np.full((240, 240, 4), 255, np.uint8)
    sharp[..., :3] = rng.integers(0, 255, (240, 240, 1))
    sharp = pdf._blurred(sharp, 1.0)
    soft = pdf._blurred(sharp, 4.0)
    assert pdf._soft_as(sharp, sharp) == 0.0
    assert pdf._soft_as(sharp, soft) >= 2.0
    image = np.roll(sharp, (-4, -2), axis=(0, 1))  # 4 pixels north, 2 west
    off = pdf._offset(image, soft, 0.25)
    assert off is not None
    assert off == pytest.approx((-0.5, 1.0), abs=0.25)


def test_a_close_up_whose_offsets_disagree_with_the_run_is_a_false_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measured: dict[str, tuple[float, float] | None] = {}
    monkeypatch.setattr(pdf, "_offset", lambda image, ortho, gp, search: measured[image])
    view = SimpleNamespace(ground_px=lambda: 0.5, draw=lambda tile: tile)
    shift = SimpleNamespace(at=lambda lon, lat: (8.4, 0.0))  # the supplier's error: 8.4 m west
    qa = {"check_blocks": [{"lon": 0.0, "lat": 0.0, "east_m": 0.5, "north_m": 0.6}]}
    scene = SimpleNamespace(shift=shift, after="after", qa=qa, side=100.0, search=25.0)
    scene.check_near = partial(pdf._Scene.check_near, scene)

    def agrees(before: tuple[float, float] | None, after: tuple[float, float] | None) -> bool:
        measured.update(before=before, after=after)
        place = pdf._Place(view, None, "before")  # type: ignore[arg-type]
        return pdf._Scene._agrees(scene, (0.0, 0.0), place)  # type: ignore[arg-type]

    assert agrees((-8.0, 0.5), (0.7, 0.2))
    assert not agrees((-8.0, -7.8), (0.0, -7.8))  # a grass field: south before and after
    assert not agrees((-8.0, 0.5), (0.0, -7.8))  # after, far from the check point
    assert not agrees(None, (0.7, 0.2))
    assert not agrees((-8.0, 0.5), None)
