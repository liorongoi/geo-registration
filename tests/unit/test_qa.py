from __future__ import annotations

import dataclasses
import math

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from georeg.qa.grade import NOT_CHECKED, Action, Grade, GradeInputs, GradeParams, GradeResult, grade
from georeg.qa.metrics import Coverage, _hull_area, check_error, coverage, residual_pattern

# ---------------------------------------------------------------- metrics


def test_check_error() -> None:
    dx = np.array([3.0, 0.0, np.nan] + [0.0] * 7)
    dy = np.array([4.0, 1.0, 0.0] + [0.0] * 7)
    e = check_error(dx, dy)
    assert e.n == 9
    r = np.array([5.0, 1.0] + [0.0] * 7)
    assert e.ce90 == pytest.approx(np.percentile(r, 90))
    assert e.rmse == pytest.approx(math.sqrt(26 / 9))
    with pytest.raises(ValueError, match="same size"):
        check_error([1.0, 2.0], [1.0])
    empty = check_error([np.nan], [1.0])
    assert empty.n == 0
    assert math.isnan(empty.ce90)
    assert math.isnan(empty.rmse)


def test_check_error_normal_matches_ce90_factor() -> None:
    rng = np.random.default_rng(0)
    dx, dy = rng.normal(0, 1.4, (2, 200_000))
    assert check_error(dx, dy).ce90 == pytest.approx(2.146 * 1.4, rel=0.01)


def test_coverage_cells_and_hull() -> None:
    shape = (4000, 8000)
    # One point at the centre of each cell of the top two rows of the 4 x 4 grid.
    line = np.repeat([500.0, 1500.0], 4)
    samp = np.tile([1000.0, 3000.0, 5000.0, 7000.0], 2)
    c = coverage(line, samp, shape)
    assert (c.cells, c.total) == (8, 16)
    assert c.hull_ratio == pytest.approx((1000 * 6000) / (4000 * 8000))
    assert coverage(line, samp, shape, min_per_cell=2).cells == 0
    # Outside points and NaN are skipped; fewer than three points give no hull.
    out = coverage([np.nan, -1.0, 4000.0, 10.0], [10.0, 10.0, 10.0, 10.0], shape)
    assert (out.cells, out.hull_ratio) == (1, 0.0)
    corners = coverage([0.0, 0.0, 3999.9, 3999.9], [0.0, 7999.9, 0.0, 7999.9], shape)
    assert corners.hull_ratio == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"grid": 0}, "at least 1"),
        ({"min_per_cell": 0}, "at least 1"),
        ({"shape": (0, 5)}, "positive"),
        ({"samp": [1.0, 2.0]}, "same size"),
    ],
)
def test_coverage_rejects(kwargs: dict[str, object], match: str) -> None:
    args: dict[str, object] = {"line": [1.0], "samp": [1.0], "shape": (10, 10)} | kwargs
    with pytest.raises(ValueError, match=match):
        coverage(**args)  # type: ignore[arg-type]


def _scene(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 10_000, n), rng.uniform(0, 10_000, n)


def test_residual_pattern_random_is_low() -> None:
    line, samp = _scene(5000, 1)
    rng = np.random.default_rng(2)
    dx, dy = rng.normal(0, 0.5, (2, line.size))
    p = residual_pattern(line, samp, dx, dy, (10_000, 10_000))
    assert p.cells == 64
    assert abs(p.z) < 3.0


def test_residual_pattern_finds_coherent_error() -> None:
    line, samp = _scene(5000, 3)
    rng = np.random.default_rng(4)
    # A smooth error over the scene, as from a height-model bias on sloping ground.
    dx = 0.8 * np.sin(line / 3000.0) + rng.normal(0, 0.5, line.size)
    dy = rng.normal(0, 0.5, line.size)
    p = residual_pattern(line, samp, dx, dy, (10_000, 10_000))
    assert p.z > 5.0
    assert p.moran_i > 0.5
    # Its size about the mean: 0.8 sin(.) over the scene swings about +-0.45 around it.
    assert 0.3 < p.p90 < 0.6


def test_a_tiny_pattern_is_significant_but_small() -> None:
    """Many points per cell make even a 0.05 px pattern significant: its size tells."""
    line, samp = _scene(50_000, 5)
    rng = np.random.default_rng(6)
    dx = 0.05 * np.sin(line / 3000.0) + rng.normal(0, 0.3, line.size)
    p = residual_pattern(line, samp, dx, rng.normal(0, 0.3, line.size), (10_000, 10_000))
    assert p.z > 3.0
    assert p.p90 < 0.1


def test_points_on_the_last_row_and_column() -> None:
    # One ulp inside the scene: rounding must not put them in a cell past the grid.
    edge = np.nextafter(105.0, 0.0)
    p = residual_pattern([edge, 1.0], [edge, edge], [0.0, 1.0], [0.0, 0.0], (105, 105))
    assert p.cells == 2
    c = coverage([edge, edge, 1.0], [edge, 1.0, edge], (105, 105))
    assert c.cells == 3


def test_metrics_on_empty_input() -> None:
    assert residual_pattern([], [], [], [], (100, 100)).cells == 0
    assert coverage([], [], (100, 100)).cells == 0


def test_residual_pattern_degenerate() -> None:
    # Constant residuals, one filled cell, NaN and outside points.
    p = residual_pattern(
        [2.0, 5.0, np.nan, 200.0], [2.0, 5.0, 5.0, 5.0], [1.0] * 4, [0.0] * 4, (99, 99)
    )
    assert (p.moran_i, p.z, p.cells) == (0.0, 0.0, 1)
    with pytest.raises(ValueError, match="at least 2"):
        residual_pattern([1.0], [1.0], [0.0], [0.0], (9, 9), grid=1)
    with pytest.raises(ValueError, match="positive"):
        residual_pattern([1.0], [1.0], [0.0], [0.0], (9, -1))
    with pytest.raises(ValueError, match="same size"):
        residual_pattern([1.0], [1.0], [0.0, 1.0], [0.0], (9, 9))


# ---------------------------------------------------------------- grades


def _cov(cells: int) -> Coverage:
    return Coverage(cells, 16, 0.9)


GOOD = GradeInputs(
    solved=True,
    verifier_ce90_m=2.0,
    estimated_ce90_m=1.8,
    coverage=_cov(14),
    shift_only=False,
    correction_m=8.0,
    vendor_ce90_m=5.0,
    pattern_z=0.5,
    pattern_m=0.0,
)


def _r(params: GradeParams | None = None, **changes: object) -> GradeResult:
    m = dataclasses.replace(GOOD, **changes)  # type: ignore[arg-type]
    return grade(m, params or GradeParams())


def test_grade_a() -> None:
    r = grade(GOOD)
    assert (r.grade, r.action, r.reasons) == (Grade.A, Action.PUBLISH, ())
    assert r.verified
    assert not r.review
    assert r.ce90_m == 2.0


@pytest.mark.parametrize(
    ("changes", "expected", "reason"),
    [
        ({"verifier_ce90_m": 3.0, "estimated_ce90_m": 3.0}, Grade.A, None),
        ({"verifier_ce90_m": 4.5, "estimated_ce90_m": 4.0}, Grade.B, "CE90 above target"),
        ({"verifier_ce90_m": 6.5, "estimated_ce90_m": 6.0}, Grade.D, "check points fail"),
        ({"coverage": _cov(12)}, Grade.A, None),
        ({"coverage": _cov(11)}, Grade.B, "coverage below grade A"),
        ({"coverage": _cov(8)}, Grade.B, "coverage below grade A"),
        ({"coverage": _cov(7)}, Grade.C, "coverage under minimum"),
        ({"coverage": Coverage(48, 64, 0.9)}, Grade.A, None),
        ({"shift_only": True}, Grade.C, "shift-only model"),
        ({"pattern_z": 3.0, "pattern_m": 1.5}, Grade.B, "residual pattern (1.50 m)"),
        ({"correction_m": 15.0}, Grade.A, None),
        ({"correction_m": 15.1}, Grade.D, "correction implausible"),
        ({"verifier_ce90_m": None}, Grade.B, "verification not possible"),
        ({"relative": True}, Grade.C, NOT_CHECKED),
    ],
)
def test_grade_criteria(changes: dict[str, object], expected: Grade, reason: str | None) -> None:
    r = _r(**changes)
    assert r.grade == expected
    assert r.reasons == ((reason,) if reason else ())


def test_grade_takes_the_worst_and_lists_every_reason() -> None:
    r = _r(coverage=_cov(9), shift_only=True, pattern_z=9.0, pattern_m=2.0)
    assert r.grade == Grade.C
    assert r.reasons == ("coverage below grade A", "shift-only model", "residual pattern (2.00 m)")


def test_a_relative_result_is_c_at_best_and_can_be_worse() -> None:
    """A block with no orthophoto: never above C, and a poor agreement still fails."""
    r = _r(relative=True, verifier_ce90_m=None, estimated_ce90_m=7.0)
    assert r.grade == Grade.D
    assert NOT_CHECKED in r.reasons


def test_a_large_relative_correction_still_exports_graded_c() -> None:
    """With no orthophoto, a large move only aligns the images with each other (the vendor
    RPC 217 m off on La Crau, 13 Dec): C and exported, not D, and the reason says so."""
    r = _r(relative=True, correction_m=217.0)
    assert (r.grade, r.action) == (Grade.C, Action.PUBLISH_SHIFT_ONLY)
    assert r.reasons == ("correction 217 m, relative to the other images", NOT_CHECKED)
    assert _r(correction_m=217.0).grade == Grade.D  # against an orthophoto it is implausible


def test_a_pattern_under_the_minimum_size_does_not_count() -> None:
    small = {"pattern_z": 9.0, "pattern_m": 1.04}  # La Crau aft's size
    assert _r(**small).grade == Grade.A  # under the 1.5 m default
    assert _r(**small, params=GradeParams(pattern_min_share=0.0)).grade == Grade.B


@pytest.mark.parametrize(
    ("target", "ce90", "expected"),
    [(3.0, 2.9, Grade.A), (3.0, 4.0, Grade.B), (3.0, 7.0, Grade.D),
     (5.0, 4.0, Grade.A), (5.0, 7.0, Grade.B), (10.0, 7.0, Grade.A), (10.0, 21.0, Grade.D)],
)  # fmt: skip
def test_the_mission_target_moves_the_gate(target: float, ce90: float, expected: Grade) -> None:
    r = _r(GradeParams(target_m=target), verifier_ce90_m=ce90, estimated_ce90_m=ce90)
    assert r.grade == expected


def test_the_target_must_be_positive() -> None:
    for bad in (0.0, -3.0, math.nan):
        with pytest.raises(ValueError, match="target_m"):
            GradeParams(target_m=bad)


def test_the_pattern_minimum_follows_the_target() -> None:
    pattern = {"pattern_z": 9.0, "pattern_m": 2.0}
    assert _r(**pattern).grade == Grade.B  # past 1.5 m, half the 3 m target
    assert _r(GradeParams(target_m=5.0), **pattern).grade == Grade.A  # under 2.5 m


def test_unverified_grades_on_the_estimate() -> None:
    r = _r(verifier_ce90_m=None, estimated_ce90_m=7.0)
    assert r.grade == Grade.D
    assert r.ce90_m == 7.0
    assert not r.verified
    assert r.review
    assert "estimated CE90 over 2 x target" in r.reasons


def test_verifier_decides_and_disagreement_is_flagged() -> None:
    r = _r(verifier_ce90_m=2.9, estimated_ce90_m=1.5)
    assert r.grade == Grade.A
    assert r.review
    assert r.reasons == ("verifier and estimate disagree",)
    # The verifier's CE90 decides even when the estimate is within target.
    assert _r(verifier_ce90_m=6.1, estimated_ce90_m=1.0).grade == Grade.D


def test_unsolved_is_f() -> None:
    r = _r(solved=False)
    assert (r.grade, r.action, r.review) == (Grade.F, Action.RAW_RPC, True)
    eros = _r(solved=False, eros_c=True)
    assert eros.action == Action.NOT_REGISTERED
    assert math.isnan(eros.ce90_m)


def test_grade_actions() -> None:
    assert _r(coverage=_cov(9)).action == Action.PUBLISH_WITH_ERROR_MAP
    assert _r(shift_only=True).action == Action.PUBLISH_SHIFT_ONLY
    assert _r(correction_m=99.0).action == Action.RETRY


def test_params_are_configurable() -> None:
    r = _r(GradeParams(target_m=1.5, a_coverage=1.0))
    assert r.grade == Grade.B
    assert r.reasons == ("CE90 above target", "coverage below grade A")


_BAD_NUMBERS = [
    ({field: value}, field)
    for field in (
        "estimated_ce90_m",
        "correction_m",
        "vendor_ce90_m",
        "verifier_ce90_m",
        "pattern_m",
    )
    for value in (math.nan, math.inf, -1.0)
]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        *_BAD_NUMBERS,
        ({"vendor_ce90_m": 0.0}, "vendor_ce90_m"),
        ({"pattern_z": math.nan}, "pattern_z"),
        ({"coverage": _cov(17)}, "coverage"),
        ({"coverage": _cov(-1)}, "coverage"),
    ],
)
def test_grade_rejects_bad_inputs(changes: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _r(**changes)


@settings(max_examples=200, deadline=None)
@given(
    ce90=st.floats(0, 20),
    cells=st.integers(0, 16),
    shift_only=st.booleans(),
    z=st.floats(-5, 20),
    verified=st.booleans(),
)
def test_grade_is_monotone(
    ce90: float, cells: int, shift_only: bool, z: float, verified: bool
) -> None:
    """Making any measure worse never improves the grade."""
    base = dataclasses.replace(
        GOOD,
        verifier_ce90_m=ce90 if verified else None,
        estimated_ce90_m=ce90,
        coverage=_cov(cells),
        shift_only=shift_only,
        pattern_z=z,
    )
    g = grade(base).grade
    worse = [
        dataclasses.replace(
            base, estimated_ce90_m=ce90 + 1.0, verifier_ce90_m=ce90 + 1.0 if verified else None
        ),
        dataclasses.replace(base, coverage=_cov(max(cells - 1, 0))),
        dataclasses.replace(base, shift_only=True),
        dataclasses.replace(base, pattern_z=z + 1.0),
        dataclasses.replace(base, verifier_ce90_m=None),
    ]
    for w in worse:
        assert grade(w).grade >= g


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(3, 2000), st.booleans())
def test_hull_prefilter_matches_full_hull(seed: int, n: int, snapped: bool) -> None:
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 1e4, (2, n))
    if snapped:  # many collinear and repeated points
        x = np.round(x / 1000) * 1000
    pts = np.column_stack((x, y)).astype(np.float32)
    assert _hull_area(x, y) == pytest.approx(cv2.contourArea(cv2.convexHull(pts)), rel=1e-9)
