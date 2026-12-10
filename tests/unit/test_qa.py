from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from georeg.qa.grade import Action, Grade, GradeInputs, GradeParams, grade
from georeg.qa.metrics import check_error, coverage, residual_pattern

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

GOOD = GradeInputs(
    solved=True,
    verifier_ce90_m=2.0,
    estimated_ce90_m=1.8,
    coverage_cells=14,
    shift_only=False,
    correction_m=8.0,
    vendor_ce90_m=5.0,
    pattern_z=0.5,
)


def _g(**changes: object) -> tuple[Grade, tuple[str, ...]]:
    r = grade(dataclasses.replace(GOOD, **changes))  # type: ignore[arg-type]
    return r.grade, r.reasons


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
        ({"coverage_cells": 12}, Grade.A, None),
        ({"coverage_cells": 11}, Grade.B, "coverage below grade A"),
        ({"coverage_cells": 8}, Grade.B, "coverage below grade A"),
        ({"coverage_cells": 7}, Grade.C, "coverage under minimum"),
        ({"shift_only": True}, Grade.C, "shift-only model"),
        ({"pattern_z": 3.0}, Grade.B, "residual pattern"),
        ({"correction_m": 15.0}, Grade.A, None),
        ({"correction_m": 15.1}, Grade.D, "correction implausible"),
        ({"verifier_ce90_m": None}, Grade.B, "verification not possible"),
    ],
)
def test_grade_criteria(changes: dict[str, object], expected: Grade, reason: str | None) -> None:
    g, reasons = _g(**changes)
    assert g == expected
    assert reasons == ((reason,) if reason else ())


def test_grade_takes_the_worst_and_lists_every_reason() -> None:
    g, reasons = _g(coverage_cells=9, shift_only=True, pattern_z=9.0)
    assert g == Grade.C
    assert reasons == ("coverage below grade A", "shift-only model", "residual pattern")


def test_unverified_grades_on_the_estimate() -> None:
    r = grade(dataclasses.replace(GOOD, verifier_ce90_m=None, estimated_ce90_m=7.0))
    assert r.grade == Grade.D
    assert r.ce90_m == 7.0
    assert not r.verified
    assert r.review
    assert "estimated CE90 over 2 x target" in r.reasons


def test_verifier_decides_and_disagreement_is_flagged() -> None:
    r = grade(dataclasses.replace(GOOD, verifier_ce90_m=2.9, estimated_ce90_m=1.5))
    assert r.grade == Grade.A
    assert r.review
    assert r.reasons == ("verifier and estimate disagree",)
    # The verifier's CE90 decides even when the estimate is within target.
    assert _g(verifier_ce90_m=6.1, estimated_ce90_m=1.0)[0] == Grade.D


def test_unsolved_is_f() -> None:
    r = grade(dataclasses.replace(GOOD, solved=False))
    assert (r.grade, r.action, r.review) == (Grade.F, Action.RAW_RPC, True)
    eros = grade(dataclasses.replace(GOOD, solved=False, eros_c=True))
    assert eros.action == Action.NOT_REGISTERED
    assert math.isnan(eros.ce90_m)


def test_grade_actions() -> None:
    assert grade(dataclasses.replace(GOOD, coverage_cells=9)).action == (
        Action.PUBLISH_WITH_ERROR_MAP
    )
    assert grade(dataclasses.replace(GOOD, shift_only=True)).action == Action.PUBLISH_SHIFT_ONLY
    assert grade(dataclasses.replace(GOOD, correction_m=99.0)).action == Action.RETRY


def test_params_are_configurable() -> None:
    strict = GradeParams(target_m=1.5, a_cells=16)
    assert grade(GOOD, strict).grade == Grade.B
    assert grade(GOOD, strict).reasons == ("CE90 above target", "coverage below grade A")


@pytest.mark.parametrize(
    "field", ["estimated_ce90_m", "correction_m", "vendor_ce90_m", "verifier_ce90_m"]
)
@pytest.mark.parametrize("value", [math.nan, math.inf, -1.0])
def test_grade_rejects_bad_numbers(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        grade(dataclasses.replace(GOOD, **{field: value}))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"vendor_ce90_m": 0.0}, "vendor_ce90_m"),
        ({"pattern_z": math.nan}, "pattern_z"),
        ({"coverage_cells": 17}, "coverage_cells"),
        ({"coverage_cells": -1}, "coverage_cells"),
    ],
)
def test_grade_rejects_bad_inputs(changes: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        grade(dataclasses.replace(GOOD, **changes))  # type: ignore[arg-type]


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
        coverage_cells=cells,
        shift_only=shift_only,
        pattern_z=z,
    )
    g = grade(base).grade
    worse = [
        dataclasses.replace(base, estimated_ce90_m=ce90 + 1.0, verifier_ce90_m=None)
        if not verified
        else dataclasses.replace(base, verifier_ce90_m=ce90 + 1.0, estimated_ce90_m=ce90 + 1.0),
        dataclasses.replace(base, coverage_cells=max(cells - 1, 0)),
        dataclasses.replace(base, shift_only=True),
        dataclasses.replace(base, pattern_z=z + 1.0),
        dataclasses.replace(base, verifier_ce90_m=None),
    ]
    for w in worse:
        assert grade(w).grade >= g
