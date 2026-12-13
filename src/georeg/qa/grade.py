"""Grades A to F (architecture, "Grades" and "Independent verification"; SRS section 9).

=====  ========================================================  =============================
Grade  Meaning                                                   Action
=====  ========================================================  =============================
A      CE90 within target, coverage >= 12 of 16, no pattern      Publish refined RPC
B      Within 2 x target, or coverage 8 to 11 cells              Publish with error map
C      Shift-only model used, or coverage under 8 cells          Publish shift-only, flagged
D      Correction implausible or check points fail               Retry through the ladder
F      Nothing usable                                            Raw RPC (EROS C: not
                                                                 registered)
=====  ========================================================  =============================

Each criterion gives a grade on its own and the result takes the worst. If no matcher
family other than the main run's finds check points, verification is not possible and
the grade is capped at B. The CE90 that decides is the verifier's; when it differs from
the main run's own estimate by more than ``review_gap_m`` the result is flagged for
review even if both are within target.

All thresholds are ``GradeParams`` fields, configurable by an administrator (SRS). Their
defaults are the architecture's starting values, to be tuned on the benchmark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Final

from georeg.qa.metrics import Coverage


class Grade(IntEnum):
    """Higher is worse, so the worst of several grades is ``max``."""

    A = 0
    B = 1
    C = 2
    D = 3
    F = 4


class Action(StrEnum):
    PUBLISH = "publish refined RPC"
    PUBLISH_WITH_ERROR_MAP = "publish refined RPC with the predicted-error map"
    PUBLISH_SHIFT_ONLY = "publish shift-only RPC, flagged"
    RETRY = "retry through the fallback ladder"
    RAW_RPC = "publish raw RPC with vendor CE90 as its stated accuracy"
    NOT_REGISTERED = "report as not registered"


@dataclass(frozen=True, slots=True)
class GradeParams:
    """Grade thresholds. Defaults are the architecture's starting values."""

    #: Accuracy target: CE90 against the orthophoto, in metres. Set per mission (Lior, 12
    #: Dec: 3, 5 or 10 m, 3 m by default; see :data:`georeg.qa.targets.TARGET_RANGE_M`).
    target_m: float = 3.0
    #: Grade B allows CE90 up to this multiple of the target; beyond it check points fail.
    b_factor: float = 2.0
    #: Share of coverage cells for grade A, and the least for grade B (12 and 8 of the
    #: architecture's 4 x 4 grid).
    a_coverage: float = 0.75
    b_coverage: float = 0.5
    #: A solved shift above this multiple of the vendor CE90 is a likely wrong lock.
    max_correction_factor: float = 3.0
    #: Verifier and main-run CE90 further apart than this are flagged for review.
    review_gap_m: float = 1.0
    #: Residual pattern: Moran's I z-score (the higher of the two axes) at or above this
    #: counts as a pattern.
    pattern_z: float = 3.0
    #: A pattern smaller than this share of the target does not lower the grade (1.5 m at
    #: the 3 m target). Thousands of tie points make sub-metre drifts significant;
    #: higher-order bias terms gave no cross-validated gain on them. At 0 every significant
    #: one counts.
    pattern_min_share: float = 0.5

    def __post_init__(self) -> None:
        if not (math.isfinite(self.target_m) and self.target_m > 0.0):
            raise ValueError("target_m must be a positive number of metres")


@dataclass(frozen=True, slots=True)
class GradeInputs:
    """What the run and the verifier measured for one image."""

    #: The solve produced a correction at all.
    solved: bool
    #: CE90 in metres from the verifier, or None when no different family found points.
    verifier_ce90_m: float | None
    #: The main run's own CE90 estimate in metres (residuals and covariance).
    estimated_ce90_m: float
    #: Grid coverage of the inliers (``metrics.coverage``).
    coverage: Coverage
    #: The solved model is shift-only (the affine terms were not estimable).
    shift_only: bool
    #: Size of the solved correction on the ground, in metres.
    correction_m: float
    #: The vendor's stated CE90 for the image, in metres.
    vendor_ce90_m: float
    #: Moran's I z-score of the residuals (``metrics.residual_pattern``).
    pattern_z: float
    #: Size of that pattern on the ground, metres (``ResidualPattern.p90`` times the GSD).
    pattern_m: float
    #: EROS C images are never published with their raw RPC (architecture).
    eros_c: bool = False
    #: Graded by agreement with other images alone, with no orthophoto (Lior, 12 Dec):
    #: C at best, and marked as not checked against one.
    relative: bool = False

    @classmethod
    def unsolved(cls, vendor_ce90_m: float, *, eros_c: bool = False) -> GradeInputs:
        """A run that produced no correction (graded F whatever the other fields say)."""
        return cls(
            solved=False,
            verifier_ce90_m=None,
            estimated_ce90_m=0.0,
            coverage=Coverage(0, 16, 0.0),
            shift_only=False,
            correction_m=0.0,
            vendor_ce90_m=vendor_ce90_m,
            pattern_z=0.0,
            pattern_m=0.0,
            eros_c=eros_c,
        )


@dataclass(frozen=True, slots=True)
class GradeResult:
    grade: Grade
    action: Action
    #: Why the grade is not A, one line per criterion that lowered it.
    reasons: tuple[str, ...]
    #: The CE90 the grade used, in metres: the verifier's when there is one.
    ce90_m: float
    verified: bool
    #: Send to the review queue (D and F, or verifier and estimate disagree).
    review: bool


#: Why a relative result is graded C at best.
NOT_CHECKED: Final = (
    "not checked against an orthophoto: graded by its agreement with the other images"
)

_ACTIONS = {
    Grade.A: Action.PUBLISH,
    Grade.B: Action.PUBLISH_WITH_ERROR_MAP,
    Grade.C: Action.PUBLISH_SHIFT_ONLY,
    Grade.D: Action.RETRY,
}


def _check(m: GradeInputs) -> None:
    for name in ("estimated_ce90_m", "correction_m", "verifier_ce90_m", "pattern_m"):
        value = getattr(m, name)
        if value is not None and not (math.isfinite(value) and value >= 0.0):
            raise ValueError(f"{name} must be finite and non-negative")
    if not (math.isfinite(m.vendor_ce90_m) and m.vendor_ce90_m > 0.0):
        raise ValueError("vendor_ce90_m must be finite and positive")
    if not math.isfinite(m.pattern_z):
        raise ValueError("pattern_z must be finite")
    if not 0 <= m.coverage.cells <= m.coverage.total:
        raise ValueError("coverage cells must be 0 to the grid total")


def grade(m: GradeInputs, p: GradeParams = GradeParams()) -> GradeResult:
    """Grade one image result."""
    if not m.solved:
        fail = Action.NOT_REGISTERED if m.eros_c else Action.RAW_RPC
        return GradeResult(Grade.F, fail, ("no solution",), math.nan, False, True)
    _check(m)
    verified = m.verifier_ce90_m is not None
    ce90 = m.verifier_ce90_m if m.verifier_ce90_m is not None else m.estimated_ce90_m
    share = m.coverage.cells / m.coverage.total

    found: list[tuple[Grade, str]] = []
    if m.correction_m > p.max_correction_factor * m.vendor_ce90_m:
        # Against an orthophoto a correction that large is implausible. A relative result
        # only aligns the images with each other, so it says nothing about the ground; it
        # is still exported, graded C (Lior, 13 Dec), and the reason says how far it moved.
        if m.relative:
            found.append(
                (Grade.C, f"correction {m.correction_m:.0f} m, relative to the other images")
            )
        else:
            found.append((Grade.D, "correction implausible"))
    if ce90 > p.b_factor * p.target_m:
        found.append(
            (Grade.D, "check points fail" if verified else "estimated CE90 over 2 x target")
        )
    elif ce90 > p.target_m:
        found.append((Grade.B, "CE90 above target"))
    if share < p.b_coverage:
        found.append((Grade.C, "coverage under minimum"))
    elif share < p.a_coverage:
        found.append((Grade.B, "coverage below grade A"))
    if m.shift_only:
        found.append((Grade.C, "shift-only model"))
    if m.pattern_z >= p.pattern_z and m.pattern_m >= p.pattern_min_share * p.target_m:
        found.append((Grade.B, f"residual pattern ({m.pattern_m:.2f} m)"))
    if not verified:
        found.append((Grade.B, "verification not possible"))
    if m.relative:
        found.append((Grade.C, NOT_CHECKED))

    g = max((f[0] for f in found), default=Grade.A)
    gap = verified and abs(ce90 - m.estimated_ce90_m) > p.review_gap_m
    reasons = tuple(r for _, r in found) + (("verifier and estimate disagree",) if gap else ())
    return GradeResult(g, _ACTIONS[g], reasons, ce90, verified, g >= Grade.D or gap)
