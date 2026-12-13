"""QA metrics (architecture, "Metrics"): check-point error, coverage and residual pattern.

Each takes plain arrays, so the same code scores the main run and the verifier. All are
vectorised and O(n) in the number of points: a scene has tens of thousands of tie points
and the grade is computed after every fallback rung.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import ArrayLike

from georeg.geometry._kernels import F64

#: CE90 of a circular normal error is 2.146 sigma per axis (architecture, error budget).
CE90_PER_SIGMA = 2.146
#: LE90 over one sigma of a normal (one-dimensional) error.
LE90_PER_SIGMA = 1.645


@dataclass(frozen=True, slots=True)
class CheckError:
    """Horizontal error at check points, in the units of the residuals (m or px)."""

    #: Points with finite residuals.
    n: int
    #: 90th percentile of the radial error.
    ce90: float
    #: Root mean square of the radial error.
    rmse: float


def _flat(names: str, *arrays: ArrayLike) -> list[F64]:
    """Flat float64 copies of ``arrays``, which must all have the same size."""
    out = [np.asarray(a, dtype=np.float64).ravel() for a in arrays]
    if len({a.size for a in out}) != 1:
        raise ValueError(f"{names} must have the same size")
    return out


def check_error(dx: ArrayLike, dy: ArrayLike) -> CheckError:
    """CE90 and RMSE from per-point residuals on two horizontal axes.

    CE90 is the empirical 90th percentile of the radial error, not 2.146 sigma: it holds
    when the errors are not circular or not normal. Non-finite residuals are skipped;
    with no finite residual both values are NaN.
    """
    r = np.hypot(*_flat("dx and dy", dx, dy))
    r = r[np.isfinite(r)]
    if not r.size:
        return CheckError(0, math.nan, math.nan)
    return CheckError(r.size, float(np.percentile(r, 90.0)), float(np.sqrt(np.mean(r * r))))


def _cells(
    li: F64, si: F64, shape: tuple[int, int], grid: int, keep: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Row-major grid cell of each point inside the scene (and in ``keep``), and the mask."""
    rows, cols = shape
    if rows <= 0 or cols <= 0:
        raise ValueError("shape must be positive")
    mask = (li >= 0) & (li < rows) & (si >= 0) & (si < cols)  # False for NaN
    if keep is not None:
        mask &= keep
    # Clipped: rounding can put a point just inside the last row or column in cell `grid`.
    r = np.minimum((li[mask] * (grid / rows)).astype(np.intp), grid - 1)
    c = np.minimum((si[mask] * (grid / cols)).astype(np.intp), grid - 1)
    return r * grid + c, mask


@dataclass(frozen=True, slots=True)
class Coverage:
    """How well tie points spread over the scene."""

    #: Cells of the grid holding at least ``min_per_cell`` points.
    cells: int
    #: Cells in the grid (16 for the architecture's 4 x 4 grid).
    total: int
    #: Convex-hull area of the points over the scene area, 0 to 1.
    hull_ratio: float
    #: Points in each cell, row by row from the scene's first lines (the PDF report's
    #: spread table).
    counts: tuple[int, ...] = ()


def _hull_area(x: np.ndarray, y: np.ndarray) -> float:
    """Convex-hull area of points (x, y), float32 as OpenCV takes them.

    Points strictly inside the octagon of the eight extreme points (Akl-Toussaint) cannot
    be on the hull, so they are dropped first: of 20 000 scattered points a few hundred are
    left, so the hull takes a third of the time.
    """
    pts = np.empty((x.size, 2), np.float32)
    pts[:, 0], pts[:, 1] = x, y
    px, py = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    keys = (px, py, px + py, px - py)
    ext = [k.argmin() for k in keys] + [k.argmax() for k in keys]
    # Left, top-left, top, top-right, right, bottom-right, bottom, bottom-left.
    order = [ext[0], ext[2], ext[1], ext[7], ext[4], ext[6], ext[5], ext[3]]
    ox, oy = px[order], py[order]
    nx, ny = np.roll(ox, -1), np.roll(oy, -1)
    turn = math.copysign(1.0, float(np.sum(ox * ny - nx * oy)))  # the ring's orientation
    inside = np.ones(x.size, bool)
    for ax, ay, bx, by in zip(ox, oy, nx, ny, strict=True):
        inside &= turn * ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) > 0.0
    cand = pts[~inside]
    return float(cv2.contourArea(cv2.convexHull(cand))) if len(cand) >= 3 else 0.0


def coverage(
    line: ArrayLike,
    samp: ArrayLike,
    shape: tuple[int, int],
    *,
    grid: int = 4,
    min_per_cell: int = 1,
) -> Coverage:
    """Grid coverage and convex-hull share of points at image positions (line, samp).

    ``shape`` is the scene's (lines, samples). Points outside it or non-finite are skipped.
    """
    if grid < 1 or min_per_cell < 1:
        raise ValueError("grid and min_per_cell must be at least 1")
    li, si = _flat("line and samp", line, samp)
    cell, mask = _cells(li, si, shape, grid)
    counts = np.bincount(cell, minlength=grid * grid)
    cells = int(np.count_nonzero(counts >= min_per_cell))
    hull = _hull_area(si[mask], li[mask]) / (shape[0] * shape[1]) if cell.size >= 3 else 0.0
    return Coverage(cells, grid * grid, min(hull, 1.0), tuple(int(n) for n in counts))


@dataclass(frozen=True, slots=True)
class ResidualPattern:
    """Spatial autocorrelation of residuals (Moran's I on a grid of cell means)."""

    #: Moran's I of the worse axis: about 0 for random residuals, towards 1 when
    #: neighbouring areas err the same way.
    moran_i: float
    #: Its z-score against no autocorrelation (normal approximation).
    z: float
    #: Cells with points, out of grid x grid.
    cells: int
    #: Size of the coherent part: the 90th percentile length of the per-cell mean
    #: residual vectors about their mean, in the residuals' units (with few points per
    #: cell it includes their noise, about 2 sigma / sqrt(points per cell)). Moran's I
    #: says whether there is a pattern, not how large; averaging many points per cell
    #: makes a tiny one significant.
    p90: float


@dataclass(frozen=True, slots=True)
class _Rook:
    """Rook adjacency between the filled cells of a grid, and its Moran's I moments."""

    filled: np.ndarray
    pair_h: np.ndarray  # each unordered horizontal pair once, both cells filled
    pair_v: np.ndarray
    n: int
    s0: float  # sum of weights over ordered pairs (w_ij = w_ji = 1)
    var: float  # variance of I under normality (Cliff and Ord); 0 when undefined

    @classmethod
    def of(cls, filled: np.ndarray) -> _Rook:
        pair_h = filled[:, 1:] & filled[:, :-1]
        pair_v = filled[1:, :] & filled[:-1, :]
        deg = np.zeros(filled.shape)  # neighbour count d_i of each cell
        deg[:, 1:] += pair_h
        deg[:, :-1] += pair_h
        deg[1:, :] += pair_v
        deg[:-1, :] += pair_v
        n, s0 = int(filled.sum()), float(deg.sum())
        var = 0.0
        if n >= 3 and s0 > 0.0:
            # Binary symmetric weights: S1 = 2 S0, S2 = 4 sum(d_i^2).
            s1, s2 = 2.0 * s0, 4.0 * float(np.sum(deg * deg))
            e = -1.0 / (n - 1)
            var = (n * n * s1 - n * s2 + 3.0 * s0 * s0) / ((n * n - 1) * s0 * s0) - e * e
        return cls(filled, pair_h, pair_v, n, s0, var)

    def moran(self, values: F64) -> tuple[float, float]:
        """Moran's I and z-score of per-cell ``values`` over the filled cells."""
        if self.var <= 0.0:
            return 0.0, 0.0
        f = self.filled
        x = np.where(f, values - values[f].mean(), 0.0)
        den = float(np.sum(x * x))
        if den == 0.0:
            return 0.0, 0.0
        cross = float(
            np.sum(x[:, 1:] * x[:, :-1] * self.pair_h) + np.sum(x[1:, :] * x[:-1, :] * self.pair_v)
        )
        i = (self.n / self.s0) * (2.0 * cross) / den
        return i, (i + 1.0 / (self.n - 1)) / math.sqrt(self.var)


def residual_pattern(
    line: ArrayLike,
    samp: ArrayLike,
    dx: ArrayLike,
    dy: ArrayLike,
    shape: tuple[int, int],
    *,
    grid: int = 8,
) -> ResidualPattern:
    """Whether residuals (dx, dy) at image positions (line, samp) are spatially coherent.

    Residuals are averaged per cell of a ``grid`` x ``grid`` grid over the scene, which
    keeps the test O(n) and averages out matching noise; Moran's I with rook neighbours
    is then computed per axis and the axis with the higher z-score is reported. Taking
    the higher of two z-scores roughly doubles the false-alarm rate of a single test at
    the same threshold; ``GradeParams.pattern_z`` is set with that in mind.
    Unmodelled terrain, height-model errors and jitter show as coherent residuals.
    """
    if grid < 2:
        raise ValueError("grid must be at least 2")
    li, si, ex, ey = _flat("line, samp, dx and dy", line, samp, dx, dy)
    cell, mask = _cells(li, si, shape, grid, np.isfinite(ex) & np.isfinite(ey))
    size = grid * grid
    count = np.bincount(cell, minlength=size)
    rook = _Rook.of((count > 0).reshape(grid, grid))
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = (np.bincount(cell, ex[mask], size) / count).reshape(grid, grid)
        my = (np.bincount(cell, ey[mask], size) / count).reshape(grid, grid)
    best = max(rook.moran(mx), rook.moran(my), key=lambda t: t[1])
    p90 = 0.0
    if rook.n:  # around the mean, as Moran's I is: a uniform offset is no pattern
        fx, fy = mx[rook.filled], my[rook.filled]
        p90 = check_error(fx - fx.mean(), fy - fy.mean()).ce90
    return ResidualPattern(best[0], best[1], rook.n, p90)
