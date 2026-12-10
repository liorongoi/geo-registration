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


@dataclass(frozen=True, slots=True)
class CheckError:
    """Horizontal error at check points, in the units of the residuals (m or px)."""

    #: Points with finite residuals.
    n: int
    #: 90th percentile of the radial error.
    ce90: float
    #: Root mean square of the radial error.
    rmse: float


def check_error(dx: ArrayLike, dy: ArrayLike) -> CheckError:
    """CE90 and RMSE from per-point residuals on two horizontal axes.

    CE90 is the empirical 90th percentile of the radial error, not 2.146 sigma: it holds
    when the errors are not circular or not normal. Non-finite residuals are skipped;
    with no finite residual both values are NaN.
    """
    x = np.asarray(dx, dtype=np.float64).ravel()
    y = np.asarray(dy, dtype=np.float64).ravel()
    if x.size != y.size:
        raise ValueError("dx and dy must have the same size")
    r = np.hypot(x, y)
    r = r[np.isfinite(r)]
    if not r.size:
        return CheckError(0, math.nan, math.nan)
    return CheckError(r.size, float(np.percentile(r, 90.0)), float(np.sqrt(np.mean(r * r))))


def _cells(li: F64, si: F64, shape: tuple[int, int], grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid cell (row-major) of each point inside the scene, and the inside mask."""
    rows, cols = shape
    if rows <= 0 or cols <= 0:
        raise ValueError("shape must be positive")
    inside = (li >= 0) & (li < rows) & (si >= 0) & (si < cols)  # False for NaN
    # Clipped: rounding can put a point just inside the last row or column in cell `grid`.
    r = np.minimum((li[inside] * (grid / rows)).astype(np.intp), grid - 1)
    c = np.minimum((si[inside] * (grid / cols)).astype(np.intp), grid - 1)
    return r * grid + c, inside


@dataclass(frozen=True, slots=True)
class Coverage:
    """How well tie points spread over the scene."""

    #: Cells of the grid holding at least ``min_per_cell`` points.
    cells: int
    #: Cells in the grid (16 for the architecture's 4 x 4 grid).
    total: int
    #: Convex-hull area of the points over the scene area, 0 to 1.
    hull_ratio: float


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
    li = np.asarray(line, dtype=np.float64).ravel()
    si = np.asarray(samp, dtype=np.float64).ravel()
    if li.shape != si.shape:
        raise ValueError("line and samp must have the same size")
    cell, inside = _cells(li, si, shape, grid)
    li, si = li[inside], si[inside]
    counts = np.bincount(cell, minlength=grid * grid)
    cells = int(np.count_nonzero(counts >= min_per_cell))
    hull = 0.0
    if li.size >= 3:
        pts = np.column_stack((si, li)).astype(np.float32)
        hull = float(cv2.contourArea(cv2.convexHull(pts))) / (shape[0] * shape[1])
    return Coverage(cells, grid * grid, min(hull, 1.0))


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


def _moran(values: F64, filled: np.ndarray) -> tuple[float, float]:
    """Moran's I and z-score over the filled cells of a 2-D grid, rook adjacency."""
    n = int(filled.sum())
    if n < 3:
        return 0.0, 0.0
    x = np.where(filled, values - values[filled].mean(), 0.0)
    # Each unordered neighbour pair counted once, both cells filled.
    pair_h = filled[:, 1:] & filled[:, :-1]
    pair_v = filled[1:, :] & filled[:-1, :]
    s0 = 2.0 * float(pair_h.sum() + pair_v.sum())  # ordered pairs: w_ij = w_ji = 1
    den = float(np.sum(x * x))
    if s0 == 0.0 or den == 0.0:
        return 0.0, 0.0
    cross = float(np.sum(x[:, 1:] * x[:, :-1] * pair_h) + np.sum(x[1:, :] * x[:-1, :] * pair_v))
    i = (n / s0) * (2.0 * cross) / den
    # Variance under normality (Cliff and Ord): S1 = 2 S0, S2 = 4 sum(d_i^2) for binary
    # symmetric weights, d_i the neighbour count of cell i.
    deg = np.zeros(filled.shape)
    deg[:, 1:] += pair_h
    deg[:, :-1] += pair_h
    deg[1:, :] += pair_v
    deg[:-1, :] += pair_v
    s1, s2 = 2.0 * s0, 4.0 * float(np.sum(deg * deg))
    e = -1.0 / (n - 1)
    var = (n * n * s1 - n * s2 + 3.0 * s0 * s0) / ((n * n - 1) * s0 * s0) - e * e
    return i, (i - e) / math.sqrt(var) if var > 0.0 else 0.0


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
    arrays = [np.asarray(a, dtype=np.float64).ravel() for a in (line, samp, dx, dy)]
    if len({a.size for a in arrays}) != 1:
        raise ValueError("line, samp, dx and dy must have the same size")
    li, si, ex, ey = arrays
    ok = np.isfinite(ex) & np.isfinite(ey)
    cell, inside = _cells(li[ok], si[ok], shape, grid)
    ex, ey = ex[ok][inside], ey[ok][inside]
    size = grid * grid
    count = np.bincount(cell, minlength=size)
    filled = (count > 0).reshape(grid, grid)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = (np.bincount(cell, ex, size) / count).reshape(grid, grid)
        my = (np.bincount(cell, ey, size) / count).reshape(grid, grid)
    best = max(_moran(mx, filled), _moran(my, filled), key=lambda t: t[1])
    return ResidualPattern(best[0], best[1], int(filled.sum()))
