"""Joint bias adjustment of a block of images (Grodecki and Dial, PE&RS 2003).

Every image keeps the image-space bias model of :mod:`georeg.geometry.bias` (a shift, or a
shift plus linear drift, added to its RPC). The block is solved as one least-squares
problem with three kinds of observation:

* **control**: an image point whose ground position is known, from the orthophoto and the
  height model (Pipeline B's tie points). It fixes the block absolutely.
* **tie points**: one unknown ground point seen in two or more images (Pipeline A). Each
  sighting pulls the images to agree; the point's height is held near the height model's
  with its own uncertainty, since near-parallel views cannot fix it.
* **priors**: the vendor's stated accuracy, a weak pull of each bias towards zero, so that
  an image with no control still has a place (and a block with no orthophoto at all is
  solvable: its images agree with each other, as accurate as the vendor's RPCs together).
* **datum**, in each group of tied images with no control: the tie points fix how the images sit
  against each other, not where the block sits on the ground; moving every image alike
  barely changes them, so even a stated prior lets the block drift (La Crau with no
  orthophoto: 4 km, 13 Dec). The prior-weighted mean of each bias term is held at zero:
  the block stays where the vendor's RPCs put it on average, and only their differences
  are corrected.

The unknowns are the biases (at most 6 per image) and the tie points' ground positions
(3 each). The ground points are eliminated per point (a 3 x 3 inverse each), leaving the
reduced system over the biases alone: 6 x images unknowns, 300 for a block of 50 images,
solved directly. Gauss-Newton handles the RPC's non-linearity in the ground points; Huber
reweighting, then rejection beyond three thresholds, keeps outliers that passed the
matchers' own rejection from pulling the fit.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from georeg.geometry._kernels import F64
from georeg.geometry.bias import OUTLIER_THRESHOLDS, BiasOrder, RpcBias, huber_weights
from georeg.geometry.height import M_PER_DEG
from georeg.geometry.rpc import RpcModel

I64 = NDArray[np.int64]

#: Ground step for the RPC's derivatives, metres: the model is linear far below a pixel
#: over it, and the step is far above float64 rounding at satellite scales.
_STEP_M = 1.0
#: Bias parameters per image: (a0, a1, a2) on lines, (b0, b1, b2) on samples.
_NP = 6
#: A Cholesky pivot at or below this share of its diagonal entry: an unfixed bias.
_RANK_TOL = 1e-10
#: The drift parameters, held at zero for a shift-only image.
_DRIFT = (1, 2, 4, 5)


@dataclass(frozen=True, slots=True)
class BlockImage:
    """One image of the block."""

    model: RpcModel
    order: BiasOrder = BiasOrder.AFFINE
    #: The vendor's accuracy as a prior on each bias term, one sigma, in pixels (for
    #: example its CE90 over the GSD, divided by 2.146); None for no prior.
    prior_px: float | None = None


@dataclass(frozen=True, slots=True)
class Control:
    """Image points of known ground position: ``image`` (index into the block) sees ground
    (``lon``, ``lat``, ``height``) at (``line``, ``samp``). All arrays have one entry per
    point."""

    image: I64
    lon: F64
    lat: F64
    height: F64
    line: F64
    samp: F64
    weight: F64


@dataclass(frozen=True, slots=True)
class Ties:
    """Ground points of unknown position, each seen in two or more images.

    Per sighting: ``point`` (index into the points), ``image``, (``line``, ``samp``) and
    ``weight``. Per point: the starting ground position (``lon``, ``lat``, ``height``), and
    ``height_sigma_m``, the height model's one-sigma error there, which holds the point's
    height near ``height``.
    """

    point: I64
    image: I64
    line: F64
    samp: F64
    weight: F64
    lon: F64
    lat: F64
    height: F64
    height_sigma_m: F64


@dataclass(frozen=True, slots=True)
class BlockFit:
    """Result of :func:`adjust_block`."""

    biases: tuple[RpcBias, ...]
    #: (points, 3) adjusted ground positions of the tie points: lon, lat (degrees), height (m).
    ground: F64
    #: (n, 2) residuals (line, sample) in pixels of the control and the tie sightings.
    control_residuals: F64
    tie_residuals: F64
    #: The final solve's weights (input weight times Huber; 0 for a point rejected as an
    #: outlier, beyond three Huber thresholds), per control point and sighting.
    control_weights: F64
    tie_weights: F64
    #: RMS residual per image (pixels, per axis), weighted by the input weights, over its
    #: points within three Huber thresholds; NaN for an image with none.
    rmse_px: F64
    iterations: int
    #: Largest bias change in the last iteration, pixels.
    last_step_px: float
    #: Whether the solve converged after the outliers were rejected; False if it ran out of
    #: iterations first (the gross outliers may then still carry some weight).
    converged: bool


def _check(images: list[BlockImage], control: Control | None, ties: Ties | None) -> list[int]:
    """Raises ``ValueError`` for an unsolvable block; else each image's tie group."""
    n = len(images)
    if n == 0:
        raise ValueError("a block needs at least one image")
    for p in images:
        if p.prior_px is not None and not (math.isfinite(p.prior_px) and p.prior_px > 0):
            raise ValueError("prior_px must be a positive number of pixels")
    if control is not None:
        _check_arrays("control", control.image.size, control.lon, control.lat, control.height,
                      control.line, control.samp, control.weight)  # fmt: skip
    for name, obs in (("control", control), ("ties", ties)):
        if obs is None:
            continue
        if obs.image.size and (obs.image.min() < 0 or obs.image.max() >= n):
            raise ValueError(f"{name}: image index out of range")
        if np.any(obs.weight < 0) or not np.all(np.isfinite(obs.weight)):
            raise ValueError(f"{name}: weights must be finite and non-negative")
    if ties is not None:
        _check_ties(ties)
    return _check_anchored(n, images, control, ties)


def _check_ties(ties: Ties) -> None:
    _check_arrays("ties", ties.point.size, ties.image, ties.line, ties.samp, ties.weight)
    _check_arrays("ties", ties.lon.size, ties.lat, ties.height)
    if ties.height_sigma_m.shape != ties.lon.shape:
        raise ValueError("ties: height_sigma_m must have one entry per tie point")
    if ties.point.size:
        npt = ties.lon.size
        if ties.point.min() < 0 or ties.point.max() >= npt:
            raise ValueError("ties: point index out of range")
        # Distinct images per point: two sightings in one image tie nothing together.
        pairs = np.unique(np.stack([ties.point, ties.image], axis=1), axis=0)
        if np.any(np.bincount(pairs[:, 0], minlength=npt) < 2):
            raise ValueError("ties: every tie point must be seen in at least two images")
        if not np.all(ties.height_sigma_m > 0):
            raise ValueError("ties: height_sigma_m must be positive")


def _check_arrays(name: str, size: int, *arrays: F64 | I64) -> None:
    """Every array has ``size`` entries, all finite (one NaN would poison the whole solve)."""
    for a in arrays:
        if a.shape != (size,):
            raise ValueError(f"{name}: arrays must all be 1-D with {size} entries, got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name}: coordinates must be finite (drop the NaN points)")


def _check_anchored(n: int, images: list[BlockImage], control: Control | None,
                    ties: Ties | None) -> list[int]:  # fmt: skip
    """Every group of images joined by tie points needs control or a prior somewhere,
    or its biases are free (any common shift fits the ties equally well). Returns each
    image's group (see :func:`_tie_groups`)."""
    group = _tie_groups(n, ties)
    fixed = {group[i] for i, p in enumerate(images) if p.prior_px is not None}
    fixed |= _controlled(group, control)
    free = sorted({i for i in range(n) if group[i] not in fixed})
    if free:
        raise ValueError(f"images {free} have no control, no prior and no tie to one that has")
    return group


def _tie_groups(n: int, ties: Ties | None) -> list[int]:
    """Each image's group of images joined by tie points, as one member's index."""
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if ties is not None and ties.point.size:
        first = np.full(ties.lon.size, -1)
        used = ties.weight > 0  # a zero-weight sighting ties nothing
        for pt, im in zip(ties.point[used].tolist(), ties.image[used].tolist(), strict=True):
            if first[pt] < 0:
                first[pt] = im
            else:
                parent[root(im)] = root(int(first[pt]))
    return [root(i) for i in range(n)]


def _controlled(group: list[int], control: Control | None) -> set[int]:
    """The groups with control that counts (a positive weight)."""
    if control is None:
        return set()
    return {group[i] for i in np.unique(control.image[control.weight > 0]).tolist()}


def _datum(group: list[int], control: Control, prior: F64) -> F64 | None:
    """The datum's projector (see the module), (n, n): one unit row per group of two or
    more tied images with no control, weighting each image by its prior (1 / sigma**2, so
    the mean is the one the priors alone would choose). None when no group needs one."""
    member = np.asarray(group)
    rows = []
    for g in set(group) - _controlled(group, control):
        v = np.where(member == g, prior, 0.0)
        if np.count_nonzero(v) > 1:
            rows.append(v / np.linalg.norm(v))
    if not rows:
        return None
    m = np.array(rows)
    return m.T @ m


def _sum_by(index: I64, values: F64, size: int) -> F64:
    """``out[i] = sum(values[index == i])`` for values of any trailing shape: one bincount
    over every element (far faster than np.add.at, or a bincount per column)."""
    cols = math.prod(values.shape[1:])
    at = (index[:, None] * cols + np.arange(cols)).ravel()
    out = np.bincount(at, values.ravel(), minlength=size * cols).astype(np.float64, copy=False)
    return out.reshape(size, *values.shape[1:])


class _Projector:
    """Projects a fixed list of observations, ``image``, through their images' RPCs: each
    RPC projects all of its points in one call (a call costs far more than a point)."""

    def __init__(self, models: list[RpcModel], image: I64) -> None:
        self.models, self.image = models, image
        self.order = np.argsort(image, kind="stable")
        bounds = np.searchsorted(image[self.order], np.arange(len(models) + 1))
        self.runs = [(i, self.order[bounds[i]:bounds[i + 1]])
                     for i in range(len(models)) if bounds[i + 1] > bounds[i]]  # fmt: skip
        names = ("line_off", "line_scale", "samp_off", "samp_scale")
        lo, ls, so, ss = (np.array([getattr(m, a) for m in models])[image] for a in names)
        self.frame = lo, ls, so, ss

    def __call__(self, lon: F64, lat: F64, h: F64) -> _Seen:
        line = np.empty(lon.size)
        samp = np.empty(lon.size)
        for i, k in self.runs:
            line[k], samp[k] = self.models[i].ground_to_image(lon[k], lat[k], h[k])
        lo, ls, so, ss = self.frame
        return _Seen(self.image, line, samp, (line - lo) / ls, (samp - so) / ss)


@dataclass(frozen=True, slots=True)
class _Seen:
    """Observations' RPC positions: ``image``, (``line``, ``samp``) and the normalised
    (``u``, ``v``) the bias is a function of."""

    image: I64
    line: F64
    samp: F64
    u: F64
    v: F64

    def part(self, start: int, stop: int) -> _Seen:
        k = slice(start, stop)
        return _Seen(self.image[k], self.line[k], self.samp[k], self.u[k], self.v[k])

    def corrected(self, biases: F64) -> F64:
        """(k, 2) positions with each image's bias added."""
        c = biases[self.image]
        return np.stack([self.line + c[:, 0] + c[:, 1] * self.u + c[:, 2] * self.v,
                         self.samp + c[:, 3] + c[:, 4] * self.u + c[:, 5] * self.v],
                        axis=1)  # fmt: skip

    def design(self) -> F64:
        """(k, 3): the bias's derivatives (1, u, v) on either axis."""
        return np.stack([np.ones_like(self.u), self.u, self.v], axis=1)

    def normal(self, w: F64, res: F64, n: int) -> tuple[F64, F64]:
        """The (n, 6, 6) normal-matrix blocks and (n, 6) right-hand sides of these
        observations for the biases alone (each touches one image's six parameters)."""
        q = self.design()
        qq = _sum_by(self.image, w[:, None, None] * q[:, :, None] * q[:, None, :], n)
        big = np.zeros((n, _NP, _NP))
        big[:, :3, :3] = qq
        big[:, 3:, 3:] = qq
        rhs = np.concatenate([_sum_by(self.image, (w * res[:, 0])[:, None] * q, n),
                              _sum_by(self.image, (w * res[:, 1])[:, None] * q, n)],
                             axis=1)  # fmt: skip
        return big, rhs


def _huber(res: F64, huber_px: float, reject: bool) -> F64:
    """Huber weights on the 2-D residual; with ``reject``, zero for outliers."""
    r = np.hypot(res[:, 0], res[:, 1])
    w = huber_weights(r, huber_px)
    if reject:
        w[r > OUTLIER_THRESHOLDS * huber_px] = 0.0
    return w


@dataclass(frozen=True, slots=True)
class _Pairs:
    """For each tie point, every pair of two different sightings (each pair once), as
    index arrays."""

    first: I64
    second: I64

    @staticmethod
    def of(point: I64) -> _Pairs:
        s = np.argsort(point, kind="stable")
        g = point[s]
        counts = np.bincount(point)
        m = counts[g]
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        first = np.repeat(s, m)
        off = np.arange(first.size) - np.repeat(np.cumsum(m) - m, m)
        second = s[starts[np.repeat(g, m)] + off]
        once = first < second
        return _Pairs(first[once].astype(np.int64), second[once].astype(np.int64))


_NO_CONTROL = Control(np.zeros(0, np.int64), *(np.zeros(0),) * 6)
#: A block with no tie points.
NO_TIES = Ties(np.zeros(0, np.int64), np.zeros(0, np.int64), *(np.zeros(0),) * 7)


class _Solver:
    """One Gauss-Newton step at a time over the biases, the tie points eliminated."""

    def __init__(self, images: list[BlockImage], control: Control, ties: Ties,
                 huber_px: float, group: list[int]) -> None:  # fmt: skip
        self.n = n = len(images)
        models = [p.model for p in images]
        self.control, self.ties, self.huber_px = control, ties, huber_px
        #: Huber alone bends to gross outliers in proportion to their number; once it has
        #: converged, points beyond three thresholds are dropped and the solve goes on.
        self.reject = False
        self.biases = np.zeros((n, _NP))
        self.free = np.ones((n, _NP), dtype=bool)
        for i, p in enumerate(images):
            if BiasOrder(p.order) is BiasOrder.SHIFT:
                self.free[i, list(_DRIFT)] = False
        self.prior = np.array([0.0 if p.prior_px is None else p.prior_px**-2 for p in images])
        #: The datum (see the module), as the projector onto its constraints.
        self.datum = _datum(group, control, self.prior)
        self.ground = np.stack([ties.lon, ties.lat, ties.height], axis=1).astype(np.float64)
        self.pairs = _Pairs.of(ties.point)
        nc, nt = control.image.size, ties.image.size
        #: One projection per step: the control, then the ties at their ground points and
        #: one metre east, north and up of them (the derivatives).
        self.cuts = [0, nc, nc + nt, nc + 2 * nt, nc + 3 * nt, nc + 4 * nt]
        self.project = _Projector(models, np.concatenate([control.image, *[ties.image] * 4]))
        self.h_w = ties.height_sigma_m**-2.0

    def _seen(self) -> list[_Seen]:
        """The control, the ties, and the ties moved one metre east, north and up."""
        c, t, g = self.control, self.ties, self.ground
        lon, lat, h = g[t.point, 0], g[t.point, 1], g[t.point, 2]
        east = _STEP_M / (M_PER_DEG * np.cos(np.radians(lat)))
        north = _STEP_M / M_PER_DEG
        seen = self.project(np.concatenate([c.lon, lon, lon + east, lon, lon]),
                            np.concatenate([c.lat, lat, lat, lat + north, lat]),
                            np.concatenate([c.height, h, h, h, h + _STEP_M]))  # fmt: skip
        return [seen.part(a, b) for a, b in itertools.pairwise(self.cuts)]

    def _fit(self, obs: Control | Ties, seen: _Seen) -> tuple[F64, F64]:
        """Residuals (k, 2) of ``obs`` seen at ``seen``, and their weights."""
        res = np.stack([obs.line, obs.samp], axis=1) - seen.corrected(self.biases)
        return res, obs.weight * _huber(res, self.huber_px, self.reject)

    def residuals(self) -> tuple[F64, F64, F64, F64]:
        """Control and tie residuals (k, 2) and their weights at the current solution."""
        cs, ts, *_ = self._seen()
        return (*self._fit(self.control, cs), *self._fit(self.ties, ts))

    def step(self) -> float:
        """One iteration; the largest bias change, in pixels."""
        n = self.n
        s_mat = np.zeros((n, n, _NP, _NP))
        diag = np.einsum("iijk->ijk", s_mat)  # a writable view of the diagonal blocks
        diag += self.prior[:, None, None] * np.eye(_NP)
        b_vec = -self.prior[:, None] * self.biases  # the priors pull every bias to zero
        seen, *tie_seen = self._seen()
        for obs, sn in ((self.control, seen), (self.ties, tie_seen[0])):
            res, w = self._fit(obs, sn)
            big, rhs = sn.normal(w, res, n)
            diag += big
            b_vec += rhs
        dx = self._ties(tie_seen, res, w, s_mat, b_vec)  # the ties' res and w
        a = s_mat.transpose(0, 2, 1, 3).reshape(n * _NP, n * _NP)
        if (d := self.datum) is not None:
            # A stiff pull of each term's weighted mean to zero: in effect a constraint, far
            # above everything else in the system, yet well inside float64's range.
            stiff = 1e3 * float(np.diagonal(a).max())
            a4 = a.reshape(n, _NP, n, _NP)  # a view: each term's (n, n) block
            for j in range(_NP):
                a4[:, j, :, j] += stiff * d
            b_vec -= stiff * (d @ self.biases)
        fr = self.free.reshape(-1)
        a[~fr, :] = 0.0
        a[:, ~fr] = 0.0
        a[~fr, ~fr] = 1.0  # a shift-only image's drift stays at zero
        try:
            # A Cholesky pivot near zero is a bias the points do not fix; LAPACK's solve
            # can return large finite numbers for it instead of failing.
            pivots = np.diagonal(np.linalg.cholesky(a)) ** 2
            if np.any(pivots <= _RANK_TOL * np.diagonal(a)):
                raise np.linalg.LinAlgError
            dc = np.linalg.solve(a, np.where(fr, b_vec.reshape(-1), 0.0)).reshape(n, _NP)
        except np.linalg.LinAlgError:
            dc = np.full((n, _NP), np.nan)
        if not np.all(np.isfinite(dc)):
            raise ValueError("the block cannot be solved: too few points to fix its biases "
                             "(spread the points, or fit order='shift')")  # fmt: skip
        self.biases += dc
        self._move_ground(dx(dc))
        return float(np.abs(dc).max())

    def _ties(
        self, seen_all: list[_Seen], res: F64, w: F64, s_mat: F64, b_vec: F64
    ) -> Callable[[F64], F64]:
        """Subtract the tie points' ground terms, eliminated, from the reduced system (their
        sightings' bias terms are in it already); the function from the bias step to the
        points' steps (east, north, up, metres). ``seen_all``: the ties' projections at
        their points and one metre east, north and up; ``res`` and ``w`` their residuals
        and weights."""
        n, t, g = self.n, self.ties, self.ground
        im, pt, npt = t.image, t.point, t.lon.size
        seen = seen_all[0]
        pred = seen.corrected(self.biases)
        # The corrected projection's derivatives in local metres (east, north, up).
        jp = np.stack([(m.corrected(self.biases) - pred) / _STEP_M for m in seen_all[1:]],
                      axis=2)  # fmt: skip
        wj = w[:, None, None] * jp
        npp = _sum_by(pt, wj.transpose(0, 2, 1) @ jp, npt)
        npp[:, 2, 2] += self.h_w
        npp += 1e-9 * np.eye(3)  # a point whose sightings were all rejected stays put
        bp = _sum_by(pt, (wj.transpose(0, 2, 1) @ res[:, :, None])[:, :, 0], npt)
        bp[:, 2] += self.h_w * (t.height - g[:, 2])
        # Each sighting's (6, 3) coupling of its image's biases to its point.
        q = seen.design()
        ncp = np.concatenate([q[:, :, None] * wj[:, None, 0, :],
                              q[:, :, None] * wj[:, None, 1, :]], axis=1)  # fmt: skip
        inv = np.linalg.inv(npp)
        y = ncp @ inv[pt]  # (k, 6, 3)
        # Point j couples the images of every two of its sightings a, b by Y_a N_b^T; N_pp
        # is symmetric, so (b, a) is the transpose of (a, b): each pair is computed once.
        pa = self.pairs
        own = y @ ncp.transpose(0, 2, 1)
        cross = y[pa.first] @ ncp[pa.second].transpose(0, 2, 1)
        fi, se = im[pa.first], im[pa.second]
        at = np.concatenate([im * (n + 1), fi * n + se, se * n + fi])
        blocks = np.concatenate([own, cross, cross.transpose(0, 2, 1)])
        s_mat -= _sum_by(at, blocks, n * n).reshape(n, n, _NP, _NP)
        b_vec -= _sum_by(im, (y @ bp[pt][:, :, None])[:, :, 0], n)

        def back(dc: F64) -> F64:
            rest = bp - _sum_by(pt, (ncp.transpose(0, 2, 1) @ dc[im][:, :, None])[:, :, 0], npt)
            return (inv @ rest[:, :, None])[:, :, 0]

        return back

    def _move_ground(self, dx: F64) -> None:
        g = self.ground
        g[:, 0] += dx[:, 0] / (M_PER_DEG * np.cos(np.radians(g[:, 1])))
        g[:, 1] += dx[:, 1] / M_PER_DEG
        g[:, 2] += dx[:, 2]


def adjust_block(
    images: list[BlockImage],
    control: Control | None = None,
    ties: Ties | None = None,
    *,
    huber_px: float = 1.0,
    iterations: int = 20,
    tol_px: float = 1e-4,
) -> BlockFit:
    """Solve the biases of every image in ``images`` together, from ``control`` and ``ties``.

    Iterates until no bias moves by ``tol_px`` pixels, at most ``iterations`` times. Raises
    ``ValueError`` for inconsistent inputs, or a block in which some images have nothing
    that fixes their bias (no control, no prior, no tie to an image that has).
    """
    if not huber_px > 0 or iterations < 1:
        raise ValueError("huber_px must be positive and iterations at least 1")
    group = _check(images, control, ties)
    s = _Solver(images, control or _NO_CONTROL, ties or NO_TIES, huber_px, group)
    it, step, converged = 0, math.inf, False
    while it < iterations and not converged:
        step = s.step()
        it += 1
        if step < tol_px:
            converged = s.reject
            s.reject = True
    cr, cw, tr, tw = s.residuals()
    n = s.n
    num, den = np.zeros(n), np.zeros(n)
    # Input weights, as fit_bias: Huber's would hide the residuals between 1 and 3 thresholds.
    for im, res, w0 in ((s.control.image, cr, s.control.weight), (s.ties.image, tr, s.ties.weight)):
        r2 = (res**2).sum(axis=1)
        inl = r2 <= (OUTLIER_THRESHOLDS * huber_px) ** 2
        num += np.bincount(im[inl], w0[inl] * r2[inl], minlength=n)
        den += np.bincount(im[inl], w0[inl], minlength=n)
    rmse = np.full(n, np.nan)
    np.sqrt(num / 2.0 / np.maximum(den, 1e-300), out=rmse, where=den > 0)
    biases = tuple(RpcBias(tuple(b[:3].tolist()), tuple(b[3:].tolist())) for b in s.biases)
    return BlockFit(biases, s.ground, cr, tr, cw, tw, rmse, it, step, converged)
