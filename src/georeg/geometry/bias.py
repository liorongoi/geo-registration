"""Affine RPC bias adjustment in image space (Grodecki and Dial, PE&RS 2003).

Vendor RPCs carry a bias of metres to tens of metres, mostly from attitude and ephemeris
errors. Over a scene it acts as a shift plus small drift in image space, so the standard
correction is an affine in image coordinates added to the RPC's output::

    line' = line + a0 + a1 * L + a2 * S
    samp' = samp + b0 + b1 * L + b2 * S

where (L, S) are the RPC's own normalised image coordinates, (line - line_off) /
line_scale and (samp - samp_off) / samp_scale, which keeps the fit well conditioned on
images of tens of thousands of pixels.

The tie points give, for each ground point (from the orthophoto and the height model),
where the EO image actually shows it. The six parameters (or two, for shift only) come
from weighted least squares, with Huber reweighting so that the few outliers that pass
the earlier rejection layers cannot pull the fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import ArrayLike

from georeg.geometry._kernels import F64, flatten_broadcast
from georeg.geometry.rpc import InverseResult, RpcModel, rpc_terms, unit_cube


class BiasOrder(StrEnum):
    #: Two parameters: a constant shift on each image axis.
    SHIFT = "shift"
    #: Six parameters: shift plus linear drift on each axis.
    AFFINE = "affine"


#: Fewest tie points per order: the parameter count per axis, plus one so that the
#: residuals say something about the fit.
MIN_POINTS: dict[BiasOrder, int] = {BiasOrder.SHIFT: 2, BiasOrder.AFFINE: 4}
#: With no point to spare nothing shows a badly placed set, so the layout itself must be
#: sound: the design's condition number (normalised image coordinates) at most this.
MAX_EXACT_COND: Final = 50.0


@dataclass(frozen=True, slots=True)
class RpcBias:
    """Image-space correction: (a0, a1, a2) for lines and (b0, b1, b2) for samples."""

    line: tuple[float, float, float] = (0.0, 0.0, 0.0)
    samp: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def correction(self, model: RpcModel, line: F64, samp: F64) -> tuple[F64, F64]:
        """The (d_line, d_samp) the bias adds at RPC image positions (line, samp)."""
        u, v = _normalised(model, line, samp)
        a, b = self.line, self.samp
        return a[0] + a[1] * u + a[2] * v, b[0] + b[1] * u + b[2] * v


@dataclass(frozen=True, slots=True, eq=False)
class AdjustedRpc:
    """An RPC model with its bias correction applied."""

    model: RpcModel
    bias: RpcBias

    def ground_to_image(self, lon: ArrayLike, lat: ArrayLike, height: ArrayLike) -> tuple[F64, F64]:
        line, samp = self.model.ground_to_image(lon, lat, height)
        dl, ds = self.bias.correction(self.model, line, samp)
        return line + dl, samp + ds

    def image_to_ground(
        self,
        line: ArrayLike,
        samp: ArrayLike,
        height: ArrayLike,
        *,
        tol_px: float = 1e-6,
        max_iter: int = 20,
    ) -> InverseResult:
        """Remove the bias (exactly: the correction is affine), then invert the RPC."""
        shape, (li, sa) = flatten_broadcast(line, samp)
        m, (a, b) = self.model, (self.bias.line, self.bias.samp)
        # Solve (line, samp) = x + correction(x) for x, a 2 x 2 linear system.
        su, sv = m.line_scale, m.samp_scale
        mat = np.array([[1 + a[1] / su, a[2] / sv], [b[1] / su, 1 + b[2] / sv]], dtype=np.float64)
        rhs = np.stack(
            [
                li - a[0] + a[1] * m.line_off / su + a[2] * m.samp_off / sv,
                sa - b[0] + b[1] * m.line_off / su + b[2] * m.samp_off / sv,
            ]
        )
        x = np.linalg.solve(mat, rhs)
        return self.model.image_to_ground(
            x[0].reshape(shape), x[1].reshape(shape), height, tol_px=tol_px, max_iter=max_iter
        )


@dataclass(frozen=True, slots=True)
class BiasFit:
    """Result of :func:`fit_bias`."""

    bias: RpcBias
    #: (n, 2) residuals (line, sample) in pixels after the correction.
    residuals: F64
    #: Huber weights times the input weights used in the final solve, (n,); 0 for
    #: unusable points.
    weights: F64
    #: Weighted RMS residual in pixels, per image axis, over the points within three
    #: Huber thresholds (the outliers' residuals would swamp it otherwise); NaN if no
    #: point is within them.
    rmse_px: float
    #: Fitted from as few points as fix the model (one for a shift, three for the affine):
    #: nothing is left over to show a bad point. Only with ``fit_bias(exact=True)``.
    exact: bool = False


#: A point whose residual exceeds this many Huber thresholds is an outlier: left out of
#: the RMS residual and the grade's inputs (and dropped by the joint solve).
OUTLIER_THRESHOLDS: Final = 3.0


def huber_weights(r: F64, huber_px: float) -> F64:
    """Huber weights for residual lengths ``r`` (pixels): 1 up to ``huber_px``, then
    ``huber_px / r``."""
    return np.minimum(1.0, huber_px / np.maximum(r, 1e-12))


def _normalised(model: RpcModel, line: F64, samp: F64) -> tuple[F64, F64]:
    """The RPC's normalised image coordinates (L, S) of pixel positions (line, samp)."""
    return (line - model.line_off) / model.line_scale, (samp - model.samp_off) / model.samp_scale


def _solve(design: F64, obs: F64, w: F64) -> F64:
    """Weighted least squares by the normal equations: the design has at most three
    well-conditioned columns (1, L, S), so this is exact enough and 4x faster than lstsq."""
    dw = design * w[:, None]
    return np.asarray(np.linalg.solve(dw.T @ design, dw.T @ obs), dtype=np.float64)


def fit_bias(  # noqa: PLR0917 (a tie point is five coordinates)
    model: RpcModel,
    lon: ArrayLike,
    lat: ArrayLike,
    height: ArrayLike,
    line: ArrayLike,
    samp: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    order: BiasOrder | str = BiasOrder.AFFINE,
    huber_px: float = 1.0,
    iterations: int = 10,
    exact: bool = False,
) -> BiasFit:
    """Fit the bias from tie points: ground (lon, lat, height) seen at image (line, samp).

    ``lon``/``lat`` are in degrees and ``height`` in metres, in the RPC's own conventions;
    ``line``/``samp`` are image pixels in the RPC's convention (as
    :meth:`RpcModel.ground_to_image` returns them). All inputs, ``weights`` included,
    broadcast together and are flattened to ``n`` points.

    ``weights`` (for example matcher confidence) scale each point; Huber reweighting with
    threshold ``huber_px`` (pixels, on the 2-D residual) then down-weights points whose
    residual exceeds it. Raises ``ValueError`` for too few usable points or a degenerate
    point layout. ``exact`` takes one point fewer than :data:`MIN_POINTS`, as few as fix
    the model (for points the operator measured), and says so in :attr:`BiasFit.exact`.
    """
    order = BiasOrder(order)
    if not huber_px > 0 or iterations < 1:
        raise ValueError("huber_px must be positive and iterations at least 1")
    _, (x, y, z, li, sa, w0) = flatten_broadcast(
        lon, lat, height, line, samp, 1.0 if weights is None else weights
    )
    if np.any(w0 < 0) or not np.all(np.isfinite(w0)):
        raise ValueError("weights must be finite and non-negative")
    pl, ps = model.ground_to_image(x, y, z)
    ok = np.isfinite(pl) & np.isfinite(ps) & np.isfinite(li) & np.isfinite(sa) & (w0 > 0)
    least = MIN_POINTS[order] - exact
    usable = int(ok.sum())
    if usable < least:
        raise ValueError(
            f"{order.value} bias needs at least {least} usable tie points, got {usable}"
        )
    # Work on the usable points only; ``ok`` does not change between iterations.
    u, v = _normalised(model, pl[ok], ps[ok])
    cols = [np.ones_like(u)] if order is BiasOrder.SHIFT else [np.ones_like(u), u, v]
    design = np.stack(cols, axis=1)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError(
            "tie points are degenerate (collinear or coincident in the image) and cannot fix "
            "the bias; spread them over the image or fit order='shift'"
        )
    no_spare = usable < MIN_POINTS[order]
    if no_spare and np.linalg.cond(design) > MAX_EXACT_COND:
        raise ValueError(
            "too few points, nearly on one line, to fix the drift terms; "
            "add points away from the line or fit order='shift'"
        )
    obs = np.stack([li[ok] - pl[ok], sa[ok] - ps[ok]], axis=1)
    wk = w0[ok]
    hub = np.ones_like(wk)
    for _ in range(iterations):
        used = wk * hub
        coef = _solve(design, obs, used)
        res = obs - design @ coef
        r = np.hypot(res[:, 0], res[:, 1])
        new = huber_weights(r, huber_px)
        if np.allclose(new, hub, atol=1e-6):
            break
        hub = new
    full = np.zeros((3, 2))
    full[: coef.shape[0]] = coef
    bias = RpcBias(tuple(full[:, 0].tolist()), tuple(full[:, 1].tolist()))
    inl = r <= OUTLIER_THRESHOLDS * huber_px
    wsum = float(wk[inl].sum())
    rmse = math.sqrt(float((wk[inl] * r[inl] ** 2).sum()) / wsum / 2.0) if wsum > 0 else math.nan
    residuals = np.full((x.size, 2), np.nan)
    residuals[ok] = res
    weights_out = np.zeros(x.size)
    weights_out[ok] = used  # the weights of the final solve
    return BiasFit(bias, residuals, weights_out, rmse, exact=no_spare)


#: Ground points per axis of the normalised (lon, lat, height) cube used to fold the bias
#: into the RPC; the check uses the midpoints between them.
_FOLD_GRID: Final = 11


def _cube(model: RpcModel, n: int, *, mid: bool) -> tuple[F64, F64, F64, F64]:
    """Ground points on an n^3 grid over the model's normalised cube [-1, 1]^3 (or the
    (n - 1)^3 midpoints between its nodes): (lon, lat, height, (m, 20) RPC terms)."""
    u, v, w = unit_cube(n, mid=mid)
    return (
        u * model.lon_scale + model.lon_off,
        v * model.lat_scale + model.lat_off,
        w * model.height_scale + model.height_off,
        rpc_terms(u, v, w),
    )


@dataclass(frozen=True, slots=True)
class FoldedRpc:
    """Result of :func:`fold_bias`."""

    #: A plain RPC00B model that projects like the corrected model.
    model: RpcModel
    #: Largest difference from the corrected model, in pixels, at check points between
    #: the fit points across the model's normalised ground cube.
    max_error_px: float


def fold_bias(
    adjusted: AdjustedRpc,
    *,
    frame: RpcModel | None = None,
    origin: tuple[float, float] = (0.0, 0.0),
) -> FoldedRpc:
    """Write the bias correction into the RPC coefficients, for tools that read RPC00B.

    ``frame`` gives the output's offsets, scales and denominators (default: the input
    model's); with ``origin`` it describes a crop, whose pixel (0, 0) is pixel ``origin``
    (line, samp) of the image (see :meth:`RpcModel.reframed`).

    The corrected normalised line is ``L + (a0 + a1 L + a2 S) / line_scale``. When the
    line and sample denominators are equal this is exactly an RPC with the same
    denominator; otherwise the ``S`` term is not. Each numerator is refitted (linear
    least squares, denominator kept, rows weighted by ``1 / den`` so that the fit
    minimises the image error) on a grid over the model's normalised ground cube. The
    bias is metres over a scene, so the refit stays far below a pixel; ``max_error_px``
    reports it (infinite where only one model projects) so callers can refuse a poor fold.

    The vendor's error estimates describe the uncorrected model, so the folded model
    carries none (``ERR_BIAS`` and ``ERR_RAND`` are written as unknown); the run's own
    CE90 is the accuracy of the corrected one.
    """
    m = frame or adjusted.model
    lon, lat, h, t = _cube(m, _FOLD_GRID, mid=False)
    # Fit targets from the corrected model itself, in the output's normalised image space.
    line, samp = adjusted.ground_to_image(lon, lat, h)
    line, samp = line - origin[0], samp - origin[1]
    targets = ((line - m.line_off) / m.line_scale, (samp - m.samp_off) / m.samp_scale)
    den = t @ m.coeffs[:, [1, 3]]
    coeffs = m.coeffs.copy()
    for k, target in enumerate(targets):
        coeffs[:, 2 * k] = np.linalg.lstsq(t / den[:, k, None], target, rcond=None)[0]
    folded = m.with_coeffs(coeffs)
    # Check between the fit points, in pixels, against the corrected model.
    lon, lat, h, _ = _cube(m, _FOLD_GRID, mid=True)
    l0, s0 = adjusted.ground_to_image(lon, lat, h)
    l1, s1 = folded.ground_to_image(lon, lat, h)
    err = np.hypot(l1 + origin[0] - l0, s1 + origin[1] - s0)
    return FoldedRpc(folded, float(np.where(np.isfinite(err), err, np.inf).max()))
