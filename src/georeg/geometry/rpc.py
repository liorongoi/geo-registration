"""Rational polynomial camera (RPC00B) model with compiled, parallel projections.

An RPC maps ground (longitude, latitude, ellipsoidal height, WGS 84) to image (line,
sample) as the ratio of two cubic polynomials per image axis, in normalised coordinates.
Image coordinates here are the RPC's own: 0-based, with integer values at pixel centres,
as NITF RPC00B and the vendor formats GDAL reads define them. GDAL's transformer reports
pixel corners instead (centre + 0.5); the GDAL interop test pins that difference.

Speed: projections run as Numba kernels, one fused loop per point across all CPU cores,
so the 20 monomials are formed once in registers and the four polynomials are summed
together. Measured, this is over 100x faster than the same maths as NumPy array
operations and than GDAL's RPC transformer (``georeg-bench run --filter 'geometry.*'``).
The inverse (image to ground at a known height) is Newton's method with the analytic
Jacobian, per point, so points that converge early stop early.

Geometry stays in float64 on the CPU. FP32 keeps about 7 significant digits, so on a
70 000-line image its rounding alone approaches 0.01 px, and Apple MPS has no FP64.

Coverage runs set ``NUMBA_DISABLE_JIT=1`` so the kernels execute as Python and are
traced; every other test run exercises the compiled kernels.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, cast

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

from georeg.geometry._kernels import F64, JIT, JIT_INLINE, flatten_broadcast
from georeg.geometry.height import M_PER_DEG

#: Number of terms in each RPC00B cubic polynomial.
N_TERMS: Final = 20


# Layout of the parameter vector passed to the kernels.
_P_LON_OFF, _P_LAT_OFF, _P_H_OFF = 0, 1, 2
_P_LON_INV, _P_LAT_INV, _P_H_INV = 3, 4, 5
_P_LINE_OFF, _P_SAMP_OFF, _P_LINE_SCALE, _P_SAMP_SCALE = 6, 7, 8, 9
# Inverse of the affine part of the model (Newton's start point); zero if singular.
_P_A11, _P_A12, _P_A21, _P_A22 = 10, 11, 12, 13


@JIT_INLINE
def _poly4(u: float, v: float, w: float, c: F64) -> tuple[float, float, float, float]:
    """The four RPC polynomials at normalised (lon, lat, height) = (u, v, w).

    Terms in NITF RPC00B order: 1, L, P, H, LP, LH, PH, L2, P2, H2, PLH, L3, LP2, LH2,
    L2P, P3, PH2, L2H, P2H, H3.
    """
    uv, uw, vw = u * v, u * w, v * w
    uu, vv, ww = u * u, v * v, w * w
    t = (1.0, u, v, w, uv, uw, vw, uu, vv, ww, uv * w, uu * u, u * vv, u * ww, uu * v,
         vv * v, v * ww, uu * w, vv * w, ww * w)  # fmt: skip
    a = b = s = d = 0.0
    for k in range(N_TERMS):
        tk = t[k]
        a += tk * c[k, 0]
        b += tk * c[k, 1]
        s += tk * c[k, 2]
        d += tk * c[k, 3]
    return a, b, s, d


def unit_cube(n: int, *, mid: bool = False) -> tuple[F64, F64, F64]:
    """Normalised (u, v, w) on an n^3 grid over [-1, 1]^3 (or the (n - 1)^3 midpoints
    between its nodes), flattened."""
    t = np.linspace(-1.0, 1.0, n)
    if mid:
        t = (t[:-1] + t[1:]) / 2
    u, v, w = (g.ravel() for g in np.meshgrid(t, t, t, indexing="ij"))
    return u, v, w


def max_image_difference(model: RpcModel, other: RpcModel, n: int = 11) -> float:
    """Largest (line, sample) difference, in pixels, between two models over ``model``'s
    validity box (an n^3 grid)."""
    u, v, w = unit_cube(n)
    lon = u * model.lon_scale + model.lon_off
    lat = v * model.lat_scale + model.lat_off
    h = w * model.height_scale + model.height_off
    a, b = model.ground_to_image(lon, lat, h), other.ground_to_image(lon, lat, h)
    return float(max(np.max(np.abs(a[0] - b[0])), np.max(np.abs(a[1] - b[1]))))


def rpc_terms(u: F64, v: F64, w: F64) -> F64:
    """(n, 20) RPC00B terms at normalised (lon, lat, height), in :func:`_poly4`'s order."""
    uv, uw, vw, uu, vv, ww = u * v, u * w, v * w, u * u, v * v, w * w
    return np.stack(
        [np.ones_like(u), u, v, w, uv, uw, vw, uu, vv, ww, uv * w, uu * u, u * vv, u * ww,
         uu * v, vv * v, v * ww, uu * w, vv * w, ww * w],
        axis=1,
    )  # fmt: skip


# The derivatives write out only the 10 non-zero terms per direction: half the arithmetic
# of a full 20-term loop, which matters because the Newton loop cannot be vectorised.
@JIT_INLINE
def _d_du(u: float, v: float, w: float, c: F64, j: int) -> float:
    return float(c[1, j] + v * c[4, j] + w * c[5, j] + 2 * u * c[7, j] + v * w * c[10, j]
            + 3 * u * u * c[11, j] + v * v * c[12, j] + w * w * c[13, j]
            + 2 * u * v * c[14, j] + 2 * u * w * c[17, j])  # fmt: skip


@JIT_INLINE
def _d_dv(u: float, v: float, w: float, c: F64, j: int) -> float:
    return float(c[2, j] + u * c[4, j] + w * c[6, j] + 2 * v * c[8, j] + u * w * c[10, j]
            + 2 * u * v * c[12, j] + u * u * c[14, j] + 3 * v * v * c[15, j]
            + w * w * c[16, j] + 2 * v * w * c[18, j])  # fmt: skip


def _forward_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    lon: F64, lat: F64, h: F64, c: F64, p: F64, line: F64, samp: F64
) -> None:
    for i in numba.prange(lon.shape[0]):
        u = (lon[i] - p[_P_LON_OFF]) * p[_P_LON_INV]
        v = (lat[i] - p[_P_LAT_OFF]) * p[_P_LAT_INV]
        w = (h[i] - p[_P_H_OFF]) * p[_P_H_INV]
        a, b, s, d = _poly4(u, v, w, c)
        line[i] = a / b * p[_P_LINE_SCALE] + p[_P_LINE_OFF]
        samp[i] = s / d * p[_P_SAMP_SCALE] + p[_P_SAMP_OFF]


def _inverse_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    line: F64,
    samp: F64,
    h: F64,
    c: F64,
    p: F64,
    tol_px: float,
    max_iter: int,
    lon: F64,
    lat: F64,
    iters: NDArray[np.int64],
) -> None:
    tol_l = tol_px / abs(p[_P_LINE_SCALE])
    tol_s = tol_px / abs(p[_P_SAMP_SCALE])
    for i in numba.prange(line.shape[0]):
        tl = (line[i] - p[_P_LINE_OFF]) / p[_P_LINE_SCALE]
        ts = (samp[i] - p[_P_SAMP_OFF]) / p[_P_SAMP_SCALE]
        w = (h[i] - p[_P_H_OFF]) * p[_P_H_INV]
        lon[i] = math.nan
        lat[i] = math.nan
        iters[i] = 0
        if not (math.isfinite(tl) and math.isfinite(ts) and math.isfinite(w)):
            continue
        # Start from the affine part of the model, which saves about one iteration.
        bl = tl * c[0, 1] - c[0, 0] - c[3, 0] * w
        bs = ts * c[0, 3] - c[0, 2] - c[3, 2] * w
        u = p[_P_A11] * bl + p[_P_A12] * bs
        v = p[_P_A21] * bl + p[_P_A22] * bs
        for it in range(1, max_iter + 1):
            a, b, s, d = _poly4(u, v, w, c)
            if b == 0.0 or d == 0.0:
                break
            fl = a / b
            fs = s / d
            rl = fl - tl
            rs = fs - ts
            # Accept the point whose re-projection was just checked, so the tolerance
            # holds for what is returned (an unchecked step can overshoot when the
            # Jacobian is near singular).
            if abs(rl) < tol_l and abs(rs) < tol_s:
                lon[i] = u / p[_P_LON_INV] + p[_P_LON_OFF]
                lat[i] = v / p[_P_LAT_INV] + p[_P_LAT_OFF]
                iters[i] = it
                break
            # Quotient rule: d(n/d) = (n' - (n/d) d') / d.
            j11 = (_d_du(u, v, w, c, 0) - fl * _d_du(u, v, w, c, 1)) / b
            j12 = (_d_dv(u, v, w, c, 0) - fl * _d_dv(u, v, w, c, 1)) / b
            j21 = (_d_du(u, v, w, c, 2) - fs * _d_du(u, v, w, c, 3)) / d
            j22 = (_d_dv(u, v, w, c, 2) - fs * _d_dv(u, v, w, c, 3)) / d
            det = j11 * j22 - j12 * j21
            if det == 0.0:
                break
            u -= (j22 * rl - j12 * rs) / det
            v -= (j11 * rs - j21 * rl) / det
            if not (math.isfinite(u) and math.isfinite(v)):
                break


_forward = cast(Callable[..., None], JIT(_forward_kernel))
_inverse = cast(Callable[..., None], JIT(_inverse_kernel))


@dataclass(frozen=True, slots=True)
class InverseResult:
    """Ground coordinates from :meth:`RpcModel.image_to_ground`.

    Points that did not converge (or had non-finite input) are NaN in ``lon`` and ``lat``
    and False in ``converged``.
    """

    lon: F64
    lat: F64
    converged: NDArray[np.bool_]
    #: Newton iterations used by the slowest converged point (0 if none converged).
    iterations: int


#: The four coefficient vectors, in the column order of :attr:`RpcModel.coeffs`.
COEFFS: Final = ("line_num", "line_den", "samp_num", "samp_den")

#: The ten offsets and scales, by field name.
SCALARS: Final = (
    "line_off", "samp_off", "lat_off", "lon_off", "height_off",
    "line_scale", "samp_scale", "lat_scale", "lon_scale", "height_scale",
)  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class RpcModel:
    """An RPC00B model. Build it with :meth:`from_coefficients`, which validates it."""

    line_off: float
    samp_off: float
    lat_off: float
    lon_off: float
    height_off: float
    line_scale: float
    samp_scale: float
    lat_scale: float
    lon_scale: float
    height_scale: float
    #: Shape (20, 4), read-only: columns are line numerator, line denominator, sample
    #: numerator, sample denominator.
    coeffs: F64 = field(repr=False)
    #: Vendor-stated bias and random error in metres, when given (NaN otherwise).
    err_bias: float = math.nan
    err_rand: float = math.nan
    _params: F64 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        p = np.array(
            [
                self.lon_off, self.lat_off, self.height_off,
                1 / self.lon_scale, 1 / self.lat_scale, 1 / self.height_scale,
                self.line_off, self.samp_off, self.line_scale, self.samp_scale,
                *self._affine_inverse(),
            ]
        )  # fmt: skip
        p.flags.writeable = False
        object.__setattr__(self, "_params", p)

    def _affine_inverse(self) -> tuple[float, float, float, float]:
        """Inverse of the (lon, lat) block of the numerators' linear terms, row-major."""
        c = self.coeffs
        m = np.array([[c[1, 0], c[2, 0]], [c[1, 2], c[2, 2]]])
        det = float(np.linalg.det(m))
        if not math.isfinite(det) or abs(det) < 1e-12:
            return 0.0, 0.0, 0.0, 0.0  # fall back to starting at the ground offset
        inv = np.linalg.inv(m)
        return float(inv[0, 0]), float(inv[0, 1]), float(inv[1, 0]), float(inv[1, 1])

    @classmethod
    def from_coefficients(
        cls,
        coeffs: Mapping[str, ArrayLike],
        *,
        err_bias: float = math.nan,
        err_rand: float = math.nan,
        **scalars: float,
    ) -> RpcModel:
        """Validate and build a model. Raises ``ValueError`` on malformed input.

        ``coeffs`` maps each name in :data:`COEFFS` to its 20 coefficients; ``scalars``
        are the ten offsets and scales named in :data:`SCALARS`.
        """
        if set(coeffs) != set(COEFFS):
            raise ValueError(f"coefficients must be exactly {', '.join(COEFFS)}")
        cols = []
        for name in COEFFS:
            arr = np.asarray(coeffs[name], dtype=np.float64)
            if arr.shape != (N_TERMS,):
                raise ValueError(f"{name}: expected {N_TERMS} coefficients, got shape {arr.shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"{name}: coefficients must be finite")
            if name.endswith("_den") and not arr.any():
                raise ValueError(f"{name}: all coefficients are zero")
            cols.append(arr)

        if missing := set(SCALARS) - scalars.keys():
            raise ValueError(f"missing offsets/scales: {', '.join(sorted(missing))}")
        if extra := scalars.keys() - set(SCALARS):
            raise ValueError(f"unknown parameters: {', '.join(sorted(extra))}")
        values = {k: float(scalars[k]) for k in SCALARS}
        for k, x in values.items():
            if not math.isfinite(x):
                raise ValueError(f"{k}: must be finite, got {x}")
            if k.endswith("_scale") and x == 0.0:
                raise ValueError(f"{k}: must be non-zero")

        matrix = np.ascontiguousarray(np.stack(cols, axis=1))
        matrix.flags.writeable = False
        return cls(coeffs=matrix, err_bias=float(err_bias), err_rand=float(err_rand), **values)

    def with_coeffs(self, coeffs: F64) -> RpcModel:
        """The same offsets and scales with new (20, 4) coefficients, validated, and no
        vendor error estimates (they describe this model, not the new one)."""
        return RpcModel.from_coefficients(
            dict(zip(COEFFS, np.asarray(coeffs).T, strict=True)),
            **{k: getattr(self, k) for k in SCALARS},
        )

    def reframed(
        self,
        ground: tuple[float, float, float, float, float, float],
        image: tuple[float, float, float, float],
        origin: tuple[float, float] = (0.0, 0.0),
    ) -> RpcModel:
        """The same projection, renormalised to a new validity box and, optionally, a crop.

        ``ground`` is (lon_off, lat_off, height_off, lon_scale, lat_scale, height_scale)
        and ``image`` (line_off, samp_off, line_scale, samp_scale) of the new model, whose
        pixel (0, 0) is pixel ``origin`` (line, samp) of this one. A cubic in affinely
        changed variables is still a cubic, so the result projects exactly as this model
        does (to rounding) in the new box; it is solved on a grid there.
        """
        lon_off, lat_off, h_off, lon_s, lat_s, h_s = ground
        line_off, samp_off, line_s, samp_s = image
        u, v, w = unit_cube(5)
        # This model's normalised ground coordinates at the new box's grid points.
        old = rpc_terms((u * lon_s + lon_off - self.lon_off) / self.lon_scale,
                        (v * lat_s + lat_off - self.lat_off) / self.lat_scale,
                        (w * h_s + h_off - self.height_off) / self.height_scale)  # fmt: skip
        sub = np.linalg.lstsq(rpc_terms(u, v, w), old @ self.coeffs, rcond=None)[0]
        # Normalised line in the new frame: (L * line_scale + line_off - origin - line_off')
        # / line_scale', an affine of L = num / den, so num' = a * num + b * den.
        c = sub.copy()
        for k, (scale, off, o, new_off, new_scale) in enumerate(
            ((self.line_scale, self.line_off, origin[0], line_off, line_s),
             (self.samp_scale, self.samp_off, origin[1], samp_off, samp_s))
        ):  # fmt: skip
            c[:, 2 * k] = (
                scale * sub[:, 2 * k] + (off - o - new_off) * sub[:, 2 * k + 1]
            ) / new_scale
        values = dict(zip(SCALARS, (line_off, samp_off, lat_off, lon_off, h_off, line_s, samp_s,
                                    lat_s, lon_s, h_s), strict=True))  # fmt: skip
        return RpcModel.from_coefficients(dict(zip(COEFFS, c.T, strict=True)), **values)

    def ground_to_image(self, lon: ArrayLike, lat: ArrayLike, height: ArrayLike) -> tuple[F64, F64]:
        """Project ground points (degrees, degrees, metres above WGS 84) to (line, sample).

        Inputs broadcast together; outputs have the broadcast shape.
        """
        shape, (x, y, z) = flatten_broadcast(lon, lat, height)
        line = np.empty_like(x)
        samp = np.empty_like(x)
        # Points where a denominator is zero come back inf/NaN; the compiled kernel never
        # warns, and this keeps the uncompiled (coverage) run the same.
        with np.errstate(all="ignore"):
            _forward(x, y, z, self.coeffs, self._params, line, samp)
        return line.reshape(shape), samp.reshape(shape)

    def image_to_ground(
        self,
        line: ArrayLike,
        samp: ArrayLike,
        height: ArrayLike,
        *,
        tol_px: float = 1e-6,
        max_iter: int = 20,
    ) -> InverseResult:
        """Intersect image rays with the surface ``height`` (metres above WGS 84).

        Newton's method on normalised (L, P), started at the model's ground offset. A
        point converges when its re-projection is within ``tol_px`` of the target on both
        axes; points that do not within ``max_iter`` iterations come back as NaN.
        """
        if not tol_px > 0 or max_iter < 1:
            raise ValueError("tol_px must be positive and max_iter at least 1")
        shape, (li, sa, z) = flatten_broadcast(line, samp, height)
        lon = np.empty_like(li)
        lat = np.empty_like(li)
        iters = np.empty(li.shape, dtype=np.int64)
        with np.errstate(all="ignore"):  # diverging points overflow; see ground_to_image
            _inverse(li, sa, z, self.coeffs, self._params, float(tol_px), int(max_iter),
                     lon, lat, iters)  # fmt: skip
        return InverseResult(
            lon.reshape(shape),
            lat.reshape(shape),
            (iters > 0).reshape(shape),
            int(iters.max(initial=0)),
        )


def corners_to_ground(
    model: RpcModel, size: tuple[int, int], heights: Sequence[float], *, edges: bool = False
) -> tuple[F64, F64]:
    """Longitude and latitude of an image's corners and centre at each of ``heights``:
    the corner pixels' centres, or with ``edges`` their outer edges. ``size`` is (rows,
    columns). ValueError if any does not project to the ground."""
    pad = 0.5 if edges else 0.0
    top, left, bottom, right = -pad, -pad, size[0] - 1.0 + pad, size[1] - 1.0 + pad
    n = len(heights)
    line = np.tile([top, top, bottom, bottom, (top + bottom) / 2], n)
    samp = np.tile([left, right, left, right, (left + right) / 2], n)
    g = model.image_to_ground(line, samp, np.repeat(np.asarray(heights, np.float64), 5))
    if not g.converged.all():
        raise ValueError("the image corners do not project to the ground")
    return g.lon, g.lat


def gsd_m(model: RpcModel, height: float) -> float:
    """Mean ground size of one image pixel at the scene centre, in metres."""
    lc, sc = model.line_off, model.samp_off
    g = model.image_to_ground([lc, lc + 1.0, lc], [sc, sc, sc + 1.0], [height] * 3)
    if not g.converged.all():
        raise ValueError("the scene centre does not project to the ground")
    k, coslat = M_PER_DEG, math.cos(math.radians(float(g.lat[0])))
    d = [math.hypot((g.lon[i] - g.lon[0]) * k * coslat, (g.lat[i] - g.lat[0]) * k) for i in (1, 2)]
    return 0.5 * (d[0] + d[1])
