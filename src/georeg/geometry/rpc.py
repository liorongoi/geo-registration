"""Rational polynomial camera (RPC00B) model with compiled, parallel projections.

An RPC maps ground (longitude, latitude, ellipsoidal height, WGS 84) to image (line,
sample) as the ratio of two cubic polynomials per image axis, in normalised coordinates.
Image coordinates here are the RPC's own: 0-based, with integer values at pixel centres,
as NITF RPC00B and the vendor formats GDAL reads define them. GDAL's transformer reports
pixel corners instead (centre + 0.5); the GDAL interop test pins that difference.

Speed: projections run as Numba kernels, one fused loop per point across all CPU cores,
so the 20 monomials are formed once in registers and the four polynomials are summed
together. Measured, this is over 20x faster than the same maths as NumPy array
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
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, cast

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

F64 = NDArray[np.float64]

#: Number of terms in each RPC00B cubic polynomial.
N_TERMS: Final = 20

# error_model="numpy": division by zero gives inf/NaN as in NumPy instead of raising, and
# the kernels skip the per-division checks. The GIL stays held (no nogil): the kernels
# already use every core, and Numba's fallback "workqueue" threading layer (macOS without
# OpenMP or TBB) aborts the process if two threads enter a parallel kernel at once.
_JIT = numba.njit(parallel=True, cache=True, error_model="numpy")
_JIT_INLINE = numba.njit(inline="always", cache=True, error_model="numpy")

# Layout of the parameter vector passed to the kernels.
_P_LON_OFF, _P_LAT_OFF, _P_H_OFF = 0, 1, 2
_P_LON_INV, _P_LAT_INV, _P_H_INV = 3, 4, 5
_P_LINE_OFF, _P_SAMP_OFF, _P_LINE_SCALE, _P_SAMP_SCALE = 6, 7, 8, 9


def _poly4_py(u: float, v: float, w: float, c: F64) -> tuple[float, float, float, float]:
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


def _poly4_grad_py(
    u: float, v: float, w: float, c: F64
) -> tuple[float, float, float, float, float, float, float, float]:
    """d/du then d/dv of the four polynomials, each in the same column order."""
    uv, uw, vw = u * v, u * w, v * w
    uu, vv, ww = u * u, v * v, w * w
    tu = (0.0, 1.0, 0.0, 0.0, v, w, 0.0, 2 * u, 0.0, 0.0, vw, 3 * uu, vv, ww, 2 * uv,
          0.0, 0.0, 2 * uw, 0.0, 0.0)  # fmt: skip
    tv = (0.0, 0.0, 1.0, 0.0, u, 0.0, w, 0.0, 2 * v, 0.0, uw, 0.0, 2 * uv, 0.0, uu,
          3 * vv, ww, 0.0, 2 * vw, 0.0)  # fmt: skip
    a = b = s = d = ea = eb = es = ed = 0.0
    for k in range(N_TERMS):
        x, y = tu[k], tv[k]
        a += x * c[k, 0]
        b += x * c[k, 1]
        s += x * c[k, 2]
        d += x * c[k, 3]
        ea += y * c[k, 0]
        eb += y * c[k, 1]
        es += y * c[k, 2]
        ed += y * c[k, 3]
    return a, b, s, d, ea, eb, es, ed


_poly4 = _JIT_INLINE(_poly4_py)
_poly4_grad = _JIT_INLINE(_poly4_grad_py)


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
        u = 0.0
        v = 0.0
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
            au, bu, su, du, av, bv, sv, dv = _poly4_grad(u, v, w, c)
            # Quotient rule: d(n/d) = (n' - (n/d) d') / d.
            j11 = (au - fl * bu) / b
            j12 = (av - fl * bv) / b
            j21 = (su - fs * du) / d
            j22 = (sv - fs * dv) / d
            det = j11 * j22 - j12 * j21
            if det == 0.0:
                break
            u -= (j22 * rl - j12 * rs) / det
            v -= (j11 * rs - j21 * rl) / det
            if not (math.isfinite(u) and math.isfinite(v)):
                break


_forward = cast(Callable[..., None], _JIT(_forward_kernel))
_inverse = cast(Callable[..., None], _JIT(_inverse_kernel))


def _flat(*arrays: ArrayLike) -> tuple[tuple[int, ...], list[F64]]:
    """Broadcast inputs together and flatten them to contiguous float64 vectors."""
    b = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in arrays))
    return b[0].shape, [np.ascontiguousarray(x).reshape(-1) for x in b]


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
            ]
        )  # fmt: skip
        p.flags.writeable = False
        object.__setattr__(self, "_params", p)

    @classmethod
    def from_coefficients(
        cls,
        *,
        line_num: ArrayLike,
        line_den: ArrayLike,
        samp_num: ArrayLike,
        samp_den: ArrayLike,
        err_bias: float = math.nan,
        err_rand: float = math.nan,
        **scalars: float,
    ) -> RpcModel:
        """Validate and build a model. Raises ``ValueError`` on malformed input.

        ``scalars`` are the ten offsets and scales named in :data:`SCALARS`.
        """
        cols = []
        for name, c in (
            ("line_num", line_num),
            ("line_den", line_den),
            ("samp_num", samp_num),
            ("samp_den", samp_den),
        ):
            arr = np.asarray(c, dtype=np.float64)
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

        coeffs = np.ascontiguousarray(np.stack(cols, axis=1))
        coeffs.flags.writeable = False
        return cls(coeffs=coeffs, err_bias=float(err_bias), err_rand=float(err_rand), **values)

    def ground_to_image(self, lon: ArrayLike, lat: ArrayLike, height: ArrayLike) -> tuple[F64, F64]:
        """Project ground points (degrees, degrees, metres above WGS 84) to (line, sample).

        Inputs broadcast together; outputs have the broadcast shape.
        """
        shape, (x, y, z) = _flat(lon, lat, height)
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
        shape, (li, sa, z) = _flat(line, samp, height)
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
