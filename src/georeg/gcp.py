"""Ground control points entered by hand (Lior, 12 Dec): points whose ground position is
known, measured in an image by an operator.

A mission brings them as a CSV file, one row per point and image:

==============  ==========================================================================
Column          Meaning
==============  ==========================================================================
id              The point's name (unique per image).
image           The image's name in the mission.
line, sample    Where the operator measured it in the image, in pixels (0 at the centre
                of the first pixel, as the RPC counts).
lon, lat        Its ground position, WGS 84 degrees; or ``x``, ``y`` and ``epsg``, in
                that CRS.
height          Its height above the ellipsoid in metres; empty: from the DEM.
source          ``orthophoto`` (read off an orthophoto) or ``gnss`` (surveyed).
accuracy_m      Its ground position's error, one sigma per axis, in metres: the
                orthophoto's accuracy, or the survey's.
use             ``control`` (the fit uses it; the default), ``check`` (held out, to
                measure the corrected RPC; surveyed points make the best check points)
                or ``off`` (kept in the file, used for neither: a point the operator
                switched off, say one the report flags; submit the mission again to
                refit). An ``off`` row is still read and checked like the others.
source_name     Optional: which orthophoto or survey it came from.
==============  ==========================================================================

Control points join the fit with the automatic tie points, weighted by their accuracy and
the operator's measuring precision (:data:`CLICK_PX`). Check points measure the corrected
RPC; each point's residual is reported, and a point off by more than
:data:`OUTLIER_SIGMAS` times its expected error is flagged for the operator (it still
counts in the check's CE90).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

import numpy as np

from georeg.geometry._kernels import F64

if TYPE_CHECKING:
    from georeg.geometry.bias import RpcBias
    from georeg.geometry.height import HeightService
    from georeg.geometry.rpc import RpcModel

#: An operator's measuring precision in the image, one sigma per axis, in pixels.
CLICK_PX: Final = 0.5
#: The precision of an automatic tie point, one sigma per axis, in pixels: a control point
#: as precise weighs as much as a tie point of score 1.
AUTO_SIGMA_PX: Final = 1.0
#: A point off by more than this many times its expected error is flagged as an outlier.
OUTLIER_SIGMAS: Final = 3.0
#: The fewest check points whose CE90 the grade takes.
MIN_CHECK_POINTS: Final = 3
#: The most rows a GCP file may hold.
MAX_ROWS: Final = 100_000
#: The longest point id.
ID_LENGTH: Final = 64
#: The columns of the GCP files georeg writes (positions as lon, lat; see the table above).
COLUMNS: Final = ("id", "image", "line", "sample", "lon", "lat", "height", "source",
                  "accuracy_m", "use", "source_name")  # fmt: skip


class Source(StrEnum):
    ORTHOPHOTO = "orthophoto"
    GNSS = "gnss"


class Use(StrEnum):
    CONTROL = "control"
    CHECK = "check"
    #: Kept in the file but left out of the fit and the check (the operator's call, say on
    #: a point the report flags); the report still gives its residual.
    OFF = "off"


@dataclass(frozen=True, slots=True)
class Gcps:
    """One image's GCPs: one entry per point. ``height`` is NaN where the DEM gives it."""

    ids: tuple[str, ...]
    line: F64
    samp: F64
    lon: F64
    lat: F64
    height: F64
    sigma_m: F64
    source: tuple[Source, ...]
    use: tuple[Use, ...]
    source_name: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.ids)

    def _is(self, use: Use) -> np.ndarray:
        return np.array([u is use for u in self.use], dtype=bool)

    @property
    def control(self) -> np.ndarray:
        """Which points are control points."""
        return self._is(Use.CONTROL)

    @property
    def check(self) -> np.ndarray:
        """Which points are check points."""
        return self._is(Use.CHECK)

    @property
    def off(self) -> np.ndarray:
        """Which points the operator switched off: neither control nor check."""
        return self._is(Use.OFF)

    @property
    def has_control(self) -> bool:
        return bool(self.control.any())

    def heights_from(self, heights: HeightService, size: tuple[int, int]) -> F64:
        """The points' heights, the DEM's where the file gives none; ValueError naming a
        point measured outside the image (``size``: rows, columns) or where the DEM has no
        height."""
        rows, cols = size
        inside = (self.line >= -0.5) & (self.line <= rows - 0.5)
        inside &= (self.samp >= -0.5) & (self.samp <= cols - 0.5)
        inside |= self.off  # a point switched off fails nothing
        if not inside.all():
            raise ValueError(f"GCP {self.ids[int(np.argmin(inside))]!r} is outside the image")
        h = self.height.copy()
        if (gap := ~np.isfinite(h)).any():
            h[gap] = heights.heights(self.lon[gap], self.lat[gap])
        if not (ok := np.isfinite(h) | self.off).all():
            raise ValueError(f"GCP {self.ids[int(np.argmin(ok))]!r} has no height and lies "
                             "outside the DEM")  # fmt: skip
        return h

    def weights(self, gsd_m: float) -> F64:
        """Each point's weight in the fit, as a tie point's score: (AUTO_SIGMA_PX over its
        expected error in pixels) squared."""
        return (AUTO_SIGMA_PX / self.sigma_px(gsd_m)) ** 2

    def sigma_px(self, gsd_m: float) -> F64:
        """Each point's expected error in the image, one sigma per axis, in pixels: its
        ground accuracy and the operator's measuring."""
        return np.hypot(self.sigma_m / gsd_m, CLICK_PX)


def _number(row: Mapping[str, str], key: str, where: str, *, required: bool = True) -> float:
    text = (row.get(key) or "").strip()
    if not text:
        if required:
            raise ValueError(f"{where}: {key} is missing")
        return math.nan
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{where}: {key} is not a number ({text[:40]!r})") from None
    if not math.isfinite(value):
        raise ValueError(f"{where}: {key} must be finite")
    return value


def _choice[E: StrEnum](kind: type[E], row: Mapping[str, str], key: str, where: str,
                        default: E | None = None) -> E:  # fmt: skip
    text = (row.get(key) or "").strip().lower()
    if not text and default is not None:
        return default
    try:
        return kind(text)
    except ValueError:
        options = ", ".join(e.value for e in kind)
        raise ValueError(f"{where}: {key} must be one of {options}, got {text[:40]!r}") from None


#: A map position whose round trip through WGS 84 moves it further than this, in the
#: CRS's units, is outside the CRS's domain (PROJ gives such points a plausible but wrong
#: lon, lat, for example a UTM northing of 1e12).
ROUND_TRIP_TOLERANCE: Final = 0.01


def _to_wgs84(x: F64, y: F64, epsg: int) -> tuple[F64, F64]:
    """WGS 84 lon, lat of map positions in EPSG:``epsg``; NaN for a position outside the
    CRS's domain. ValueError for a CRS PROJ does not know."""
    import rasterio.warp  # noqa: PLC0415 (PROJ, only when a file gives map coordinates)
    from rasterio._err import CPLE_BaseError  # noqa: PLC0415
    from rasterio.crs import CRS  # noqa: PLC0415

    from georeg.geometry.ortho import WGS84  # noqa: PLC0415

    try:
        crs = CRS.from_epsg(epsg)
    except Exception as exc:  # rasterio raises its own CRSError
        raise ValueError(f"unknown CRS EPSG:{epsg}") from exc

    def transform(src: object, dst: object, a: F64, b: F64) -> tuple[F64, F64]:
        """``rasterio.warp.transform``, with NaN where PROJ refuses a point (it refuses
        the whole call, so then the points go one at a time)."""
        try:
            u, v = rasterio.warp.transform(src, dst, a, b)
        except CPLE_BaseError:
            pairs = []
            for ai, bi in zip(a.tolist(), b.tolist(), strict=True):
                try:
                    (ui,), (vi,) = rasterio.warp.transform(src, dst, [ai], [bi])
                except CPLE_BaseError:
                    ui = vi = math.nan
                pairs.append((ui, vi))
            u, v = zip(*pairs, strict=True)
        return np.asarray(u, np.float64), np.asarray(v, np.float64)

    lon, lat = transform(crs, WGS84, x, y)
    ok = np.isfinite(lon) & np.isfinite(lat)
    if ok.any():  # only the points PROJ took make the round trip
        bx, by = transform(WGS84, crs, lon[ok], lat[ok])
        with np.errstate(invalid="ignore"):
            ok[ok] = np.hypot(bx - x[ok], by - y[ok]) <= ROUND_TRIP_TOLERANCE
    return np.where(ok, lon, np.nan), np.where(ok, lat, np.nan)


def _position(row: Mapping[str, str], where: str) -> tuple[float, float, int | None]:
    """lon, lat and None; or x, y and their EPSG code."""
    if (row.get("lon") or "").strip() or (row.get("lat") or "").strip():
        lon, lat = _number(row, "lon", where), _number(row, "lat", where)
        if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            raise ValueError(f"{where}: lon and lat must be WGS 84 degrees")
        return lon, lat, None
    x, y, epsg = _number(row, "x", where), _number(row, "y", where), _number(row, "epsg", where)
    if epsg != int(epsg) or not 1024 <= epsg <= 999_999:
        raise ValueError(f"{where}: epsg must be an EPSG code")
    return x, y, int(epsg)


def _point(row: Mapping[str, str], where: str) -> tuple[object, ...]:
    """The row's point after its id and image: line, samp, then the position (see
    :func:`_position`), height, sigma, source, use, source name."""
    line, samp = _number(row, "line", where), _number(row, "sample", where)
    a, b, epsg = _position(row, where)
    height = _number(row, "height", where, required=False)
    sigma = _number(row, "accuracy_m", where)
    if not 0.0 < sigma <= 1000.0:
        raise ValueError(f"{where}: accuracy_m must be over 0 and at most 1000 m")
    source = _choice(Source, row, "source", where)
    use = _choice(Use, row, "use", where, Use.CONTROL)
    name = (row.get("source_name") or "").strip()[:200]
    return line, samp, a, b, epsg, height, sigma, source, use, name


def parse_gcps(rows: Iterable[Mapping[str, str]], images: Iterable[str]) -> dict[str, Gcps]:
    """The GCPs of each image, from the CSV ``rows`` (dicts by column name); ``images``
    the mission's image names. ValueError, naming the row, on anything it cannot use."""
    known = set(images)
    per: dict[str, list[list[object]]] = {}
    seen: set[tuple[str, str]] = set()
    for n, row in enumerate(rows, start=2):  # row 1 is the header
        if n - 1 > MAX_ROWS:
            raise ValueError(f"a GCP file holds at most {MAX_ROWS} rows")
        where = f"row {n}"
        pid, image = (row.get("id") or "").strip(), (row.get("image") or "").strip()
        if not pid or len(pid) > ID_LENGTH:
            raise ValueError(f"{where}: id must be 1 to {ID_LENGTH} characters")
        if image not in known:
            raise ValueError(f"{where}: no image {image[:64]!r} in the mission")
        if (image, pid) in seen:
            raise ValueError(f"{where}: point {pid!r} is given twice for {image}")
        seen.add((image, pid))
        per.setdefault(image, []).append([pid, *_point(row, where)])
    # Map coordinates to WGS 84, one transform per CRS.
    by_crs: dict[int, list[list[object]]] = {}
    for points in per.values():
        for p in points:
            if p[5] is not None:
                by_crs.setdefault(int(p[5]), []).append(p)  # type: ignore[call-overload]
    for epsg, points in by_crs.items():
        xs = np.array([p[3] for p in points], dtype=np.float64)
        ys = np.array([p[4] for p in points], dtype=np.float64)
        lon, lat = _to_wgs84(xs, ys, epsg)
        for p, lo, la in zip(points, lon.tolist(), lat.tolist(), strict=True):
            if not (math.isfinite(lo) and math.isfinite(la)):
                raise ValueError(f"point {p[0]!r}: x, y are outside EPSG:{epsg}")
            p[3], p[4] = lo, la
    return {image: _columns([[*p[:5], *p[6:]] for p in points])
            for image, points in per.items()}  # fmt: skip


def _columns(points: list[list[object]]) -> Gcps:
    cols = list(zip(*points, strict=True))

    def num(i: int) -> F64:
        return np.array(cols[i], dtype=np.float64)

    return Gcps(tuple(map(str, cols[0])), num(1), num(2), num(3), num(4), num(5), num(6),
                tuple(Source(s) for s in cols[7]), tuple(cols[8]),
                tuple(map(str, cols[9])))  # fmt: skip


def read_gcps(path: Path, images: Iterable[str]) -> dict[str, Gcps]:
    """:func:`parse_gcps` of the CSV file ``path`` (UTF-8, a header row first)."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        return gcps_from_csv(f, images)


def gcps_from_csv(f: TextIO, images: Iterable[str]) -> dict[str, Gcps]:
    """:func:`parse_gcps` of the CSV text in ``f`` (opened with ``newline=""``)."""
    reader = csv.DictReader(f)
    try:
        return parse_gcps(reader, images)
    except csv.Error as exc:  # a NUL byte, an overlong field: the file is unusable
        raise ValueError(f"GCP file, line {reader.line_num}: {exc}") from None


@dataclass(frozen=True, slots=True)
class GcpCheck:
    """Each GCP's residual under a corrected RPC, and the check points' error."""

    #: (n, 2) residual (line, sample) in metres on the ground: where the corrected RPC
    #: puts the point, less where the operator measured it.
    residuals_m: F64
    #: Each point's residual over its expected error is past :data:`OUTLIER_SIGMAS`.
    outlier: np.ndarray
    #: CE90 and RMSE of the check points, metres (outliers included: a check point is
    #: never dropped to flatter the result); None with fewer than :data:`MIN_CHECK_POINTS`.
    ce90_m: float | None
    rmse_m: float | None
    checks: int


def check_gcps(
    gcps: Gcps, model: RpcModel, bias: RpcBias | None, heights: F64, gsd_m: float
) -> GcpCheck:
    """Measure ``gcps`` (with ``heights``) under ``model`` corrected by ``bias``."""
    from georeg.geometry.bias import AdjustedRpc  # noqa: PLC0415 (the engine, when used)
    from georeg.qa.metrics import check_error  # noqa: PLC0415

    project = model if bias is None else AdjustedRpc(model, bias)
    line, samp = project.ground_to_image(gcps.lon, gcps.lat, heights)
    res = np.column_stack([line - gcps.line, samp - gcps.samp]) * gsd_m
    expected = gcps.sigma_px(gsd_m) * gsd_m * math.sqrt(2.0)  # radial, one sigma
    radial = np.hypot(res[:, 0], res[:, 1])
    outlier = (radial > OUTLIER_SIGMAS * expected) | ~np.isfinite(radial)
    err = check_error(res[gcps.check, 1], res[gcps.check, 0])
    enough = err.n >= MIN_CHECK_POINTS
    return GcpCheck(res, outlier, err.ce90 if enough else None, err.rmse if enough else None,
                    int(gcps.check.sum()))  # fmt: skip


def report_gcps(gcps: Gcps, check: GcpCheck) -> dict[str, object]:
    """The QA JSON's ``gcps`` entry."""
    from georeg.qa.report import finite  # noqa: PLC0415 (no JSON NaN)

    points = [
        {"id": gcps.ids[k], "use": gcps.use[k].value,
         "source": gcps.source[k].value, "source_name": gcps.source_name[k] or None,
         "accuracy_m": float(gcps.sigma_m[k]),
         "residual_m": {"sample": finite(float(check.residuals_m[k, 1])),
                        "line": finite(float(check.residuals_m[k, 0]))},
         "outlier": bool(check.outlier[k])}
        for k in range(gcps.count)
    ]  # fmt: skip
    return {"control": int(gcps.control.sum()), "check": check.checks,
            "off": int(gcps.off.sum()),
            "check_ce90_m": finite(check.ce90_m), "check_rmse_m": finite(check.rmse_m),
            "outliers": int((check.outlier & ~gcps.off).sum()), "points": points}  # fmt: skip
