"""Area of interest (AOI): where the operator needs the corrected RPC most accurate.

An RPC's real error over a large scene is not exactly the affine the bias model fits, so
one fit for the whole image trades accuracy everywhere, the AOI included. The operator
chooses the RPC's scope (:class:`RpcScope`):

* ``image``: one fit for the whole image, as without an AOI.
* ``aoi``: the fit uses only tie points in the AOI, and the output is an RPC valid there
  only, for the image cropped to the AOI (pixel (0, 0) at the crop's corner).
* ``aoi-focus``: the fit favours the AOI and the output covers the whole image. Tie points
  outside it are weighted ``falloff ** (d / width)``, ``d`` their distance to the AOI and
  ``width`` the AOI's size (the square root of its area); ``falloff`` is an operator
  parameter, by default a tenth at one AOI width.

An AOI is a GeoJSON Polygon or MultiPolygon in WGS 84 (a file holding a geometry, a
Feature or a FeatureCollection), or a ``lon0,lat0,lon1,lat1`` box. It is rasterised onto
the job's map grid, where membership and distance are one lookup per tie point.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import rasterio.features
import rasterio.warp
from numpy.typing import ArrayLike

from georeg.geometry._kernels import F32, F64
from georeg.geometry.ortho import TargetGrid

#: Larger AOI files are refused (a detailed national border is under 1 MiB).
MAX_AOI_BYTES: Final = 8 * 1024 * 1024
_WGS84: Final = "EPSG:4326"


class RpcScope(StrEnum):
    IMAGE = "image"
    AOI = "aoi"
    AOI_FOCUS = "aoi-focus"


def _polygons(obj: Any) -> list[dict[str, Any]]:
    """The Polygon and MultiPolygon geometries of a GeoJSON object."""
    kind = obj.get("type") if isinstance(obj, dict) else None
    if kind == "FeatureCollection":
        return [g for f in obj.get("features") or [] for g in _polygons(f)]
    if kind == "Feature":
        return _polygons(obj.get("geometry"))
    if kind in {"Polygon", "MultiPolygon"} and isinstance(obj.get("coordinates"), list):
        return [{"type": kind, "coordinates": obj["coordinates"]}]
    raise ValueError(f"AOI: expected a Polygon or MultiPolygon, got {kind!r}")


@dataclass(frozen=True, slots=True)
class Aoi:
    """An area of interest: GeoJSON polygons in WGS 84 (lon, lat)."""

    geometries: tuple[dict[str, Any], ...]

    def __post_init__(self) -> None:
        self.bounds()  # coordinates must be finite (lon, lat) pairs

    @classmethod
    def parse(cls, text: str) -> Aoi:
        """From a ``lon0,lat0,lon1,lat1`` box or the path of a GeoJSON file."""
        parts = text.split(",")
        if len(parts) == 4 and not Path(text).exists():
            try:
                lon0, lat0, lon1, lat1 = (float(p) for p in parts)
            except ValueError:
                raise ValueError(f"AOI box: four numbers expected, got {text!r}") from None
            return cls.box(lon0, lat0, lon1, lat1)
        return cls.read(Path(text))

    @classmethod
    def box(cls, lon0: float, lat0: float, lon1: float, lat1: float) -> Aoi:
        if not all(map(math.isfinite, (lon0, lat0, lon1, lat1))):
            raise ValueError("AOI box: values must be finite")
        if not (-180 <= lon0 < lon1 <= 180 and -90 <= lat0 < lat1 <= 90):
            raise ValueError("AOI box: need lon0 < lon1 and lat0 < lat1, in degrees")
        ring = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
        return cls(({"type": "Polygon", "coordinates": [ring]},))

    @classmethod
    def read(cls, path: Path) -> Aoi:
        """Read a GeoJSON file (untrusted: size capped, polygons only)."""
        if not path.is_file():
            raise ValueError(f"AOI: {path.name} is not a file")
        with path.open("rb") as f:
            data = f.read(MAX_AOI_BYTES + 1)
        if len(data) > MAX_AOI_BYTES:
            raise ValueError(f"AOI: {path.name} is over {MAX_AOI_BYTES} bytes")
        try:
            obj = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"AOI: {path.name} is not GeoJSON ({e})") from None
        geoms = _polygons(obj)
        if not geoms:
            raise ValueError(f"AOI: {path.name} has no polygon")
        return cls(tuple(geoms))

    def bounds(self) -> tuple[float, float, float, float]:
        """(lon0, lat0, lon1, lat1)."""
        try:
            xy = np.array(
                [p for g in self.geometries for p in _points(g["coordinates"])], np.float64
            )
        except (TypeError, ValueError):
            xy = np.zeros(0)
        if xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(xy[:, :2]).all():
            raise ValueError("AOI: coordinates must be finite (lon, lat) pairs")
        return (
            float(xy[:, 0].min()),
            float(xy[:, 1].min()),
            float(xy[:, 0].max()),
            float(xy[:, 1].max()),
        )

    def raster(self, grid: TargetGrid, *, distance: bool = True) -> AoiRaster:
        """Rasterise onto ``grid``: membership and, with ``distance``, the distance to the
        AOI in metres (a float32 raster the size of the grid: only weights need it)."""
        shapes = [rasterio.warp.transform_geom(_WGS84, grid.crs, g) for g in self.geometries]
        inside = rasterio.features.rasterize(
            ((s, 1) for s in shapes), out_shape=(grid.height, grid.width),
            transform=grid.transform, fill=0, dtype="uint8", all_touched=True,
        ).astype(bool)  # fmt: skip
        res = math.sqrt(abs(grid.transform.a * grid.transform.e))
        dist: F32 | None = None
        if distance and inside.any():
            dist = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)
            dist *= np.float32(res)
        elif distance:
            dist = np.full(inside.shape, np.inf, np.float32)
        width = math.sqrt(float(inside.sum())) * res
        return AoiRaster(grid, inside, dist, width)


def _points(coords: Any) -> list[list[float]]:
    """All positions in nested GeoJSON coordinates."""
    if isinstance(coords, list) and coords and isinstance(coords[0], (int, float)):
        return [coords]
    if not isinstance(coords, list):
        raise ValueError("AOI: malformed coordinates")
    return [p for c in coords for p in _points(c)]


@dataclass(frozen=True, slots=True, eq=False)
class AoiRaster:
    """An AOI on a map grid."""

    grid: TargetGrid
    #: (H, W) True inside the AOI.
    inside: np.ndarray
    #: (H, W) distance to the AOI in metres, 0 inside (inf when the AOI misses the grid);
    #: None when rasterised without it.
    distance_m: F32 | None
    #: The AOI's size on the grid: the square root of its area, metres (0 when it misses).
    width_m: float

    def _index(self, x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = ~self.grid.transform
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        col, row = t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f
        c, r = np.floor(col).astype(np.intp), np.floor(row).astype(np.intp)
        ok = (c >= 0) & (c < self.grid.width) & (r >= 0) & (r < self.grid.height)
        return ok, r.clip(0, self.grid.height - 1), c.clip(0, self.grid.width - 1)

    def contains(self, x: ArrayLike, y: ArrayLike) -> np.ndarray:
        """Whether map points (in the grid's CRS) are in the AOI."""
        ok, r, c = self._index(x, y)
        out: np.ndarray = ok & self.inside[r, c]
        return out

    def weights(self, x: ArrayLike, y: ArrayLike, falloff: float) -> F64:
        """Fit weights of map points: 1 inside, ``falloff ** (d / width)`` outside."""
        if not 0.0 <= falloff <= 1.0:
            raise ValueError("falloff must be in [0, 1]")
        if self.distance_m is None:
            raise ValueError("weights need an AOI rasterised with its distance")
        ok, r, c = self._index(x, y)
        d = np.where(ok, self.distance_m[r, c], np.inf).astype(np.float64)
        if self.width_m <= 0.0:
            return np.zeros_like(d)
        with np.errstate(divide="ignore"):
            w: F64 = np.where(d <= 0.0, 1.0, np.power(falloff, d / self.width_m))
        return w
