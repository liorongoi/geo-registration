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

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import rasterio.features
import rasterio.warp
from affine import Affine
from numpy.typing import ArrayLike
from rasterio.windows import Window, from_bounds

from georeg import untrusted_json
from georeg.geometry._kernels import F64
from georeg.geometry.ortho import TargetGrid

#: Larger AOI files are refused (a detailed national border is under 1 MiB).
MAX_AOI_BYTES: Final = 8 * 1024 * 1024
_WGS84: Final = "EPSG:4326"


class RpcScope(StrEnum):
    IMAGE = "image"
    AOI = "aoi"
    AOI_FOCUS = "aoi-focus"


def _kind(obj: Any) -> str | None:
    kind = obj.get("type") if isinstance(obj, dict) else None
    return kind if isinstance(kind, str) else None


def _polygons(obj: Any) -> list[dict[str, Any]]:
    """The Polygon and MultiPolygon geometries of a GeoJSON object: a geometry, a Feature
    or a FeatureCollection of Features (GeoJSON nests no deeper)."""
    if _kind(obj) == "FeatureCollection":
        features = obj.get("features") or []
        if not isinstance(features, list):
            raise ValueError("AOI: a FeatureCollection's features must be a list")
        if any(_kind(f) != "Feature" for f in features):
            raise ValueError("AOI: a FeatureCollection holds Features only")
    else:
        features = [obj]
    geometries = [f.get("geometry") if _kind(f) == "Feature" else f for f in features]
    for g in geometries:
        if _kind(g) not in {"Polygon", "MultiPolygon"} or not isinstance(
            g.get("coordinates"), list
        ):
            raise ValueError(f"AOI: expected a Polygon or MultiPolygon, got {_kind(g)!r}")
    return [{"type": g["type"], "coordinates": g["coordinates"]} for g in geometries]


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
    def from_geojson(cls, obj: Any) -> Aoi:
        """From a GeoJSON object (a geometry, a Feature or a FeatureCollection)."""
        geoms = _polygons(obj)
        if not geoms:
            raise ValueError("AOI: no polygon")
        return cls(tuple(geoms))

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
            return cls.from_bytes(f.read(MAX_AOI_BYTES + 1), path.name)

    @classmethod
    def from_bytes(cls, data: bytes, name: str) -> Aoi:
        """From the bytes of the GeoJSON file ``name`` (untrusted: size capped, polygons
        only)."""
        if len(data) > MAX_AOI_BYTES:
            raise ValueError(f"AOI: {name} is over {MAX_AOI_BYTES} bytes")
        try:
            obj = untrusted_json.loads(data)
        except ValueError as e:  # bad UTF-8 or JSON, or nested too deeply
            raise ValueError(f"AOI: {name} is not GeoJSON ({e})") from None
        try:
            return cls.from_geojson(obj)
        except ValueError as e:
            raise ValueError(f"AOI: {name}: {str(e).removeprefix('AOI: ')}") from None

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
        lon, lat = xy[:, 0], xy[:, 1]
        if (np.abs(lon) > 180).any() or (np.abs(lat) > 90).any():
            raise ValueError("AOI: coordinates must be (lon, lat) in degrees (WGS 84)")
        return (
            float(xy[:, 0].min()),
            float(xy[:, 1].min()),
            float(xy[:, 0].max()),
            float(xy[:, 1].max()),
        )

    def raster(self, grid: TargetGrid) -> AoiRaster:
        """Rasterise onto ``grid``, over the AOI's own window of it only (an AOI is
        usually a small part of a large scene)."""
        shapes = tuple(rasterio.warp.transform_geom(_WGS84, grid.crs, g) for g in self.geometries)
        x0, y0, x1, y1 = np.array([rasterio.features.bounds(s) for s in shapes]).T
        win = from_bounds(x0.min(), y0.min(), x1.max(), y1.max(), grid.transform)
        c0, r0 = max(math.floor(win.col_off) - 1, 0), max(math.floor(win.row_off) - 1, 0)
        c1 = min(math.ceil(win.col_off + win.width) + 1, grid.width)
        r1 = min(math.ceil(win.row_off + win.height) + 1, grid.height)
        if c1 <= c0 or r1 <= r0:
            raise ValueError("the AOI does not overlap the image")
        window = Window(c0, r0, c1 - c0, r1 - r0)
        inside = _burn(shapes, grid.window(window))
        if not inside.any():
            raise ValueError("the AOI does not overlap the image")
        return AoiRaster(grid, window, inside, shapes)


def _burn(shapes: tuple[dict[str, Any], ...], grid: TargetGrid) -> np.ndarray:
    """True on the pixels of ``grid`` the shapes touch."""
    out: np.ndarray = rasterio.features.rasterize(
        ((s, 1) for s in shapes), out_shape=(grid.height, grid.width),
        transform=grid.transform, fill=0, dtype="uint8", all_touched=True,
    ).view(bool)  # fmt: skip
    return out


def _points(coords: Any, depth: int = 0) -> list[list[float]]:
    """All positions in nested GeoJSON coordinates (a MultiPolygon's are the deepest:
    polygons of rings of positions)."""
    if isinstance(coords, list) and coords and isinstance(coords[0], (int, float)):
        return [coords]
    if not isinstance(coords, list) or depth == 3:
        raise ValueError("AOI: malformed coordinates")
    return [p for c in coords for p in _points(c, depth + 1)]


@dataclass(frozen=True, slots=True, eq=False)
class AoiRaster:
    """An AOI on a map grid, rasterised over its window of the grid."""

    grid: TargetGrid
    #: The AOI's bounding window on ``grid``.
    window: Window
    #: (window rows, window cols) True inside the AOI.
    inside: np.ndarray
    #: The AOI in the grid's CRS.
    shapes: tuple[dict[str, Any], ...]

    @property
    def res_m(self) -> float:
        return math.sqrt(abs(self.grid.transform.a * self.grid.transform.e))

    @property
    def width_m(self) -> float:
        """The AOI's size: the square root of its area, metres."""
        return math.sqrt(float(self.inside.sum())) * self.res_m

    def sub_grid(self, margin: int = 0) -> TargetGrid:
        """The AOI's window of the grid, plus ``margin`` pixels where the grid has them."""
        w, g = self.window, self.grid
        c0, r0 = max(w.col_off - margin, 0), max(w.row_off - margin, 0)
        c1 = min(w.col_off + w.width + margin, g.width)
        r1 = min(w.row_off + w.height + margin, g.height)
        return g.window(Window(c0, r0, c1 - c0, r1 - r0))

    def pixels(self, x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """(row, col) on the grid of map points, rounded down."""
        t = ~self.grid.transform
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        col, row = t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f
        return np.floor(row).astype(np.intp), np.floor(col).astype(np.intp)

    def contains(self, x: ArrayLike, y: ArrayLike) -> np.ndarray:
        """Whether map points (in the grid's CRS) are in the AOI."""
        r, c = self.pixels(x, y)
        h, w = self.inside.shape
        r, c = r - self.window.row_off, c - self.window.col_off
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        out: np.ndarray = ok & self.inside[r.clip(0, h - 1), c.clip(0, w - 1)]
        return out

    def weights(self, x: ArrayLike, y: ArrayLike, falloff: float) -> F64:
        """Fit weights of map points: 1 inside, ``falloff ** (d / width)`` outside, ``d``
        the distance to the AOI. The distance is measured on the grid coarsened to at
        most 2048 pixels a side (exact on smaller grids): the weights change over an AOI
        width, so this is far finer than they need, at a few MB on any scene."""
        if not 0.0 <= falloff <= 1.0:
            raise ValueError("falloff must be in [0, 1]")
        g = self.grid
        f = max(math.ceil(max(g.width, g.height) / 2048), 1)
        coarse = TargetGrid(g.crs, g.transform @ Affine.scale(f), -(-g.width // f),
                            -(-g.height // f))  # fmt: skip
        out = _burn(self.shapes, coarse)
        dist = cv2.distanceTransform((~out).view(np.uint8), cv2.DIST_L2, 5)
        r, c = self.pixels(x, y)
        r, c = r // f, c // f
        ok = (r >= 0) & (r < coarse.height) & (c >= 0) & (c < coarse.width)
        d = np.where(ok, dist[r.clip(0, coarse.height - 1), c.clip(0, coarse.width - 1)], np.inf)
        d = np.where(self.contains(x, y), 0.0, d * (self.res_m * f))
        with np.errstate(divide="ignore"):
            w: F64 = np.where(d <= 0.0, 1.0, np.power(falloff, d / self.width_m))
        return w
