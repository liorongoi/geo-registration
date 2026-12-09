"""Terrain heights above the WGS 84 ellipsoid, the height system RPCs use.

Copernicus DEM (GLO-30) heights are orthometric, above the EGM2008 geoid. RPCs need
ellipsoidal heights, ``h = H + N``, where ``N`` is the geoid undulation (about -100 to
+85 m worldwide). Skipping the conversion shifts every projected point by ``N`` times the
view angle's tangent, which at 30 degrees off nadir is tens of metres.

:class:`HeightService` merges the DEM tiles that cover an area, adds the geoid once per
DEM post, and then answers queries with one bilinear lookup per point in a parallel Numba
kernel. The geoid varies over tens of kilometres, so adding it at the 30 m DEM posts
instead of at each query point changes the result by far less than a millimetre.

Grids follow GDAL's convention: the affine transform gives pixel corners, and values sit
at pixel centres. A point outside the grid, or next to a nodata post, gets NaN.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

import numba
import numpy as np
import rasterio
import rasterio.merge
from numpy.typing import ArrayLike, NDArray
from rasterio.crs import CRS
from rasterio.transform import Affine

from georeg.geometry.rpc import F64, flatten_broadcast

F32 = NDArray[np.float32]

#: EGM2008 undulation grid at 2.5 arc-minutes, as published on the PROJ CDN.
EGM2008_FILE: Final = "us_nga_egm08_25.tif"

#: Tolerance, in pixels, for points on the outermost posts.
_EDGE_PX: Final = 1e-6


def _bilinear_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    grid: F32, x0: float, y0: float, dx: float, dy: float, wrap: bool, lon: F64, lat: F64,
    out: F64,
) -> None:  # fmt: skip
    rows, cols = grid.shape
    for i in numba.prange(lon.shape[0]):
        # Fractional pixel-centre coordinates.
        fx = (lon[i] - x0) / dx - 0.5
        fy = (lat[i] - y0) / dy - 0.5
        out[i] = math.nan
        # Points within _EDGE_PX of the outer posts count as on them (rounding in the
        # transform must not turn the last post into NaN).
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        if fy < -_EDGE_PX or fy > rows - 1 + _EDGE_PX:
            continue
        fy = min(max(fy, 0.0), rows - 1.0)
        if wrap:
            fx = fx % cols
        elif fx < -_EDGE_PX or fx > cols - 1 + _EDGE_PX:
            continue
        else:
            fx = min(max(fx, 0.0), cols - 1.0)
        # The last row/column interpolates from the one before it (weight 1 on itself);
        # a wrapping grid interpolates across the antimeridian instead.
        r = min(int(fy), rows - 2) if rows > 1 else 0
        if wrap:
            c = int(fx)
            c1 = (c + 1) % cols
        else:
            c = min(int(fx), cols - 2) if cols > 1 else 0
            c1 = min(c + 1, cols - 1)
        r1 = min(r + 1, rows - 1)
        ty = fy - r
        tx = fx - c
        top = grid[r, c] * (1.0 - tx) + grid[r, c1] * tx
        bottom = grid[r1, c] * (1.0 - tx) + grid[r1, c1] * tx
        out[i] = top * (1.0 - ty) + bottom * ty


_bilinear = cast(
    Callable[..., None],
    numba.njit(parallel=True, cache=True, error_model="numpy")(_bilinear_kernel),
)


@dataclass(frozen=True, slots=True, eq=False)
class Grid:
    """A north-up geographic grid (degrees) of float32 values; NaN marks no data."""

    values: F32 = field(repr=False)
    transform: Affine
    #: The grid spans all longitudes and wraps at the antimeridian (global geoid grids).
    wrap_lon: bool = False

    def __post_init__(self) -> None:
        t = self.transform
        if self.values.ndim != 2 or self.values.dtype != np.float32:
            raise ValueError("grid values must be a 2-D float32 array")
        if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
            raise ValueError("grid must be north-up with no rotation")
        if not self.values.flags.c_contiguous:
            object.__setattr__(self, "values", np.ascontiguousarray(self.values))
        self.values.flags.writeable = False

    def sample(self, lon: ArrayLike, lat: ArrayLike) -> F64:
        """Bilinear values at (lon, lat) in degrees; inputs broadcast together."""
        shape, (x, y) = flatten_broadcast(lon, lat)
        out = np.empty(x.shape[0])
        t = self.transform
        with np.errstate(all="ignore"):  # matches the compiled kernel when JIT is off
            _bilinear(self.values, t.c, t.f, t.a, t.e, self.wrap_lon, x, y, out)
        return out.reshape(shape)


def _check_geographic(crs: CRS | None, name: str) -> None:
    if crs is None or not crs.is_geographic:
        raise ValueError(f"{name}: expected geographic WGS 84 coordinates, got {crs}")


def read_grid(paths: Sequence[Path], bounds: tuple[float, float, float, float]) -> Grid:
    """Merge the rasters in ``paths`` over ``bounds`` (W, S, E, N degrees) into a grid.

    One pixel of margin is added on each side so points on the edge can be interpolated.
    """
    if not paths:
        raise ValueError("no rasters given")
    srcs = [rasterio.open(p) for p in paths]
    try:
        for p, s in zip(paths, srcs, strict=True):
            _check_geographic(s.crs, p.name)
        res = srcs[0].res
        w, s_, e, n = bounds
        margin = (w - res[0], s_ - res[1], e + res[0], n + res[1])
        nodata = srcs[0].nodata
        arr, transform = rasterio.merge.merge(
            srcs, bounds=margin, dtype="float32", nodata=nodata, masked=True
        )
    finally:
        for s in srcs:
            s.close()
    values = np.ma.filled(arr[0].astype(np.float32), np.nan)
    return Grid(values, transform)


def read_geoid(path: Path) -> Grid:
    """A global undulation grid (metres), such as :data:`EGM2008_FILE`."""
    with rasterio.open(path) as src:
        _check_geographic(src.crs, path.name)
        values = src.read(1, out_dtype="float32", masked=True).filled(np.nan)
        transform = src.transform
    span = transform.a * values.shape[1]
    # Pixel-is-point global grids can carry one duplicated column at +180.
    wrap = abs(span - 360.0) < 1e-6 or abs(span - 360.0 - transform.a) < 1e-6
    if wrap and abs(span - 360.0) >= 1e-6:
        values = values[:, :-1]
    return Grid(values, transform, wrap_lon=wrap)


@dataclass(frozen=True, slots=True)
class HeightService:
    """Ellipsoidal terrain heights over one area.

    Build it with :meth:`from_dem`; query with :meth:`heights`.
    """

    grid: Grid

    @classmethod
    def from_dem(cls, dem: Grid, geoid: Grid | None) -> HeightService:
        """``dem`` heights above the geoid plus ``geoid`` undulations at each DEM post.

        Pass ``geoid=None`` only for a DEM that is already ellipsoidal.
        """
        if geoid is None:
            return cls(dem)
        rows, cols = dem.values.shape
        t = dem.transform
        lon = t.c + (np.arange(cols) + 0.5) * t.a
        lat = t.f + (np.arange(rows) + 0.5) * t.e
        n = geoid.sample(lon[np.newaxis, :], lat[:, np.newaxis]).astype(np.float32)
        return cls(Grid(dem.values + n, t))

    @classmethod
    def from_files(
        cls,
        dem_tiles: Sequence[Path],
        geoid: Path | None,
        bounds: tuple[float, float, float, float],
    ) -> HeightService:
        """Merge DEM tiles over ``bounds`` and convert them with the geoid file."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            dem = read_grid(dem_tiles, bounds)
            g = read_geoid(geoid) if geoid else None
        return cls.from_dem(dem, g)

    def heights(self, lon: ArrayLike, lat: ArrayLike) -> F64:
        """Metres above the WGS 84 ellipsoid at (lon, lat) in degrees."""
        return self.grid.sample(lon, lat)
