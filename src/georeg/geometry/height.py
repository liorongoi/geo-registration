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
at pixel centres. A point outside the grid, or next to a nodata post, gets NaN. A grid
never wraps: a window of a global geoid grid that crosses the antimeridian is read with
its longitudes continuing past 180 instead.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from contextlib import ExitStack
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
from rasterio.windows import Window

from georeg.geometry._kernels import F32, F64, JIT, JIT_INLINE, flatten_broadcast
from georeg.parsers.raster import open_raster

U8 = NDArray[np.uint8]

#: Tolerance, in pixels, for points on the outermost posts (rounding in the transform must
#: not turn the last post into NaN).
_EDGE_PX: Final = 1e-6


@JIT_INLINE
def _at(  # noqa: PLR0917 (Numba kernels take positional arguments)
    g: F32, x0: float, y0: float, dx: float, dy: float, lon: float, lat: float
) -> float:
    """Bilinear value of grid ``g`` at (lon, lat), or NaN outside it."""
    rows, cols = g.shape
    fx = (lon - x0) / dx - 0.5  # fractional pixel-centre coordinates
    fy = (lat - y0) / dy - 0.5
    # Written so NaN coordinates fail the test too.
    if not (-_EDGE_PX <= fx <= cols - 1 + _EDGE_PX and -_EDGE_PX <= fy <= rows - 1 + _EDGE_PX):
        return math.nan
    fx = min(max(fx, 0.0), cols - 1.0)
    fy = min(max(fy, 0.0), rows - 1.0)
    # The last row/column interpolates from the one before it, with weight 1 on itself.
    r = min(int(fy), max(rows - 2, 0))
    c = min(int(fx), max(cols - 2, 0))
    r1 = min(r + 1, rows - 1)
    c1 = min(c + 1, cols - 1)
    tx = fx - c
    ty = fy - r
    top = g[r, c] * (1.0 - tx) + g[r, c1] * tx
    bottom = g[r1, c] * (1.0 - tx) + g[r1, c1] * tx
    return float(top * (1.0 - ty) + bottom * ty)


def _sample_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    g: F32, x0: float, y0: float, dx: float, dy: float, lon: F64, lat: F64, out: F64
) -> None:
    for i in numba.prange(lon.shape[0]):
        out[i] = _at(g, x0, y0, dx, dy, lon[i], lat[i])


def _add_geoid_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    dem: F32, lon: F64, lat: F64, geoid: F32, x0: float, y0: float, dx: float, dy: float,
    out: F32,
) -> int:  # fmt: skip
    """``out = dem + N`` at every DEM post; returns the posts with data but no geoid."""
    gaps = 0
    for r in numba.prange(dem.shape[0]):
        for c in range(dem.shape[1]):
            n = _at(geoid, x0, y0, dx, dy, lon[c], lat[r])
            out[r, c] = dem[r, c] + n
            if math.isnan(n) and not math.isnan(dem[r, c]):
                gaps += 1
    return gaps


def _fill_kernel(  # noqa: PLR0917 (Numba kernels take positional arguments)
    out: F32, source: U8, index: int, lon: F64, lat: F64, g: F32, x0: float, y0: float,
    dx: float, dy: float,
) -> None:  # fmt: skip
    """Posts of ``out`` with no value take grid ``g``'s value there, if it has one."""
    for r in numba.prange(out.shape[0]):
        for c in range(out.shape[1]):
            if math.isnan(out[r, c]):
                v = _at(g, x0, y0, dx, dy, lon[c], lat[r])
                if not math.isnan(v):
                    out[r, c] = v
                    source[r, c] = index


_sample = cast(Callable[..., None], JIT(_sample_kernel))
_fill = cast(Callable[..., None], JIT(_fill_kernel))
_add_geoid = cast(Callable[..., int], JIT(_add_geoid_kernel))


#: Metres per degree of latitude (mean); a degree of longitude is this times cos(lat).
M_PER_DEG: Final = 111_320.0


@dataclass(frozen=True, slots=True, eq=False)
class Grid:
    """A north-up geographic grid (degrees) of float32 values; NaN marks no data."""

    values: F32 = field(repr=False)
    transform: Affine

    def __post_init__(self) -> None:
        t = self.transform
        if self.values.ndim != 2 or self.values.dtype != np.float32:
            raise ValueError("grid values must be a 2-D float32 array")
        if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
            raise ValueError("grid must be north-up with no rotation")
        # A read-only view: callers' own arrays stay writable.
        view = np.ascontiguousarray(self.values).view()
        view.flags.writeable = False
        object.__setattr__(self, "values", view)

    def centres(self) -> tuple[F64, F64]:
        """Longitudes of the post columns and latitudes of the post rows."""
        t = self.transform
        rows, cols = self.values.shape
        return t.c + (np.arange(cols) + 0.5) * t.a, t.f + (np.arange(rows) + 0.5) * t.e

    def steep_share(self, grade: float) -> float:
        """Share of the posts with data whose slope (rise over run) is past ``grade``; 0
        for a grid under 2 x 2 posts or with no data."""
        if min(self.values.shape) < 2:
            return 0.0
        t = self.transform
        lat = t.f + (np.arange(self.values.shape[0]) + 0.5) * t.e
        gy, gx = cast("list[F32]", np.gradient(self.values))  # per post; NaN by no data
        gy /= np.float32(abs(t.e) * M_PER_DEG)
        gx /= (t.a * M_PER_DEG * np.cos(np.radians(lat))).astype(np.float32)[:, None]
        np.multiply(gx, gx, out=gx)  # squared slope, in place: no full-size temporaries
        gx += np.multiply(gy, gy, out=gy)
        n = gx.size - int(np.count_nonzero(np.isnan(gx)))
        return int(np.count_nonzero(gx > grade * grade)) / n if n else 0.0

    def sample(self, lon: ArrayLike, lat: ArrayLike) -> F64:
        """Bilinear values at (lon, lat) in degrees; inputs broadcast together."""
        shape, (x, y) = flatten_broadcast(lon, lat)
        out = np.empty(x.shape[0])
        t = self.transform
        with np.errstate(all="ignore"):  # matches the compiled kernel when JIT is off
            _sample(self.values, t.c, t.f, t.a, t.e, x, y, out)
        return out.reshape(shape)


def check_geographic(crs: CRS | None, name: str) -> None:
    if crs is None or not crs.is_geographic:
        raise ValueError(f"{name}: expected geographic WGS 84 coordinates, got {crs}")


Bounds = tuple[float, float, float, float]


def _pixel_span(t: Affine, bounds: Bounds, pad: int) -> tuple[int, int, int, int]:
    """Columns [c0, c1) and rows [r0, r1) of ``t``'s pixels covering ``bounds`` + ``pad``.

    Not clipped to any raster, so the span can run past a grid's edges.
    """
    w, s, e, n = bounds
    c0 = math.floor((w - t.c) / t.a) - pad
    c1 = math.ceil((e - t.c) / t.a) + pad
    r0 = math.floor((n - t.f) / t.e) - pad
    r1 = math.ceil((s - t.f) / t.e) + pad
    return c0, c1, r0, r1


def read_grid(paths: Sequence[Path], bounds: Bounds) -> Grid:
    """Merge the rasters in ``paths`` over ``bounds`` (W, S, E, N degrees) into a grid.

    One pixel of margin is added on each side so points on the edge can be interpolated.
    The merged grid keeps the first raster's pixel grid (its edges are snapped outwards to
    that raster's pixel edges), so no post is resampled.
    """
    if not paths:
        raise ValueError("no rasters given")
    with ExitStack() as stack:
        srcs = [stack.enter_context(open_raster(p)) for p in paths]
        for p, s in zip(paths, srcs, strict=True):
            check_geographic(s.crs, p.name)
        t0 = srcs[0].transform
        c0, c1, r0, r1 = _pixel_span(t0, bounds, pad=1)
        (w, n), (e, s_) = t0 @ (c0, r0), t0 @ (c1, r1)
        # GLO-30 tiles carry no nodata tag. Given nodata=None, merge treats 0 as nodata,
        # which would void every sea-level post; NaN marks only the uncovered area.
        nodata = np.nan if srcs[0].nodata is None else srcs[0].nodata
        arr, transform = rasterio.merge.merge(
            srcs, bounds=(w, s_, e, n), dtype="float32", nodata=nodata, masked=True
        )
    return Grid(arr[0].filled(np.nan), transform)


def read_geoid(path: Path, bounds: Bounds) -> Grid:
    """The undulation grid (metres) over ``bounds`` plus two pixels of margin.

    A global grid (360 degrees wide, optionally with a repeated column at +180) is read
    across the antimeridian as one window whose longitudes continue past 180.
    """
    with open_raster(path) as src:
        check_geographic(src.crs, path.name)
        t = src.transform
        cols = round(360.0 / t.a)
        is_global = src.width in (cols, cols + 1) and abs(cols * t.a - 360.0) < 1e-6
        c0, c1, r0, r1 = _pixel_span(t, bounds, pad=2)
        r0, r1 = max(r0, 0), min(r1, src.height)
        if is_global:
            band = src.read(1, window=Window(0, r0, cols, r1 - r0), out_dtype="float32",
                            masked=True)  # fmt: skip
            values = np.take(band.filled(np.nan), np.arange(c0, c1), axis=1, mode="wrap")
        else:
            c0, c1 = max(c0, 0), min(c1, src.width)
            window = Window(c0, r0, c1 - c0, r1 - r0)
            values = src.read(1, window=window, out_dtype="float32", masked=True).filled(np.nan)
    return Grid(values, t @ Affine.translation(c0, r0))


def _post_area(tiles: Sequence[Path]) -> float:
    """Square degrees per post of the grid :func:`read_grid` makes from ``tiles`` (the
    first tile's), from its header alone."""
    if not tiles:
        raise ValueError("no rasters given")
    with open_raster(tiles[0]) as src:
        return float(abs(src.transform.a * src.transform.e))


#: :attr:`HeightService.source` value for a post no source covers.
NO_SOURCE: Final = 255


@dataclass(frozen=True, slots=True)
class HeightSource:
    """One height source: its tiles, and the geoid its heights are above (None for a
    source whose heights are already ellipsoidal)."""

    name: str
    tiles: tuple[Path, ...]
    geoid: Path | None


@dataclass(frozen=True, slots=True)
class HeightService:
    """Ellipsoidal terrain heights over one area.

    Build it with :meth:`from_dem`, :meth:`from_files` or :meth:`from_sources`; query with
    :meth:`heights`. A service built from several sources keeps, per post, the index of
    the source it came from (:attr:`source`, :data:`NO_SOURCE` where none has data).
    """

    grid: Grid
    source: U8 | None = field(default=None, repr=False, compare=False)
    sources: tuple[str, ...] = ()

    @classmethod
    def from_dem(cls, dem: Grid, geoid: Grid | None) -> HeightService:
        """``dem`` heights above the geoid plus ``geoid`` undulations at each DEM post.

        Pass ``geoid=None`` only for a DEM that is already ellipsoidal. A geoid that does
        not cover every DEM post with data is a configuration error (``ValueError``).
        """
        if geoid is None:
            return cls(dem)
        lon, lat = dem.centres()
        out = np.empty_like(dem.values)
        g = geoid.transform
        with np.errstate(all="ignore"):
            gaps = _add_geoid(dem.values, lon, lat, geoid.values, g.c, g.f, g.a, g.e, out)
        if gaps:
            raise ValueError(f"geoid does not cover the DEM: {gaps} posts have no undulation")
        return cls(Grid(out, dem.transform))

    @classmethod
    def from_files(
        cls, dem_tiles: Sequence[Path], geoid: Path | None, bounds: Bounds
    ) -> HeightService:
        """Merge DEM tiles over ``bounds`` and convert them with the geoid file."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            dem = read_grid(dem_tiles, bounds)
            g = read_geoid(geoid, bounds) if geoid else None
        return cls.from_dem(dem, g)

    @classmethod
    def from_sources(cls, sources: Sequence[HeightSource], bounds: Bounds) -> HeightService:
        """Heights from ``sources`` in priority order, each converted with its own geoid.

        The result is on the pixel grid of the finest source (the first of equals). Each
        post takes the first source with data there; a coarser source is interpolated at
        the post, after its own geoid conversion, so sources above different geoids mix
        without a step at their seams. ``ValueError`` when ``sources`` is empty or two
        share a name.
        """
        if not sources or len(sources) > NO_SOURCE:
            raise ValueError(f"give 1 to {NO_SOURCE} height sources, not {len(sources)}")
        names = tuple(s.name for s in sources)
        if len(set(names)) != len(names):
            raise ValueError(f"height source names repeat: {', '.join(names)}")
        # The finest source sets the grid; a source is read only while posts lack data.
        base = min(range(len(sources)), key=lambda i: _post_area(sources[i].tiles))
        target = cls.from_files(sources[base].tiles, sources[base].geoid, bounds).grid
        lon, lat = target.centres()
        if base == 0:  # the usual case: the first source's posts, as they are
            out = target.values.copy()
            source = np.where(np.isnan(out), np.uint8(NO_SOURCE), np.uint8(0))
        else:
            out = np.full(target.values.shape, np.nan, np.float32)
            source = np.full(target.values.shape, NO_SOURCE, np.uint8)
        for i, src in enumerate(sources):
            if i == 0 == base or not np.isnan(out).any():
                continue
            if i == base:  # the same posts: copied, never interpolated
                take = np.isnan(out) & ~np.isnan(target.values)
                out[take] = target.values[take]
                source[take] = i
                continue
            g = cls.from_files(src.tiles, src.geoid, bounds).grid
            t = g.transform
            with np.errstate(all="ignore"):
                _fill(out, source, i, lon, lat, g.values, t.c, t.f, t.a, t.e)
        source.flags.writeable = False
        return cls(Grid(out, target.transform), source, names)

    def heights(self, lon: ArrayLike, lat: ArrayLike) -> F64:
        """Metres above the WGS 84 ellipsoid at (lon, lat) in degrees."""
        return self.grid.sample(lon, lat)
