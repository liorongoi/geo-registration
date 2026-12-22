"""Point transforms through an image's RPC: image to ground and ground to image
(SRS 11.2, FR-XFM-001 to FR-XFM-008).

The MCP tools in :mod:`georeg.coordinator.mcp_server` call :func:`image_to_ground` and
:func:`ground_to_image` with a :class:`Camera`, the RPC chosen for the call. Heights are
the caller's, in the vertical datum the caller names (FR-XFM-006); without one, a ray is
intersected with the terrain from the height share (FR-XFM-003, :class:`HeightShare`).
A height the share gives is always in the datum the caller named for the output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from georeg.connectors.height import (
    FolderIndex,
    HeightConfig,
    HeightFolder,
    HeightPlan,
    index_path,
    load_index,
    plan_heights,
)
from georeg.geometry.height import NO_SOURCE, Bounds, HeightService, read_geoid
from georeg.geometry.rpc import RpcModel
from georeg.jobs.storage import StorageRoots

F64 = NDArray[np.float64]

#: The most points one call takes (FR-XFM-008; the geometry.points_on_terrain benchmark).
MAX_POINTS: Final = 10_000
#: The largest area, in degrees on a side, whose heights one call reads.
MAX_SPAN_DEG: Final = 2.0
#: Terrain intersection: stop when no height moves more than this, metres.
HEIGHT_TOL_M: Final = 0.01
MAX_RAY_STEPS: Final = 30
#: Margin around the points' area for the height and geoid reads, degrees.
_PAD_DEG: Final = 0.005


class TransformError(ValueError):
    """A call that cannot be answered, in words the caller can act on."""


class NoHeightsError(TransformError):
    """The height share has nothing at all over the area, or there is no share."""


@dataclass(frozen=True, slots=True)
class Camera:
    """The RPC a call uses, and the pixel frame the caller's positions are in.

    ``offset`` is (line, sample) of the RPC's pixel (0, 0) in the image: an area's clip
    has its own RPC, and callers always give and get the whole image's positions.
    ``size`` is the image's (lines, samples).
    """

    model: RpcModel
    size: tuple[int, int]
    offset: tuple[float, float] = (0.0, 0.0)


class HeightShare:
    """The terrain heights (the share's folders, in the config's order) and the geoid
    grids, as an admin set them for ``georeg height``. Without a config, only heights the
    caller gives, above the ellipsoid, can be used."""

    def __init__(
        self, config: HeightConfig | None, roots: StorageRoots, cache: Path | None
    ) -> None:
        if config is not None and cache is None:
            raise ValueError("a height config needs the folder its indexes are kept in")
        self.config = config
        self.roots = roots
        self.cache = cache
        #: Each folder's index, with the index file's mtime: read again once it changes.
        self._indexes: dict[str, tuple[int, FolderIndex | None]] = {}

    @property
    def datums(self) -> tuple[str, ...]:
        """The vertical datums a caller may name."""
        return ("ellipsoid", *sorted(() if self.config is None else self.config.geoids))

    @property
    def terrain(self) -> bool:
        return self.config is not None

    def check_datum(self, datum: str) -> None:
        if datum not in self.datums:
            raise TransformError(f"vertical datum {datum!r} is not one of {', '.join(self.datums)}")

    def undulation(self, datum: str, lon: F64, lat: F64) -> F64:
        """Metres from the ellipsoid up to ``datum`` at each point (0 for the ellipsoid)."""
        self.check_datum(datum)
        if datum == "ellipsoid" or lon.size == 0 or self.config is None:
            return np.zeros(lon.shape)
        grid = read_geoid(self.roots.resolve(self.config.geoids[datum]),  # type: ignore[index]
                          _bounds(lon, lat))  # fmt: skip
        n = grid.sample(lon, lat)
        if np.isnan(n).any():
            raise TransformError(f"the {datum} geoid grid does not cover every point")
        return n

    def service(self, bounds: Bounds) -> HeightService:
        """Ellipsoidal heights over ``bounds``; TransformError when the share does not
        cover all of it."""
        plan = self._plan(bounds, "give a height for each point")
        if not plan.sources:
            raise TransformError("the height share has no tiles where the points are")
        return HeightService.from_sources(plan.height_sources(self.roots), bounds)

    def mission_dem(self, bounds: Bounds) -> tuple[tuple[str, ...], str | None]:
        """A mission's DEM tiles over ``bounds`` (stored paths, in the config's order) and
        their geoid (None: above the ellipsoid); TransformError, in words a user can act
        on, when the share does not cover all of it on one datum."""
        plan = self._plan(bounds, "name the DEM tiles")
        if not plan.sources:
            raise NoHeightsError("the height share has no tiles over the images: name the DEM "
                                 "tiles")  # fmt: skip
        if not plan.complete:
            raise TransformError(f"the height share covers {plan.covered:.0%} of the images' "
                                 "area: name the DEM tiles")  # fmt: skip
        datums = {s.datum for s in plan.sources}
        if len(datums) > 1:
            raise TransformError(f"the height share covers the images' area with heights on "
                                 f"several datums ({', '.join(sorted(datums))}): name the "
                                 "DEM tiles")  # fmt: skip
        return tuple(t for s in plan.sources for t in s.tiles), plan.sources[0].geoid

    def _plan(self, bounds: Bounds, without: str) -> HeightPlan:
        """The share's plan over ``bounds``; TransformError starting ``without`` when no
        share is set up."""
        if self.config is None or self.cache is None:
            raise NoHeightsError(f"{without}: no height share is set up")
        indexes = {f.name: i for f in self.config.folders
                   if (i := self._index(self.cache, f)) is not None}  # fmt: skip
        try:
            return plan_heights(self.config, indexes, bounds)
        except ValueError as exc:
            raise TransformError(str(exc)) from None

    def _index(self, cache: Path, folder: HeightFolder) -> FolderIndex | None:
        """``folder``'s index, parsed again only when ``georeg height index`` rewrote it."""
        try:
            stamp = index_path(cache, folder).stat().st_mtime_ns
        except FileNotFoundError:
            return None
        kept = self._indexes.get(folder.name)
        if kept is not None and kept[0] == stamp:
            return kept[1]
        index = load_index(cache, folder)
        self._indexes[folder.name] = (stamp, index)
        return index


def _bounds(lon: F64, lat: F64) -> Bounds:
    w, e = float(np.nanmin(lon)) - _PAD_DEG, float(np.nanmax(lon)) + _PAD_DEG
    s, n = float(np.nanmin(lat)) - _PAD_DEG, float(np.nanmax(lat)) + _PAD_DEG
    if e - w > MAX_SPAN_DEG or n - s > MAX_SPAN_DEG:
        raise TransformError(
            f"the points span more than {MAX_SPAN_DEG} degrees: send them in smaller groups"
        )
    return max(w, -180.0), max(s, -90.0), min(e, 180.0), min(n, 90.0)


def _source_names(service: HeightService, lon: F64, lat: F64) -> list[str | None]:
    """The height source of the post nearest each point (None where none had data)."""
    if service.source is None:
        return [None] * lon.size
    t, (rows, cols) = service.grid.transform, service.source.shape
    col = np.floor((lon - t.c) / t.a).astype(np.int64)
    row = np.floor((lat - t.f) / t.e).astype(np.int64)
    inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    idx = np.full(lon.shape, NO_SOURCE, np.int64)
    idx[inside] = service.source[row[inside], col[inside]]
    return [None if i == NO_SOURCE else service.sources[i] for i in idx.tolist()]


@dataclass(frozen=True, slots=True)
class GroundPoints:
    """The answer of :func:`image_to_ground`: per point, NaN where a ray found no ground."""

    lon: F64
    lat: F64
    height: F64  # in the caller's datum
    source: list[str | None]  # "request", or the height source the terrain came from
    converged: NDArray[np.bool_]


def _check(*arrays: F64) -> int:
    n = arrays[0].size
    if not 1 <= n <= MAX_POINTS:
        raise TransformError(f"give 1 to {MAX_POINTS} points, not {n}")
    if any(not np.isfinite(a).all() for a in arrays):
        raise TransformError("every coordinate must be a finite number")
    return n


def image_to_ground(
    camera: Camera,
    line: F64,
    sample: F64,
    height: F64 | None,
    *,
    datum: str,
    share: HeightShare,
) -> GroundPoints:
    """Each image position's longitude and latitude (WGS 84) at ``height`` (in
    ``datum``), or where its ray meets the terrain when ``height`` is None."""
    n = _check(line, sample) if height is None else _check(line, sample, height)
    share.check_datum(datum)
    m = camera.model
    li, sa = line - camera.offset[0], sample - camera.offset[1]
    if height is not None:
        # The datum's undulation moves the point a little; two passes are well under 1 mm.
        h = np.asarray(height, np.float64).copy()
        g = m.image_to_ground(li, sa, h)
        ok = g.converged
        if datum != "ellipsoid" and ok.any():
            h[ok] = height[ok] + share.undulation(datum, g.lon[ok], g.lat[ok])
            g = m.image_to_ground(li, sa, h)
            # A point the first pass missed has no undulation in its height: no answer.
            ok = ok & g.converged
        nan = np.full(n, np.nan)
        return GroundPoints(np.where(ok, g.lon, nan), np.where(ok, g.lat, nan),
                            np.where(ok, height, nan), ["request"] * n, ok)  # fmt: skip
    # The terrain: the area the rays cross between the model's lowest and highest heights.
    lo, hi = m.height_off - m.height_scale, m.height_off + m.height_scale
    ends = [m.image_to_ground(li, sa, np.full(n, z)) for z in (lo, hi)]
    ok = ends[0].converged & ends[1].converged
    if not ok.any():
        raise TransformError("no position projects to the ground through this RPC")
    lons = np.concatenate([e.lon[ok] for e in ends])
    lats = np.concatenate([e.lat[ok] for e in ends])
    service = share.service(_bounds(lons, lats))
    h = np.full(n, m.height_off)
    for _ in range(MAX_RAY_STEPS):
        g = m.image_to_ground(li, sa, h)
        ground = service.heights(g.lon, g.lat)
        valid = g.converged & ~np.isnan(ground)
        done = valid & (np.abs(ground - h) <= HEIGHT_TOL_M)
        if (done == valid).all():  # no point left that can still move
            break
        h = np.where(valid, ground, h)
    nan = np.full(n, np.nan)
    lon, lat = np.where(done, g.lon, nan), np.where(done, g.lat, nan)
    out_h = np.where(done, h, nan)
    if datum != "ellipsoid" and done.any():
        out_h[done] -= share.undulation(datum, lon[done], lat[done])
    names = _source_names(service, np.where(done, lon, 0.0), np.where(done, lat, 0.0))
    return GroundPoints(lon, lat, out_h, [s if d else None for s, d in zip(names, done.tolist(),
                        strict=True)], done)  # fmt: skip


@dataclass(frozen=True, slots=True)
class ImagePoints:
    """The answer of :func:`ground_to_image`."""

    line: F64
    sample: F64
    height: F64  # in the caller's datum
    source: list[str | None]
    inside: NDArray[np.bool_]


def ground_to_image(
    camera: Camera,
    lon: F64,
    lat: F64,
    height: F64 | None,
    *,
    datum: str,
    share: HeightShare,
) -> ImagePoints:
    """Each ground point's image position, and whether it falls on the image. ``height``
    in ``datum``; from the terrain when None."""
    n = _check(lon, lat) if height is None else _check(lon, lat, height)
    if (np.abs(lat) > 90).any() or (np.abs(lon) > 180).any():
        raise TransformError("latitude must be within +-90 and longitude within +-180")
    share.check_datum(datum)
    if height is None:
        service = share.service(_bounds(lon, lat))
        h_ell = service.heights(lon, lat)
        names = _source_names(service, lon, lat)
        h_out = h_ell - share.undulation(datum, lon, lat)
    else:
        h_ell = height + share.undulation(datum, lon, lat)
        names, h_out = ["request"] * n, np.asarray(height, np.float64)
    li, sa = camera.model.ground_to_image(lon, lat, h_ell)
    li, sa = li + camera.offset[0], sa + camera.offset[1]
    lines, samples = camera.size
    with np.errstate(invalid="ignore"):
        inside = (li >= -0.5) & (li <= lines - 0.5) & (sa >= -0.5) & (sa <= samples - 0.5)
    return ImagePoints(li, sa, h_out, [s if not math.isnan(h) else None
                                       for s, h in zip(names, h_ell.tolist(), strict=True)],
                       inside)  # fmt: skip


__all__ = [
    "F64",
    "MAX_POINTS",
    "Camera",
    "GroundPoints",
    "HeightShare",
    "ImagePoints",
    "NoHeightsError",
    "TransformError",
    "ground_to_image",
    "image_to_ground",
]  # fmt: skip
