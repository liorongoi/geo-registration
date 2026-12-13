"""Tie points between overlapping images, for the joint adjustment of a block.

Both images are orthorectified with their vendor RPCs onto one ground grid over their
overlap (north-up, in the UTM zone of the overlap, at the coarser image's resolution),
harmonised and matched tile by tile with the job's matcher route, as an image is matched
to the orthophoto. Each match is a ground point seen in both images: its pixel in each
image, and a starting ground position halfway between where the two vendor RPCs put it.
:func:`block_ties` gathers the pairs' matches into the joint solve's :class:`Ties`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import rasterio.warp
from rasterio.crs import CRS
from rasterio.io import DatasetReader
from rasterio.windows import Window

from georeg.geometry._kernels import F32, F64
from georeg.geometry.block import I64, NO_TIES, Ties
from georeg.geometry.height import HeightService
from georeg.geometry.ortho import WGS84, Band, OrthoResult, TargetGrid, orthorectify
from georeg.geometry.ortho_export import ortho_grid
from georeg.geometry.rpc import RpcModel, gsd_m
from georeg.matching.route import JobRoute
from georeg.pipeline import MIN_VALID_SHARE, RegisterParams, match_tiles, sample_at

#: A pair is matched only if its overlap is at least this many pixels each way.
MIN_OVERLAP_PX = 64

_DEFAULTS = RegisterParams()


@dataclass(frozen=True, slots=True)
class PairImage:
    """One image of a pair: its pixels, its vendor RPC and the band to match."""

    src: DatasetReader
    model: RpcModel
    band: Band = 1

    @property
    def size(self) -> tuple[int, int]:
        return self.src.height, self.src.width


@dataclass(frozen=True, slots=True)
class PairTies:
    """Matches between images a and b: each a ground point (starting position ``lon``,
    ``lat``, ``height`` from the height model) at (``line_a``, ``samp_a``) in a and
    (``line_b``, ``samp_b``) in b, with the matcher's ``score``."""

    lon: F64
    lat: F64
    height: F64
    line_a: F64
    samp_a: F64
    line_b: F64
    samp_b: F64
    score: F64

    @property
    def count(self) -> int:
        return int(self.lon.size)

    def subset(self, keep: np.ndarray) -> PairTies:
        return PairTies(*(getattr(self, f.name)[keep] for f in fields(self)))

    @classmethod
    def empty(cls) -> PairTies:
        return cls(*(np.zeros(0) for _ in fields(cls)))


def utm_crs(lon: float, lat: float) -> CRS:
    """The WGS 84 UTM zone CRS at (``lon``, ``lat``): the regular 6-degree zones, without
    the Norway and Svalbard exceptions (the grid is only for matching, never delivered)."""
    zone = int((lon + 180.0) // 6.0) % 60 + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def overlap_grid(a: TargetGrid, b: TargetGrid) -> TargetGrid | None:
    """The part of ``a`` that ``b`` also covers, in ``a``'s pixels (whole pixels of ``a``
    inside ``b``'s bounds), or None when it is under :data:`MIN_OVERLAP_PX` either way. The
    grids must be north-up in one CRS; their pixel sizes may differ."""
    if a.crs != b.crs:
        raise ValueError("the grids must share their CRS")
    ta, tb = a.transform, b.transform
    # a's pixel columns and rows that lie inside b (b's edges in a's pixel coordinates).
    c0 = max(math.ceil((tb.c - ta.c) / ta.a - 1e-9), 0)
    c1 = min(math.floor((tb.c + b.width * tb.a - ta.c) / ta.a + 1e-9), a.width)
    r0 = max(math.ceil((tb.f - ta.f) / ta.e - 1e-9), 0)
    r1 = min(math.floor((tb.f + b.height * tb.e - ta.f) / ta.e + 1e-9), a.height)
    if min(c1 - c0, r1 - r0) < MIN_OVERLAP_PX:
        return None
    return a.window(Window(c0, r0, c1 - c0, r1 - r0))


def pair_grid(a: PairImage, b: PairImage, heights: HeightService) -> TargetGrid | None:
    """The ground grid over the overlap of ``a`` and ``b`` (``heights`` covering both), at
    the coarser image's resolution in the overlap's UTM zone; None if they barely overlap."""
    ma, mb = a.model, b.model
    if (abs(ma.lon_off - mb.lon_off) > ma.lon_scale + mb.lon_scale
            or abs(ma.lat_off - mb.lat_off) > ma.lat_scale + mb.lat_scale):  # fmt: skip
        return None  # their RPCs' ground boxes are apart: no need to trace the footprints
    lon = (a.model.lon_off + b.model.lon_off) / 2
    lat = (a.model.lat_off + b.model.lat_off) / 2
    crs = utm_crs(lon, lat)
    h = float(heights.heights([lon], [lat])[0])
    h = h if math.isfinite(h) else a.model.height_off
    pixel_m = max(gsd_m(a.model, h), gsd_m(b.model, h))
    ga, gb = (ortho_grid(im.model, heights, im.size, crs, pixel_m)[0] for im in (a, b))
    return overlap_grid(ga, gb)


def match_pair(  # noqa: PLR0917 (the pair and what matching it needs)
    a: PairImage,
    b: PairImage,
    heights: HeightService,
    grid: TargetGrid,
    route: JobRoute,
    params: RegisterParams = _DEFAULTS,
) -> PairTies:
    """Tie points between ``a`` and ``b`` over ``grid`` (see :func:`pair_grid`); a match
    where the height model has no height (a void, or off its edge) is left out."""

    def other(tile: TargetGrid) -> tuple[F32, F32, OrthoResult] | None:
        ob = orthorectify(b.src, b.model, heights, tile, nodata=params.nodata, band=b.band)
        if ob.valid.mean() < MIN_VALID_SHARE:
            return None
        return ob.values, ob.valid.astype(np.float32), ob

    parts: list[tuple[F64, ...]] = []
    for m in match_tiles(a.src, a.model, heights, grid, route, params, other, a.band):
        (xa, ya), (xb, yb) = m.eo_xy.T, m.ref_xy.T
        tt = m.tile.transform
        # Halfway between the two vendor positions: the joint solve moves it from there.
        mx = tt.c + ((xa + xb) / 2 + 0.5) * tt.a
        my = tt.f + ((ya + yb) / 2 + 0.5) * tt.e
        la, sa = sample_at(m.eo.line, xa, ya), sample_at(m.eo.samp, xa, ya)
        lb, sb = sample_at(m.ref.line, xb, yb), sample_at(m.ref.samp, xb, yb)
        parts.append((mx, my, la, sa, lb, sb, m.score))
    if not parts:
        return PairTies.empty()
    mx, my, la, sa, lb, sb, score = (np.concatenate(p) for p in zip(*parts, strict=True))
    lon, lat = (np.asarray(v) for v in rasterio.warp.transform(grid.crs, WGS84, mx, my))
    ties = PairTies(lon, lat, heights.heights(lon, lat), la, sa, lb, sb, score)
    keep = np.logical_and.reduce([np.isfinite(getattr(ties, f.name)) for f in fields(ties)])
    return ties if keep.all() else ties.subset(keep)


def block_ties(pairs: Sequence[tuple[int, int, PairTies]], height_sigma_m: float) -> Ties:
    """The joint solve's tie points from each pair (image a, image b, its matches): every
    match is a ground point seen in its two images, its height held to ``height_sigma_m``
    (the height model's one-sigma error). A feature matched in several pairs is a point of
    each pair, not one point seen in every image."""
    if not (math.isfinite(height_sigma_m) and height_sigma_m > 0):
        raise ValueError(f"height_sigma_m must be a positive number, got {height_sigma_m}")
    if bad := [(i, j) for i, j, _ in pairs if i == j or min(i, j) < 0]:
        raise ValueError(f"pairs must name two different images (indices from 0), got {bad}")
    image: list[I64] = []
    point: list[I64] = []
    cols: list[list[F64]] = [[] for _ in range(6)]  # line, samp, weight, lon, lat, height
    n = 0
    for i, j, p in pairs:
        k = p.count
        image.append(np.repeat(np.array([i, j], np.int64), k))
        point.append(np.tile(np.arange(n, n + k), 2))
        for col, v in zip(cols, ((p.line_a, p.line_b), (p.samp_a, p.samp_b),
                                 (p.score, p.score), (p.lon,), (p.lat,), (p.height,)),
                          strict=True):  # fmt: skip
            col.extend(v)
        n += k
    if n == 0:
        return NO_TIES
    cat = np.concatenate
    line, samp, weight, lon, lat, height = (cat(c) for c in cols)
    return Ties(cat(point), cat(image), line, samp, weight, lon, lat, height,
                np.full(n, height_sigma_m))  # fmt: skip
