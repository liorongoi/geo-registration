"""Register one image against the orthophoto: the Phase 1 chain end to end.

1. **Footprint.** The image corners, projected at the scene's mean height, give the
   window of the orthophoto grid to work on.
2. **Tiles.** For each tile of that window: orthorectify the image onto it, weight both
   rasters by no-data, harmonise them and match them on the job's route.
3. **Tie points.** Each match gives a ground point (from the orthophoto position and the
   height service) and where the image shows it (from the ortho's image coordinates).
   Points within ``buffer_m`` of a check block are dropped before the fit.
4. **Bias.** Affine RPC bias by robust least squares; shift-only when the points cannot
   fix the affine terms.
5. **Verify and grade.** The verifier measures the corrected RPC on the held-out blocks
   with a matcher family the run did not use, and the grader turns everything into A-F.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import itertools
import logging
import math
import os
import queue
import re
import threading
import warnings
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Final

import numpy as np
import rasterio
import rasterio.warp
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import DatasetReader
from rasterio.windows import Window, from_bounds

from georeg.aoi import Aoi, AoiRaster, RpcScope
from georeg.compute.device import ComputeDevice, select_device
from georeg.gcp import Gcps, check_gcps, report_gcps
from georeg.geometry._kernels import F32, F64
from georeg.geometry.bias import (
    OUTLIER_THRESHOLDS,
    AdjustedRpc,
    BiasFit,
    BiasOrder,
    FoldedRpc,
    RpcBias,
    fit_bias,
    fold_bias,
)
from georeg.geometry.height import HeightService
from georeg.geometry.ortho import (
    WGS84,
    Band,
    OrthoResult,
    TargetGrid,
    orthorectify,
    read_reference,
)
from georeg.geometry.rpc import RpcModel, corners_to_ground, gsd_m
from georeg.matching.route import (
    MATCHERS,
    ROMA,
    JobRoute,
    Route,
    choose_route,
    fallback_route,
)
from georeg.parsers.metadata import SensorMetadata, image_band, read_metadata
from georeg.parsers.rpc import open_image, read_rpc, read_rpc_text
from georeg.preprocess.masks import nodata_weight
from georeg.preprocess.radiometry import harmonise
from georeg.qa.grade import NOT_CHECKED, Grade, GradeInputs, GradeParams, GradeResult, grade
from georeg.qa.metrics import (
    CE90_PER_SIGMA,
    check_error,
    coverage,
    residual_pattern,
)
from georeg.qa.report import atomic_write, load_columns, save_columns
from georeg.qa.verify import (
    CheckBlocks,
    Family,
    VerifyParams,
    VerifyResult,
    verifier_family,
    verify,
)

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RegisterParams:
    """Pipeline settings. Defaults are provisional, to be tuned on the benchmark."""

    #: Matching tile side on the orthophoto grid, in pixels.
    tile_px: int = 1024
    #: Tiles overlap by this on each side, so features at a tile's border are matched with
    #: their surroundings; matches in the overlap count once, for the tile owning them.
    #: Provisional, to be tuned on the benchmark.
    tile_overlap_px: int = 64
    #: Check blocks: side and spacing in orthophoto pixels, and the tie-point buffer.
    #: With no spacing given, it is the densest whose blocks and buffers cover at most
    #: ``max_held_out`` of the scene (755 px on a 2 m orthophoto): the check gets as
    #: many blocks as the fit can spare tie points for, at any orthophoto resolution.
    block_px: int = 256
    block_spacing_px: int | None = None
    buffer_m: float = 200.0
    max_held_out: float = 0.35
    #: Huber threshold of the bias fit, in image pixels.
    huber_px: float = 1.0
    #: Image no-data value, if the product has one.
    nodata: float | None = None
    #: What the corrected RPC is for, when the job has an area of interest (see
    #: :mod:`georeg.aoi`): ``image`` takes none, ``aoi`` fits and outputs for it only,
    #: ``aoi-focus`` favours it and outputs for the whole image. Operator parameter.
    scope: RpcScope = RpcScope.IMAGE
    #: ``aoi-focus``: tie points one AOI width outside the AOI weigh this much in the fit.
    #: Operator parameter.
    aoi_falloff: float = 0.1
    #: The image band to match (see :data:`georeg.geometry.ortho.Band`); None picks it
    #: from the file and its metadata (:func:`georeg.parsers.metadata.image_band`).
    band: Band | None = None
    #: Images whose incidence angle on the ground is past this (degrees) are reported:
    #: a height error dh moves them by dh * tan(incidence). About 30 degrees with a GLO-30
    #: DEM (plan, Phase 1 gate; incidence rather than off-nadir by Lior's choice, 11 Dec).
    max_incidence_deg: float = 30.0
    #: Vertical error of the DEM on slopes up to ``steep_grade``, 90% linear (metres):
    #: GLO-30's specified absolute accuracy, < 4 m LE90 (Copernicus DEM product handbook).
    #: The run predicts the image error as the scene's LE90 (:func:`scene_dem_le90_m`)
    #: times tan(incidence) and warns past the CE90 target.
    dem_le90_m: float = 4.0
    #: The DEM's LE90 on slopes past ``steep_grade`` (rise over run). GLO-30 specifies a
    #: relative accuracy of < 2 m up to a 20% slope and < 4 m past it; 5.66 m is the 4 m
    #: absolute and 4 m steep relative errors combined (root sum of squares). Himalaya
    #: fore (29 degrees incidence, nearly all steep) measured about 5.5 m. The prediction
    #: uses the root mean square of the two over the footprint's share of steep posts.
    dem_steep_le90_m: float = 5.66
    steep_grade: float = 0.2
    #: A run on a GPU, with no route or matcher asked for, whose matcher grades B or worse
    #: on a scene with at least this share of steep posts runs RoMa too (if installed with
    #: its weights) and keeps the better result; None turns it off. RoMa gave Himalaya aft
    #: A, 1.64 m against CFOG's B, 2.93 m, and nothing on flat La Crau. The share sits
    #: between the steepest flat scene and Himalaya (Salon about 0.1, Himalaya about 0.9).
    steep_fallback_share: float | None = 0.5
    grade: GradeParams = field(default_factory=GradeParams)
    verify: VerifyParams = field(default_factory=VerifyParams)

    def __post_init__(self) -> None:
        if self.tile_px < 64:
            raise ValueError("tile_px must be at least 64")
        if not 0 <= self.tile_overlap_px <= self.tile_px // 4:
            raise ValueError("tile_overlap_px must be 0 to a quarter of tile_px")
        object.__setattr__(self, "scope", RpcScope(self.scope))
        if not 0.0 <= self.aoi_falloff <= 1.0:
            raise ValueError("aoi_falloff must be in [0, 1]")
        if self.steep_grade <= 0.0 or min(self.dem_le90_m, self.dem_steep_le90_m) < 0.0:
            raise ValueError("steep_grade must be positive and the DEM LE90s non-negative")
        if self.steep_fallback_share is not None and not 0.0 <= self.steep_fallback_share <= 1:
            raise ValueError("steep_fallback_share must be in [0, 1] or None")
        if not 0.0 < self.max_held_out <= 1.0:
            raise ValueError("max_held_out must be in (0, 1]")
        if self.block_spacing_px is not None and self.block_spacing_px < self.block_px:
            raise ValueError("block_spacing_px must be at least block_px")


@dataclass(frozen=True, slots=True)
class TiePoints:
    """Tie points in ground and image coordinates, with the orthophoto map position."""

    lon: F64
    lat: F64
    height: F64
    line: F64
    samp: F64
    map_x: F64
    map_y: F64
    score: F64

    @property
    def count(self) -> int:
        return int(self.lon.size)

    def subset(self, keep: np.ndarray) -> TiePoints:
        return TiePoints(*(getattr(self, f.name)[keep] for f in fields(self)))

    @classmethod
    def empty(cls) -> TiePoints:
        return cls(*(np.zeros(0) for _ in fields(cls)))

    def plus(self, other: TiePoints) -> TiePoints:
        if not other.count:  # the usual case, with no GCPs: no copy
            return self
        return TiePoints(*(np.concatenate([getattr(self, f.name), getattr(other, f.name)])
                           for f in fields(self)))  # fmt: skip

    @classmethod
    def joined(cls, parts: Sequence[TiePoints]) -> TiePoints:
        """``parts`` in order. Empty parts are left out (their float64 zeros would widen
        the scores' type); one part left is returned as it is, with no copy."""
        kept = [p for p in parts if p.count]
        if len(kept) <= 1:
            return kept[0] if kept else cls.empty()
        return cls(*(np.concatenate([getattr(p, f.name) for p in kept]) for f in fields(cls)))


@dataclass(frozen=True, slots=True)
class RegisterResult:
    grade: GradeResult
    #: The fitted correction, or None when the fit failed.
    bias: RpcBias | None
    shift_only: bool
    tie_points: int
    held_out: int
    verify: VerifyResult | None
    #: Ground size of one image pixel at the scene centre, in metres.
    gsd_m: float
    route: str
    #: The route's matcher for this job ("sift", "cfog").
    matcher: str
    #: The area-of-interest part of the run, when it had one.
    aoi: AoiResult | None = None
    #: What the vendor's metadata says about the image, and the band the run matched.
    sensor: SensorMetadata = field(default_factory=SensorMetadata)
    band: Band = 1
    #: Conditions the operator should know of that the grade does not cover.
    warnings: tuple[str, ...] = ()
    #: Predicted image error from the DEM's height error at this view angle, in metres
    #: (90%); None when the metadata gives no usable angle. See :func:`terrain_error_m`.
    terrain_error_m: float | None = None
    #: The DEM LE90 (metres) behind it: ``dem_le90_m`` and ``dem_steep_le90_m`` weighted
    #: by the share of steep DEM posts over the scene. See :func:`scene_dem_le90_m`.
    dem_le90_m: float | None = None
    #: The tie points to the orthophoto the correction was fitted to (the check blocks'
    #: held out): the control of a joint adjustment.
    train: TiePoints | None = field(default=None, repr=False, compare=False)
    #: The QA JSON's entry for the operator's GCPs (:func:`georeg.gcp.report_gcps`), when
    #: the image has any.
    gcps: dict[str, object] | None = None
    #: Fitted to the operator's GCPs alone (``matcher`` still names the route's matcher,
    #: whose family chose the verifier).
    gcp_only: bool = False
    #: (n_blocks, 2) lon, lat of the check blocks' centres, row for row with
    #: ``verify.residuals_m`` (the report's residual vectors); None without a check.
    check_at: F64 | None = field(default=None, repr=False, compare=False)
    #: (n, 2) the fit's residuals (line, sample) in pixels, row for row with ``train``,
    #: and their final weights (0: left out as an outlier); the report's tie point
    #: statistics. None without a fit.
    tie_residuals_px: F64 | None = field(default=None, repr=False, compare=False)
    tie_weights: F64 | None = field(default=None, repr=False, compare=False)
    #: The image's (lines, samples).
    size: tuple[int, int] | None = None

    @property
    def fitted_by(self) -> str:
        """What the correction was fitted from, for the operator: the matcher, or
        :data:`GCP_ONLY`."""
        return GCP_ONLY if self.gcp_only else self.matcher


@dataclass(frozen=True, slots=True)
class AoiResult:
    scope: RpcScope
    #: The independent check on the blocks inside and outside the AOI (None when the
    #: check did not run, or no block lies there).
    inside: VerifyResult | None
    outside: VerifyResult | None
    #: Tie points in the AOI used in the fit.
    tie_points: int
    #: ``aoi`` scope: the image crop the output RPC is for, (row0, col0, rows, cols), and
    #: that RPC's frame (offsets, scales, denominators; see :func:`corrected_rpc`). None
    #: otherwise, or when nothing was fitted.
    crop: tuple[int, int, int, int] | None = None
    frame: RpcModel | None = None


#: Rows :func:`write_crop` copies at a time (a multiple of the 256-row tile).
CROP_STRIP: Final = 512


def write_crop(
    image: str | Path,
    out: str | Path,
    crop: tuple[int, int, int, int],
    rpc: RpcModel,
    *,
    nodata: float | None = None,
    tags: Mapping[str, str] | None = None,
) -> None:
    """Write the ``crop`` (row0, col0, rows, cols) of ``image`` as a GeoTIFF carrying
    ``rpc``, the crop's own RPC (pixel (0, 0) at the crop's corner). ``nodata`` is the
    image's no-data value when its file does not declare it; ``tags`` go in the file's
    metadata."""
    from rasterio.rpc import RPC  # noqa: PLC0415 (only this writer needs it)

    from georeg.parsers.rpc import rpc_to_gdal_metadata  # noqa: PLC0415 (parsers import us)

    r0, c0, rows, cols = crop
    with open_image(image) as src:
        profile = {"driver": "GTiff", "width": cols, "height": rows, "count": src.count,
                   "dtype": src.dtypes[0], "compress": "deflate", "tiled": True,
                   "nodata": nodata if src.nodata is None else src.nodata,
                   "rpcs": RPC.from_gdal(rpc_to_gdal_metadata(rpc))}  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(out, "w", **profile) as dst:
                if tags:
                    dst.update_tags(**tags)
                # In strips, so a large crop never sits in memory whole.
                for r in range(0, rows, CROP_STRIP):
                    n = min(CROP_STRIP, rows - r)
                    dst.write(
                        src.read(window=Window(c0, r0 + r, cols, n)),
                        window=Window(0, r, cols, n),
                    )


def _corners(src: DatasetReader, model: RpcModel, heights: list[float]) -> tuple[F64, F64]:
    """Longitude and latitude of the image corners and centre at each of ``heights``."""
    return corners_to_ground(model, (src.height, src.width), heights)


def footprint_bounds(
    src: DatasetReader, model: RpcModel, *, margin: float = 0.05
) -> tuple[float, float, float, float]:
    """(W, S, E, N) degrees the image can see over the RPC's height range, plus ``margin``.

    The DEM is read over this box: the footprint at the lowest and highest heights the
    RPC is valid for, widened by ``margin`` of its size on each side.
    """
    lo, hi = model.height_off - model.height_scale, model.height_off + model.height_scale
    lon, lat = _corners(src, model, [lo, hi])
    pad_x, pad_y = margin * np.ptp(lon), margin * np.ptp(lat)
    return (float(lon.min() - pad_x), float(lat.min() - pad_y),
            float(lon.max() + pad_x), float(lat.max() + pad_y))  # fmt: skip


def footprint_grid(
    src: DatasetReader, model: RpcModel, ref: DatasetReader, height: float
) -> TargetGrid:
    """The window of the orthophoto grid under the image, at ``height``."""
    lon, lat = _corners(src, model, [height])
    x, y = rasterio.warp.transform(WGS84, ref.crs, lon, lat)
    f = from_bounds(min(x), min(y), max(x), max(y), ref.transform)
    c0, r0 = max(math.floor(f.col_off), 0), max(math.floor(f.row_off), 0)
    c1 = min(math.ceil(f.col_off + f.width), ref.width)
    r1 = min(math.ceil(f.row_off + f.height), ref.height)
    if c1 <= c0 or r1 <= r0:
        raise ValueError("the image does not overlap the orthophoto")
    return TargetGrid(ref.crs, ref.transform, ref.width, ref.height).window(
        Window(c0, r0, c1 - c0, r1 - r0)
    )


@dataclass(frozen=True, slots=True)
class _Tile:
    """A matching tile: the window processed and, inside it, the core it owns."""

    window: Window
    #: The core as (col0, row0, col1, row1) in the window's own pixels. Matches are kept
    #: only when they fall in the core, so a match in an overlap counts once.
    core: tuple[int, int, int, int]

    def owns(self, x: F64, y: F64) -> np.ndarray:
        c0, r0, c1, r1 = self.core
        own: np.ndarray = (x >= c0 - 0.5) & (x < c1 - 0.5) & (y >= r0 - 0.5) & (y < r1 - 0.5)
        return own


#: A tile is matched only if at least this share of it is covered by the image.
MIN_VALID_SHARE = 0.1
#: The matcher a result names when it was fitted to the operator's GCPs alone.
GCP_ONLY: Final = "gcp"
#: How the warning on a fit with no point to spare begins.
NO_REDUNDANCY: Final = "no redundancy"


def _tiles(width: int, height: int, size: int, overlap: int = 0) -> list[_Tile]:
    """Tiles of at most ``size`` covering the grid, overlapping by ``overlap`` on each side.

    Each tile owns a core and processes the core plus ``overlap`` on every side, clipped
    to the grid. Each axis is split into as few cores as fit, nearly equal, so there is no
    thin remainder strip; at the grid's edges the core reaches the border, since there is
    nothing to overlap. Windows stay within ``size``, so
    a power-of-two ``size`` keeps the matchers' FFTs fast.
    """
    core = size - 2 * overlap

    def spans(n: int) -> list[tuple[int, int, int, int]]:
        # The grid's border clips the outer overlap, so the first and last cores take it in:
        # only the interior n - 2 * overlap is split into cores.
        k = max(-(-(n - 2 * overlap) // core), 1)
        e = [overlap + round(i * (n - 2 * overlap) / k) for i in range(k + 1)]
        e[0], e[-1] = 0, n
        return [(max(a - overlap, 0), min(b + overlap, n), a, b) for a, b in itertools.pairwise(e)]

    return [
        _Tile(Window(w0, h0, w1 - w0, h1 - h0), (a - w0, c - h0, b - w0, d - h0))
        for h0, h1, c, d in spans(height)
        for w0, w1, a, b in spans(width)
    ]


def _batch[T](items: Sequence[T], batch: tuple[int, int]) -> Sequence[T]:
    """Part ``i`` of ``n`` of ``items`` (``batch`` is ``(i, n)``): contiguous and nearly
    equal, so parts 0 to n - 1 joined in order are ``items`` in order."""
    i, n = batch
    if not 0 <= i < n:
        raise ValueError(f"tile batch {i} of {n}: needs 0 <= batch < count")
    k = len(items)
    return items[i * k // n : (i + 1) * k // n]


def sample_at(a: F64, x: F64, y: F64) -> F64:
    """Bilinear sample of ``a`` at pixel-centre coordinates (x, y)."""
    h, w = a.shape
    x0 = np.clip(np.floor(x).astype(np.intp), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.intp), 0, h - 2)
    fx, fy = x - x0, y - y0
    top = a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx
    bot = a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx
    out: F64 = top * (1 - fy) + bot * fy
    return out


def block_spacing(res_m: float, params: RegisterParams) -> int:
    """Check-block spacing in pixels of a ``res_m`` grid: ``params.block_spacing_px``, else
    the densest that holds out at most ``max_held_out`` of the scene."""
    if params.block_spacing_px is not None:
        return params.block_spacing_px
    return CheckBlocks.spacing_for(params.block_px, params.buffer_m / res_m, params.max_held_out)


def _aoi_blocks(grid: TargetGrid, params: RegisterParams) -> CheckBlocks:
    """Check blocks over an AOI's grid: about six per side where the image's spacing
    allows, but always spaced so that the held-out buffers leave a block's width of tie
    points between them."""
    res = abs(grid.transform.a)
    least = 2 * params.block_px + 2 * math.ceil(params.buffer_m / res)
    six = min(grid.width, grid.height) // 6
    spacing = max(min(six, block_spacing(res, params)), least)
    return CheckBlocks.regular(grid, size=params.block_px, spacing=spacing)


def _split_check(
    ar: AoiRaster, blocks: CheckBlocks, ver: VerifyResult | None, params: VerifyParams
) -> tuple[VerifyResult | None, VerifyResult | None]:
    """The check on the blocks inside and outside the AOI (None where there are none)."""
    if ver is None:
        return None, None
    inside = ar.contains(*blocks.centres())
    return (ver.within(inside, params) if inside.any() else None,
            ver.within(~inside, params) if (~inside).any() else None)  # fmt: skip


def _aoi_checks(
    ar: AoiRaster,
    regular: CheckBlocks,
    dense: CheckBlocks,
    checks: list[VerifyResult | None],
    params: VerifyParams,
) -> tuple[VerifyResult | None, VerifyResult | None]:
    """The check inside and outside the AOI. ``checks`` is on ``dense`` (last) and, for
    aoi-focus, on ``regular`` (first). The dense blocks span the AOI's box: only those in
    the AOI count; with none there, the regular blocks inside it do."""
    inside = _split_check(ar, dense, checks[-1], params)[0]
    if len(checks) == 1:  # scope aoi: nothing outside
        return inside, None
    regular_in, outside = _split_check(ar, regular, checks[0], params)
    return inside or regular_in, outside


def _crop(
    src: DatasetReader, corrected: AdjustedRpc, heights: HeightService, ar: AoiRaster
) -> tuple[tuple[int, int, int, int], RpcModel]:
    """The image crop covering the AOI under the corrected RPC, with a 16-pixel margin,
    and the frame of its RPC: the uncorrected model renormalised to the crop and to the
    ground box the AOI spans (see :meth:`RpcModel.reframed`)."""
    inside = ar.inside
    # Each row's first and last AOI pixel (the projection is near affine over an AOI, so
    # the crop's extremes lie there), and an even sample of about 4096 pixels across it
    # for the heights.
    rows = np.flatnonzero(inside.any(axis=1))
    first = inside[rows].argmax(axis=1)
    last = inside.shape[1] - 1 - inside[rows, ::-1].argmax(axis=1)
    step = max(math.isqrt(int(inside.sum()) // 4096), 1)
    sr, sc = np.nonzero(inside[::step, ::step])
    r = np.concatenate([rows, rows, sr * step]) + ar.window.row_off
    c = np.concatenate([first, last, sc * step]) + ar.window.col_off
    t = ar.grid.transform
    x, y = t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e
    lon, lat = (np.asarray(v) for v in rasterio.warp.transform(ar.grid.crs, WGS84, x, y))
    h = heights.heights(lon, lat)
    line, samp = corrected.ground_to_image(lon, lat, h)
    r0 = max(math.floor(np.nanmin(line)) - 16, 0)
    c0 = max(math.floor(np.nanmin(samp)) - 16, 0)
    r1 = min(math.ceil(np.nanmax(line)) + 17, src.height)
    c1 = min(math.ceil(np.nanmax(samp)) + 17, src.width)
    if r1 <= r0 or c1 <= c0:
        raise ValueError("the AOI falls outside the image under the corrected RPC")
    hs = max((float(np.nanmax(h)) - float(np.nanmin(h))) / 2, 1.0) + 50.0  # a margin for heights
    mid = [(float(np.nanmin(a)) + float(np.nanmax(a))) / 2 for a in (lon, lat, h)]
    half = [max(float(np.nanmax(a)) - float(np.nanmin(a)), 2e-5) / 2 * 1.05 for a in (lon, lat)]
    rows_, cols_ = r1 - r0, c1 - c0
    frame = corrected.model.reframed(
        (mid[0], mid[1], mid[2], half[0], half[1], hs),
        ((rows_ - 1) / 2, (cols_ - 1) / 2, rows_ / 2, cols_ / 2),
        (r0, c0),
    )
    return (r0, c0, rows_, cols_), frame


def corrected_rpc(model: RpcModel, result: RegisterResult) -> FoldedRpc | None:
    """The run's corrected RPC as a plain RPC00B model (None when nothing was fitted).

    For scope ``aoi`` it is the RPC of the image cropped to ``result.aoi.crop``, pixel
    (0, 0) at the crop's corner; otherwise the whole image's.
    """
    if result.bias is None:
        return None
    adjusted = AdjustedRpc(model, result.bias)
    a = result.aoi
    if a is None or a.crop is None or a.frame is None:
        return fold_bias(adjusted)
    return fold_bias(adjusted, frame=a.frame, origin=(a.crop[0], a.crop[1]))


#: Tiles the CPU prepares ahead of the GPU's matching (:func:`_ahead`): two absorb a slow
#: tile on either side; each holds a few tens of MB at 1024 px.
PREFETCH_TILES: Final = 2


@dataclass(frozen=True, slots=True)
class TileMatch[R]:
    """The matches of one tile that it owns, from :func:`match_tiles`."""

    tile: TargetGrid
    #: The image orthorectified onto the tile.
    eo: OrthoResult
    #: What the caller's reference function kept with the tile's reference.
    ref: R
    #: (n, 2) image and reference positions, (x, y) pixel centres on the tile grid.
    eo_xy: F64
    ref_xy: F64
    score: F64


def match_tiles[R](  # noqa: PLR0917 (the pipeline's inputs)
    src: DatasetReader,
    model: RpcModel,
    heights: HeightService,
    grid: TargetGrid,
    route: JobRoute,
    params: RegisterParams,
    reference: Callable[[TargetGrid], tuple[F32, F32, R] | None],
    band: Band = 1,
    batch: tuple[int, int] = (0, 1),
    prefetch: int | None = None,
) -> Iterator[TileMatch[R]]:
    """Orthorectify ``band`` of the image onto each tile of ``grid``, harmonise it with the
    tile's reference and match them. ``reference(tile)`` gives the reference's values,
    their weight and anything to keep with them, or None to skip the tile. ``batch``,
    ``(i, n)``: only the tiles of part ``i`` of ``n`` (:func:`_batch`). When the route
    matches on the GPU, ``prefetch`` tiles (default :data:`PREFETCH_TILES`) are prepared
    ahead on the CPU (:func:`_ahead`); on the CPU route they would only compete with the
    matcher for the cores."""
    prefetch = PREFETCH_TILES if prefetch is None else prefetch

    def prepare(t: _Tile) -> tuple[_Tile, TargetGrid, OrthoResult, F32, F32, F32, F32, R] | None:
        tile = grid.window(t.window)
        eo = orthorectify(src, model, heights, tile, nodata=params.nodata, band=band)
        if eo.valid.mean() < MIN_VALID_SHARE or (r := reference(tile)) is None:
            return None
        values, weight, kept = r
        ew = eo.valid.astype(np.float32)
        e, o = harmonise(eo.values, values, ew, weight)
        return t, tile, eo, e, o, ew, weight, kept

    tiles = _batch(_tiles(grid.width, grid.height, params.tile_px, params.tile_overlap_px), batch)
    for p in _ahead(prepare, tiles, prefetch if route.matches_on_gpu else 0):
        if p is None:
            continue
        t, tile, eo, e, o, ew, weight, kept = p
        m = route.match_tile(e, o, ew, weight)
        own = t.owns(m.ref_xy[:, 0], m.ref_xy[:, 1])
        if own.any():
            yield TileMatch(tile, eo, kept, m.eo_xy[own], m.ref_xy[own], m.score[own])


def _ahead[T, U](f: Callable[[T], U], items: Sequence[T], depth: int) -> Iterator[U]:
    """``f`` of each item in order. With ``depth`` above 0, a thread computes up to
    ``depth`` items ahead of the one the caller works on: the CPU prepares the next tiles
    while the GPU matches this one, so a slow tile on either side does not leave the other
    waiting. Only that thread calls ``f``: in order, one at a time (an image is read by one
    thread). The items it holds bound the memory: a few tens of MB a 1024 px tile."""
    if depth < 1 or len(items) < 2:
        yield from map(f, items)
        return
    done: queue.SimpleQueue[tuple[bool, U | BaseException]] = queue.SimpleQueue()
    room = threading.Semaphore(depth)
    stop = threading.Event()

    def produce() -> None:
        try:
            for item in items:
                while not room.acquire(timeout=0.1):
                    if stop.is_set():
                        return
                if stop.is_set():
                    return
                done.put((True, f(item)))
        except BaseException as exc:  # handed to the caller, raised there
            done.put((False, exc))

    thread = threading.Thread(target=produce, name="georeg-tile", daemon=True)
    thread.start()
    try:
        for _ in items:
            ok, value = done.get()
            if not ok:
                assert isinstance(value, BaseException)  # noqa: S101 (put so above)
                raise value
            room.release()
            yield value  # type: ignore[misc]  # a U, when ok
    finally:
        stop.set()
        thread.join()


def collect_tie_points(  # noqa: PLR0917 (the pipeline's inputs)
    src: DatasetReader,
    model: RpcModel,
    heights: HeightService,
    ref: DatasetReader,
    grid: TargetGrid,
    route: JobRoute,
    params: RegisterParams,
    batch: tuple[int, int] = (0, 1),
) -> TiePoints:
    """Orthorectify the image (``params.band``, band 1 if None), harmonise and match every
    tile of ``grid`` (of tile batch ``batch``, ``(i, n)``: see :func:`match_batch`); return
    the tie points."""

    def orthophoto(tile: TargetGrid) -> tuple[F32, F32, None]:
        rt = read_reference(ref, tile)
        return rt, nodata_weight(rt), None

    band = 1 if params.band is None else params.band
    parts: list[tuple[F64, ...]] = []
    for m in match_tiles(src, model, heights, grid, route, params, orthophoto, band, batch):
        tt = m.tile.transform
        (ex, ey), (rx, ry) = m.eo_xy.T, m.ref_xy.T
        line, samp = sample_at(m.eo.line, ex, ey), sample_at(m.eo.samp, ex, ey)
        mx = tt.c + (rx + 0.5) * tt.a
        my = tt.f + (ry + 0.5) * tt.e
        parts.append((line, samp, mx, my, m.score))
    if not parts:
        return TiePoints.empty()
    line, samp, mx, my, score = (np.concatenate(p) for p in zip(*parts, strict=True))
    lon, lat = rasterio.warp.transform(grid.crs, WGS84, mx, my)
    lon, lat = np.asarray(lon), np.asarray(lat)
    return TiePoints(lon, lat, heights.heights(lon, lat), line, samp, mx, my, score)


def _fit(
    model: RpcModel, tp: TiePoints, huber_px: float, *, exact: bool = False
) -> tuple[BiasFit, bool] | None:
    """Affine bias, or shift-only when the affine terms cannot be fixed; None if neither.
    ``exact``: the points are all the operator's, so as few as fix the model will do."""
    for order in (BiasOrder.AFFINE, BiasOrder.SHIFT):
        try:
            fit = fit_bias(model, tp.lon, tp.lat, tp.height, tp.line, tp.samp,
                           weights=tp.score, order=order, huber_px=huber_px,
                           exact=exact)  # fmt: skip
        except ValueError:
            continue
        return fit, order is BiasOrder.SHIFT
    return None


def prepare(
    image: Path,
    dem: Sequence[Path],
    geoid: Path | None = None,
    rpc: Path | None = None,
    bands: Band | None = None,
) -> tuple[RpcModel, Band, HeightService]:
    """What :func:`register` needs besides the orthophoto: the image's RPC (from ``rpc``,
    a text sidecar, or else the image), the band to match (``bands``, or chosen from the
    file and its metadata), and the heights over the image's footprint from the DEM tiles
    ``dem`` (with ``geoid``, if the DEM's heights are above it). The band is chosen (or
    refused) before the DEM is read."""
    model = read_rpc_text(rpc) if rpc else read_rpc(image)
    with open_image(image) as src:  # opened once: it may be on a network share
        band = image_band(src.count, read_metadata(src), bands)
        bounds = footprint_bounds(src, model)
    return model, band, HeightService.from_files(dem, geoid, bounds)


def footprint_heights(
    image: Path, model: RpcModel, dem: Sequence[Path], geoid: Path | None = None
) -> HeightService:
    """The heights over ``image``'s footprint (seen through ``model``) from the DEM tiles
    ``dem``, with ``geoid`` if the DEM's heights are above it."""
    with open_image(image) as src:
        bounds = footprint_bounds(src, model)
    return HeightService.from_files(dem, geoid, bounds)


def register(
    image: str | Path,
    ortho: str | Path,
    heights: HeightService,
    model: RpcModel,
    *,
    vendor_ce90_m: float,
    eros_c: bool = False,
    params: RegisterParams = RegisterParams(),
    device: ComputeDevice | None = None,
    route: str | None = None,
    matcher: str | None = None,
    aoi: Aoi | None = None,
    gcps: Gcps | None = None,
    gcp_only: bool = False,
    ties: Path | None = None,
) -> RegisterResult:
    """Register ``image`` (with RPC ``model``) against the orthophoto ``ortho``.

    ``gcps`` are the operator's ground control points in the image (:mod:`georeg.gcp`):
    its control points join the fit, its check points measure the result. ``gcp_only``:
    the fit has the control points alone (no automatic matching; the orthophoto is still
    the independent check).

    ``route`` is "auto" (the default), "cpu" or "gpu", and ``matcher`` one of the route's
    matchers (default: its first, and when that grades D or F the next ones too, keeping
    the best result); see ``georeg.matching.route``.
    ``aoi`` is the job's area of interest, used as ``params.scope`` says (see
    :mod:`georeg.aoi`); the grade then rests on the check inside it.
    ``ties``: a folder that keeps the image's tie points per matcher, so another area of
    the same image (scope aoi-focus matches the whole image for each) reads them instead
    of matching again, and where :func:`match_batch` keeps an image's tile batches. Keep
    one per image, orthophoto, heights and parameters.
    Paths may be strings, for GDAL virtual paths such as ``/vsimem/`` (a ``Path`` would
    turn their slashes into backslashes on Windows).
    """
    if (aoi is None) != (params.scope is RpcScope.IMAGE):
        raise ValueError("an AOI goes with RPC scope 'aoi' or 'aoi-focus', and they need one")
    if gcp_only and (gcps is None or not gcps.has_control):
        raise ValueError("GCPs alone need at least one control point in the image")
    dev = device or select_device()
    steep = heights.grid.steep_share(params.steep_grade)
    le90 = scene_dem_le90_m(steep, params)
    run = functools.partial(_register_with, image=image, ortho=ortho, heights=heights,
                            model=model, vendor_ce90_m=vendor_ce90_m, eros_c=eros_c,
                            params=params, dev=dev, aoi=aoi, le90=le90, gcps=gcps,
                            gcp_only=gcp_only, ties=ties)  # fmt: skip
    job = choose_route(dev, route, matcher)
    result = run(job)
    if gcp_only:  # no matching: another matcher would fit the same points
        return result
    notes: list[str] = []  # how the result came to be, added to its own warnings
    while result.grade.grade >= Grade.D and (alt := fallback_route(job)) is not None:
        job = alt
        why = f"matcher {result.matcher} graded {result.grade.grade.name}"
        result = _also_run(result, run, alt, why, notes)
    if (
        params.steep_fallback_share is not None
        and steep >= params.steep_fallback_share
        and result.grade.grade >= Grade.B
        and dev.is_gpu
        and not job.requested
    ):
        why = f"{steep:.0%} of the DEM is steep and matcher {result.matcher} graded "
        why += result.grade.grade.name
        if (lacks := MATCHERS[Route.GPU][ROMA].missing()) is None:
            result = _also_run(result, run, choose_route(dev, Route.GPU.value, ROMA), why, notes)
        else:  # said, not skipped silently: the operator may want the better matcher
            notes.append(f"{why}; {ROMA} was not run (it needs {lacks})")
    return dataclasses.replace(result, warnings=(*result.warnings, *notes)) if notes else result


def _also_run(
    result: RegisterResult,
    run: Callable[[JobRoute], RegisterResult],
    alt: JobRoute,
    why: str,
    notes: list[str],
) -> RegisterResult:
    """``result``, or ``alt``'s if it ranks better; adds a note saying ``why`` it ran and
    which was kept. A failed ``alt`` leaves ``result`` standing."""
    try:
        other = run(alt)
    except Exception as e:  # the result so far still stands
        notes.append(f"{why}; {alt.matcher} failed ({type(e).__name__}: {e}); "
                     f"kept {result.matcher}")  # fmt: skip
        return result
    keep = other if _rank(other) < _rank(result) else result
    notes.append(f"{why}, so {alt.matcher} was also run (graded {other.grade.grade.name}); "
                 f"kept {keep.matcher}")  # fmt: skip
    return keep


def _rank(r: RegisterResult) -> tuple[int, int, float]:
    """Better first: the grade, then a verified CE90 over an estimate, then the CE90."""
    ce90 = r.grade.ce90_m if math.isfinite(r.grade.ce90_m) else math.inf
    return (int(r.grade.grade), 0 if r.grade.verified else 1, ce90)


@dataclass(frozen=True, slots=True)
class _Run:
    """One image's run on one route: what grading a fit needs besides the fit."""

    #: The route and matcher the tie points came from, and the matcher's family.
    route: str
    matcher: str
    family: str
    src: DatasetReader
    ref: DatasetReader
    model: RpcModel
    heights: HeightService
    sensor: SensorMetadata
    params: RegisterParams  # its band chosen
    dev: ComputeDevice
    grid: TargetGrid
    gsd: float
    vendor_ce90_m: float
    eros_c: bool
    le90: float
    #: The operator's GCPs, with every height filled in (the DEM's where they gave none).
    gcps: Gcps | None = None

    @classmethod
    @contextlib.contextmanager
    def open(  # noqa: PLR0917 (the run's inputs)
        cls,
        job: tuple[str, str, str],
        image: str | Path,
        ortho: str | Path,
        heights: HeightService,
        model: RpcModel,
        params: RegisterParams,
        dev: ComputeDevice,
        vendor_ce90_m: float,
        eros_c: bool,
        le90: float,
        gcps: Gcps | None = None,
    ) -> Iterator[_Run]:
        with open_image(image) as src, rasterio.open(ortho) as ref:
            sensor = read_metadata(src)
            params = dataclasses.replace(params, band=image_band(src.count, sensor, params.band))
            h0 = model.height_off
            grid = footprint_grid(src, model, ref, h0)
            if gcps is not None:  # checked to lie in the image and on the DEM
                h = gcps.heights_from(heights, (src.height, src.width))
                gcps = dataclasses.replace(gcps, height=h)
            yield cls(*job, src, ref, model, heights, sensor, params, dev, grid,
                      gsd_m(model, h0), vendor_ce90_m, eros_c, le90, gcps)  # fmt: skip

    @property
    def band(self) -> Band:
        return 1 if self.params.band is None else self.params.band

    def regular_blocks(self) -> CheckBlocks:
        spacing = block_spacing(abs(self.grid.transform.a), self.params)
        return CheckBlocks.regular(self.grid, size=self.params.block_px, spacing=spacing)

    def grade(  # noqa: PLR0917 (the fit and its AOI parts)
        self,
        fitted: tuple[BiasFit, bool] | None,
        train: TiePoints,
        held: int,
        block_sets: list[CheckBlocks],
        regular: CheckBlocks,
        ar: AoiRaster | None = None,
        dense: CheckBlocks | None = None,
    ) -> RegisterResult:
        """Check ``fitted`` (the fit, and whether it is shift-only) on ``block_sets`` and
        grade it; ``train`` are the tie points it was fitted to, ``held`` the number held
        out for the check."""
        params, scope = self.params, self.params.scope
        fit = ver = None
        shift_only = False
        inputs = GradeInputs.unsolved(self.vendor_ce90_m, eros_c=self.eros_c)
        aoi_result = None
        gcheck = None
        if (g := self.gcps) is not None:
            bias = fitted[0].bias if fitted is not None else None
            gcheck = check_gcps(g, self.model, bias, g.height, self.gsd)
        if fitted is not None:
            fit, shift_only = fitted
            family = verifier_family([Family(self.family)])
            checks: list[VerifyResult | None] = [None] * len(block_sets)
            if family is not None:
                checks = [verify(self.src, self.model, self.heights, self.ref, b,
                                 correction=fit.bias, family=family, params=params.verify,
                                 device=self.dev, nodata=params.nodata, band=self.band)
                          for b in block_sets]  # fmt: skip
            ver = checks[0]
            in_aoi = None if ar is None else ar.contains(train.map_x, train.map_y)
            measured = _measure(fit, train.line, train.samp, (self.src.height, self.src.width),
                                self.gsd, params.huber_px, keep=in_aoi)  # fmt: skip
            graded = ver
            if ar is not None and in_aoi is not None and dense is not None:  # an AOI
                inside, outside = _aoi_checks(ar, regular, dense, checks, params.verify)
                crop = frame = None
                if scope is RpcScope.AOI:
                    crop, frame = _crop(self.src, AdjustedRpc(self.model, fit.bias),
                                        self.heights, ar)  # fmt: skip
                aoi_result = AoiResult(scope, inside, outside, int(in_aoi.sum()), crop, frame)
                graded = inside
            checked = graded.ce90_m if graded is not None else None
            if gcheck is not None and (chk := gcheck.ce90_m) is not None:
                checked = chk if checked is None else max(checked, chk)  # the worse of both
            inputs = dataclasses.replace(
                measured, shift_only=shift_only, vendor_ce90_m=self.vendor_ce90_m,
                eros_c=self.eros_c, verifier_ce90_m=checked,
            )  # fmt: skip
        gcp_entry = None if g is None or gcheck is None else report_gcps(g, gcheck)
        check_at = None
        if ver is not None:
            x, y = block_sets[0].centres()
            lon, lat = rasterio.warp.transform(self.grid.crs, WGS84, x, y)
            check_at = np.column_stack([lon, lat]).astype(np.float64)
        return RegisterResult(grade(inputs, params.grade), fit.bias if fit else None,
                              shift_only, train.count, held, ver, self.gsd,
                              self.route, self.matcher, aoi_result, self.sensor, self.band,
                              *_notes(self.sensor, params, self.le90), train,
                              gcp_entry, check_at=check_at,
                              tie_residuals_px=None if fit is None else fit.residuals,
                              tie_weights=None if fit is None else fit.weights,
                              size=(self.src.height, self.src.width))  # fmt: skip

    def gcp_control(self) -> TiePoints:
        """The GCPs' control points as tie points of the fit (none without GCPs)."""
        g = self.gcps
        if g is None or not g.has_control:
            return TiePoints.empty()
        c = g.control
        lon, lat = g.lon[c], g.lat[c]
        mx, my = rasterio.warp.transform(WGS84, self.grid.crs, lon, lat)
        return TiePoints(lon, lat, g.height[c], g.line[c], g.samp[c], np.asarray(mx),
                         np.asarray(my), g.weights(self.gsd)[c])  # fmt: skip


def _register_with(
    job: JobRoute,
    *,
    image: str | Path,
    ortho: str | Path,
    heights: HeightService,
    model: RpcModel,
    vendor_ce90_m: float,
    eros_c: bool,
    params: RegisterParams,
    dev: ComputeDevice,
    aoi: Aoi | None,
    le90: float,
    gcps: Gcps | None = None,
    gcp_only: bool = False,
    ties: Path | None = None,
) -> RegisterResult:
    """:func:`register` with one matcher route."""
    scope = params.scope
    how = (job.route.value, job.matcher, job.family)
    with _Run.open(how, image, ortho, heights, model, params, dev, vendor_ce90_m,
                   eros_c, le90, gcps) as run:  # fmt: skip
        params, grid = run.params, run.grid
        ar = aoi.raster(grid) if aoi is not None else None
        if ar is not None and scope is RpcScope.AOI:
            grid = ar.sub_grid(margin=params.tile_overlap_px)  # match only around the AOI
        if gcp_only:
            tp = TiePoints.empty()
        else:
            # Scope aoi matches only around its area, so its tie points are its own.
            def collect() -> TiePoints:
                return collect_tie_points(run.src, model, heights, run.ref, grid, job, params)

            if ties is None or scope is RpcScope.AOI:
                tp = collect()
            else:
                key = _ties_key(ortho, model, heights, params)
                tp = _kept_ties(ties, job, key, collect)
        tp = _in_aoi(tp, ar, scope)
        regular = run.regular_blocks()
        # Check blocks: the image's, and for an AOI denser ones over it; scope aoi has
        # only those.
        dense = _aoi_blocks(ar.sub_grid(), params) if ar is not None else None
        block_sets = [b for b in (None if scope is RpcScope.AOI else regular, dense)
                      if b is not None]  # fmt: skip
        held = np.logical_or.reduce(
            [b.held_out(tp.map_x, tp.map_y, buffer_m=params.buffer_m) for b in block_sets]
        )
        # The control points are never held out: the GCPs' check points are theirs.
        train = tp.subset(~held).plus(_in_aoi(run.gcp_control(), ar, scope))
        if scope is RpcScope.AOI_FOCUS:
            w = ar.weights(train.map_x, train.map_y, params.aoi_falloff)  # type: ignore[union-attr]
            train = dataclasses.replace(train, score=train.score * w)
        # GCPs alone: as few as fix the model will do, flagged. (With automatic matching an
        # empty match falls back to the next matcher instead.)
        fitted = _fit(model, train, params.huber_px, exact=gcp_only) if train.count else None
        result = run.grade(fitted, train, int(held.sum()), block_sets, regular, ar, dense)
        if not gcp_only:
            return result
        notes = result.warnings
        if fitted is not None and fitted[0].exact:
            order = "shift" if fitted[1] else "affine"
            notes += (f"{NO_REDUNDANCY}: {train.count} control point(s) fix the {order} "
                      "model exactly, so the fit cannot show a mis-click; check points or "
                      "the orthophoto check are its only test",)  # fmt: skip
        return dataclasses.replace(result, gcp_only=True, warnings=notes)


#: The kept tie points' file format; another version's is matched again.
_TIES_FORMAT: Final = 1


def _ties_key(ortho: str | Path, model: RpcModel, heights: HeightService, p: RegisterParams) -> str:
    """What kept tie points were matched from, for a caller that reuses a folder by
    mistake: the orthophoto file (name, size, time: not its folder, since machines mount
    a share at different paths), the RPC, the heights' grid and the parameters. (The job
    layer keeps one folder per image of a job.)"""
    g = heights.grid
    name = os.path.basename(str(ortho))
    h = hashlib.sha256(repr((_TIES_FORMAT, name, model, p, g.values.shape, g.transform)).encode())
    with contextlib.suppress(OSError):  # a GDAL virtual path has no stat
        st = os.stat(ortho)
        h.update(f"{st.st_size} {st.st_mtime_ns}".encode())
    return h.hexdigest()


def _kept_ties(
    folder: Path, job: JobRoute, key: str, collect: Callable[[], TiePoints]
) -> TiePoints:
    """The tie points kept in ``folder`` for this route, matcher and ``key``; else
    ``collect()``, kept there. Two areas of an image that run at once both match and the
    last write stays: the same points either way."""
    path = _ties_path(folder, job)
    if (tp := _read_ties(path, key)) is not None:
        return tp
    if (tp := _joined_batches(folder, job, key)) is None:
        tp = collect()
    _write_ties(path, key, tp)
    return tp


def _ties_path(folder: Path, job: JobRoute, batch: tuple[int, int] | None = None) -> Path:
    """The file of a route's and matcher's kept tie points, or of one tile batch's."""
    part = "" if batch is None else f".{batch[0]}of{batch[1]}"
    return folder / f"ties-{job.route.value}-{job.matcher}{part}.npz"


def _read_ties(path: Path, key: str) -> TiePoints | None:
    """The tie points kept at ``path`` for ``key``; None if missing, damaged, another
    version's or other inputs'."""
    with contextlib.suppress(OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile):
        z = load_columns(path)
        if str(z.pop("key")) == key:
            return TiePoints(**z)
    return None


def _write_ties(path: Path, key: str, tp: TiePoints) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {"key": np.array(key)} | {f.name: getattr(tp, f.name) for f in fields(TiePoints)}
    atomic_write(path, lambda p: save_columns(p, columns))


def _joined_batches(folder: Path, job: JobRoute, key: str) -> TiePoints | None:
    """Every tile batch's tie points for this route and ``key``, joined in tile order: the
    tie points one run over every tile finds (:func:`match_batch`). None unless every
    batch of one split is kept (and then says so, if any batch is)."""
    stem = _ties_path(folder, job).stem
    counts = {int(m.group(1)) for f in folder.glob(f"{stem}.*of*.npz")
              if (m := re.fullmatch(r".*of([0-9]{1,4})", f.stem))}  # fmt: skip
    for n in sorted(counts):
        parts: list[TiePoints] = []
        for i in range(n):  # stops at the first batch missing
            if (tp := _read_ties(_ties_path(folder, job, (i, n)), key)) is None:
                break
            parts.append(tp)
        else:
            return TiePoints.joined(parts)
    if counts:
        _log.warning("%s: the tile batches kept are incomplete or from other inputs; "
                     "matching every tile again", stem)  # fmt: skip
    return None


def match_batch(  # noqa: PLR0917 (the pipeline's inputs)
    image: str | Path,
    ortho: str | Path,
    heights: HeightService,
    model: RpcModel,
    folder: Path,
    batch: tuple[int, int],
    *,
    params: RegisterParams = RegisterParams(),
    device: ComputeDevice | None = None,
    route: str | None = None,
    matcher: str | None = None,
) -> int:
    """Match tile batch ``batch``, ``(i, n)``, of ``image`` against ``ortho`` on the route
    :func:`register` takes first, and keep its tie points in ``folder``; returns how many.
    Once every batch of ``n`` is kept, :func:`register` given ``ties=folder`` joins them
    instead of matching: the same tie points, so the same fit, as one run over every tile
    (Phase 5: one image's tiles on several workers). Not for the AOI scopes."""
    if params.scope is not RpcScope.IMAGE:
        raise ValueError("tile batches are for whole images: an AOI is matched in one task")
    job = choose_route(device or select_device(), route, matcher)
    with open_image(image) as src, rasterio.open(ortho) as ref:
        params = dataclasses.replace(params, band=image_band(src.count, read_metadata(src),
                                                             params.band))  # fmt: skip
        grid = footprint_grid(src, model, ref, model.height_off)
        tp = collect_tie_points(src, model, heights, ref, grid, job, params, batch)
    key = _ties_key(ortho, model, heights, params)
    _write_ties(_ties_path(folder, job, batch), key, tp)
    return tp.count


def _in_aoi(tp: TiePoints, ar: AoiRaster | None, scope: RpcScope) -> TiePoints:
    """``tp``, only those in the AOI for scope ``aoi``."""
    if scope is RpcScope.AOI and ar is not None:
        return tp.subset(ar.contains(tp.map_x, tp.map_y))
    return tp


def regrade(  # noqa: PLR0917 (the image and its fit)
    image: str | Path,
    ortho: str | Path,
    heights: HeightService,
    model: RpcModel,
    fit: BiasFit,
    train: TiePoints,
    *,
    vendor_ce90_m: float,
    held: int,
    shift_only: bool = False,
    eros_c: bool = False,
    params: RegisterParams = RegisterParams(),
    device: ComputeDevice | None = None,
    route: str = Route.CPU.value,
    matcher: str = "cfog",
    gcps: Gcps | None = None,
) -> RegisterResult:
    """Check and grade a correction ``fit`` of ``image`` found elsewhere (the joint
    adjustment of a block) as :func:`register` grades its own: on the image's check
    blocks (``held`` tie points were held out for them), with ``train`` the tie points to
    the orthophoto it was fitted to and ``shift_only`` whether it is a shift alone;
    ``route`` and ``matcher`` those of the tie points (the check uses another matcher
    family, on ``device``, which need not be the route's); ``gcps`` the operator's GCPs
    (their control points are in ``train``). Whole-image scope only."""
    if params.scope is not RpcScope.IMAGE:
        raise ValueError("a joint correction is graded over the whole image")
    dev = device or select_device()
    how = (route, matcher, MATCHERS[Route(route)][matcher].family)
    le90 = scene_dem_le90_m(heights.grid.steep_share(params.steep_grade), params)
    with _Run.open(how, image, ortho, heights, model, params, dev, vendor_ce90_m,
                   eros_c, le90, gcps) as run:  # fmt: skip
        regular = run.regular_blocks()
        return run.grade((fit, shift_only), train, held, [regular], regular)


def relative(
    image: str | Path,
    model: RpcModel,
    ties: tuple[BiasFit, F64, F64] | None,
    *,
    dem_le90_m: float,
    vendor_ce90_m: float,
    eros_c: bool = False,
    params: RegisterParams = RegisterParams(),
    route: str = Route.CPU.value,
    matcher: str = "cfog",
) -> RegisterResult:
    """Grade an image of a block that has no orthophoto from ``ties``: the joint
    adjustment's fit of its tie points with the other images, and where they are in the
    image (line, sample). Its CE90 is how well it agrees with them; it is graded C at best
    and marked as not checked against an orthophoto. ``ties`` None: tied to no other
    image, graded F. ``dem_le90_m`` is the scene's DEM LE90 (:func:`scene_dem_le90_m`);
    ``route`` and ``matcher`` found its tie points."""
    with open_image(image) as src:
        sensor = read_metadata(src)
        params = dataclasses.replace(params, band=image_band(src.count, sensor, params.band))
        shape = (src.height, src.width)
    gsd = gsd_m(model, model.height_off)
    inputs = GradeInputs.unsolved(vendor_ce90_m, eros_c=eros_c)
    fit, count = None, 0
    if ties is not None:
        fit, line, samp = ties
        count = int(np.count_nonzero(fit.weights))
        inputs = dataclasses.replace(_measure(fit, line, samp, shape, gsd, params.huber_px),
                                     shift_only=True, vendor_ce90_m=vendor_ce90_m)  # fmt: skip
    g = grade(dataclasses.replace(inputs, eros_c=eros_c, relative=True), params.grade)
    if not g.reasons or g.reasons[-1] != NOT_CHECKED:  # an F says it too
        g = dataclasses.replace(g, reasons=(*g.reasons, NOT_CHECKED))
    return RegisterResult(g, fit.bias if fit else None, shift_only=True, tie_points=count,
                          held_out=0, verify=None, gsd_m=gsd, route=route, matcher=matcher,
                          sensor=sensor, band=1 if params.band is None else params.band,
                          warnings=_warnings(sensor, params, dem_le90_m),
                          terrain_error_m=terrain_error_m(sensor, dem_le90_m),
                          dem_le90_m=dem_le90_m)  # fmt: skip


def terrain_error_m(sensor: SensorMetadata, dem_le90_m: float) -> float | None:
    """Image error (metres, 90%) that the DEM's height error causes at the image's view
    angle (:attr:`SensorMetadata.view_angle`): a height error dh moves the image by
    dh * tan(incidence) on the ground. None when the metadata gives no usable angle."""
    view = sensor.view_angle
    return None if view is None else dem_le90_m * math.tan(math.radians(view[0]))


def scene_dem_le90_m(steep_share: float, params: RegisterParams) -> float:
    """The DEM's LE90 over an area with ``steep_share`` of its posts past ``steep_grade``:
    the root mean square of ``dem_le90_m`` and ``dem_steep_le90_m`` so weighted."""
    flat, steep = params.dem_le90_m, params.dem_steep_le90_m
    return math.sqrt((1.0 - steep_share) * flat * flat + steep_share * steep * steep)


def _notes(
    sensor: SensorMetadata, params: RegisterParams, le90: float
) -> tuple[tuple[str, ...], float | None, float]:
    """The run's warnings, predicted terrain error and the scene's DEM LE90 behind it, in
    :class:`RegisterResult` order."""
    return _warnings(sensor, params, le90), terrain_error_m(sensor, le90), le90


def _warnings(sensor: SensorMetadata, params: RegisterParams, le90: float) -> tuple[str, ...]:
    """What the operator should know of beyond the grade: a view angle past
    ``max_incidence_deg``, and the terrain error a DEM LE90 of ``le90`` predicts past the
    CE90 target."""
    view = sensor.view_angle
    if view is None:
        return ()
    angle, name = view
    predicted = le90 * math.tan(math.radians(angle))
    out = []
    limit, target = params.max_incidence_deg, params.grade.target_m
    if angle > limit:
        out.append(f"{name} {angle:.1f} degrees is past the {limit:g} degree limit: "
                   "height errors move the image more")  # fmt: skip
    if predicted > target:
        out.append(f"terrain: a {le90:.1f} m DEM height error (LE90) at this "
                   f"{name} moves the image {predicted:.1f} m, "
                   f"past the {target:g} m target")  # fmt: skip
    return tuple(out)


def _measure(  # noqa: PLR0917 (the fit and where its points are)
    fit: BiasFit,
    line: F64,
    samp: F64,
    shape: tuple[int, int],
    gsd: float,
    huber_px: float,
    *,
    keep: np.ndarray | None = None,
) -> GradeInputs:
    """The grade inputs the run measures itself; the caller fills in the rest.

    ``keep`` limits them to some tie points (an AOI's): coverage is then over the image
    area those points span.
    """
    res = fit.residuals
    inlier = np.isfinite(res).all(axis=1) & (np.hypot(*res.T) <= OUTLIER_THRESHOLDS * huber_px)
    if keep is not None:
        inlier &= keep
    line, samp, dl, ds = line[inlier], samp[inlier], res[inlier, 0], res[inlier, 1]
    if keep is not None and line.size:
        line, samp = line - line.min(), samp - samp.min()
        shape = (math.ceil(line.max()) + 1, math.ceil(samp.max()) + 1)
    # The run's own estimate: inlier residual CE90, at least the fit's RMSE as CE90.
    own = check_error(ds * gsd, dl * gsd)
    pattern = residual_pattern(line, samp, ds, dl, shape)
    est = own.ce90 if own.n else math.inf
    if math.isfinite(fit.rmse_px):
        est = max(est, CE90_PER_SIGMA * fit.rmse_px * gsd)  # rmse_px is per axis
    return GradeInputs(
        solved=True,
        verifier_ce90_m=None,
        estimated_ce90_m=est if math.isfinite(est) else 1e9,
        coverage=coverage(line, samp, shape),
        shift_only=False,
        # Correction size at the scene centre, where the normalised coordinates are 0.
        correction_m=math.hypot(fit.bias.line[0], fit.bias.samp[0]) * gsd,
        vendor_ce90_m=1.0,  # set by the caller
        pattern_z=pattern.z,
        pattern_m=pattern.p90 * gsd,
    )
