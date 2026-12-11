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

import dataclasses
import itertools
import math
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import rasterio
import rasterio.warp
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import DatasetReader
from rasterio.windows import Window, from_bounds
from rasterio.windows import transform as window_transform

from georeg.compute.device import ComputeDevice, select_device
from georeg.geometry._kernels import F64
from georeg.geometry.bias import BiasFit, BiasOrder, RpcBias, fit_bias
from georeg.geometry.height import HeightService
from georeg.geometry.ortho import WGS84, TargetGrid, orthorectify, read_reference
from georeg.geometry.rpc import RpcModel
from georeg.matching.route import JobRoute, choose_route
from georeg.preprocess.masks import nodata_weight
from georeg.preprocess.radiometry import harmonise
from georeg.qa.grade import GradeInputs, GradeParams, GradeResult, grade
from georeg.qa.metrics import (
    CE90_PER_SIGMA,
    check_error,
    coverage,
    residual_pattern,
)
from georeg.qa.verify import (
    CheckBlocks,
    Family,
    VerifyParams,
    VerifyResult,
    verifier_family,
    verify,
)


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
    block_px: int = 256
    block_spacing_px: int = 1024
    buffer_m: float = 200.0
    #: Huber threshold of the bias fit, in image pixels.
    huber_px: float = 1.0
    #: Image no-data value, if the product has one.
    nodata: float | None = None
    grade: GradeParams = field(default_factory=GradeParams)
    verify: VerifyParams = field(default_factory=VerifyParams)

    def __post_init__(self) -> None:
        if self.tile_px < 64:
            raise ValueError("tile_px must be at least 64")
        if not 0 <= self.tile_overlap_px <= self.tile_px // 4:
            raise ValueError("tile_overlap_px must be 0 to a quarter of tile_px")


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
    matcher: str = "sift"


def open_image(path: str | Path) -> DatasetReader:
    """Open a raw image: it has an RPC, not a geotransform, so GDAL's warning is expected."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return rasterio.open(path)


def gsd_m(model: RpcModel, height: float) -> float:
    """Mean ground size of one image pixel at the scene centre, in metres."""
    lc, sc = model.line_off, model.samp_off
    g = model.image_to_ground([lc, lc + 1.0, lc], [sc, sc, sc + 1.0], [height] * 3)
    if not g.converged.all():
        raise ValueError("the scene centre does not project to the ground")
    k = 111_320.0  # metres per degree of latitude (and of longitude at the equator)
    coslat = math.cos(math.radians(float(g.lat[0])))
    d = [math.hypot((g.lon[i] - g.lon[0]) * k * coslat, (g.lat[i] - g.lat[0]) * k) for i in (1, 2)]
    return 0.5 * (d[0] + d[1])


def _corners(src: DatasetReader, model: RpcModel, heights: list[float]) -> tuple[F64, F64]:
    """Longitude and latitude of the image corners and centre at each of ``heights``."""
    h, w = src.height - 1.0, src.width - 1.0
    line = np.tile([0.0, 0.0, h, h, h / 2], len(heights))
    samp = np.tile([0.0, w, 0.0, w, w / 2], len(heights))
    g = model.image_to_ground(line, samp, np.repeat(heights, 5))
    if not g.converged.all():
        raise ValueError("the image corners do not project to the ground")
    return g.lon, g.lat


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
    win = Window(c0, r0, c1 - c0, r1 - r0)
    return TargetGrid(
        ref.crs, window_transform(win, ref.transform), int(win.width), int(win.height)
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


def _sample(a: F64, x: F64, y: F64) -> F64:
    """Bilinear sample of ``a`` at pixel-centre coordinates (x, y)."""
    h, w = a.shape
    x0 = np.clip(np.floor(x).astype(np.intp), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.intp), 0, h - 2)
    fx, fy = x - x0, y - y0
    top = a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx
    bot = a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx
    out: F64 = top * (1 - fy) + bot * fy
    return out


def collect_tie_points(  # noqa: PLR0917 (the pipeline's inputs)
    src: DatasetReader,
    model: RpcModel,
    heights: HeightService,
    ref: DatasetReader,
    grid: TargetGrid,
    route: JobRoute,
    params: RegisterParams,
) -> TiePoints:
    """Orthorectify, harmonise and match every tile of ``grid``; return the tie points."""
    parts: list[tuple[F64, ...]] = []
    for t in _tiles(grid.width, grid.height, params.tile_px, params.tile_overlap_px):
        win = t.window
        tt = window_transform(win, grid.transform)
        tile = TargetGrid(grid.crs, tt, int(win.width), int(win.height))
        ortho = orthorectify(src, model, heights, tile, nodata=params.nodata)
        if ortho.valid.mean() < 0.1:
            continue
        rt = read_reference(ref, tile)
        ew = ortho.valid.astype(np.float32)
        rw = nodata_weight(rt)
        e, o = harmonise(ortho.values, rt, ew, rw)
        m = route.match_tile(e, o, ew, rw)
        own = t.owns(m.ref_xy[:, 0], m.ref_xy[:, 1])
        if not own.any():
            continue
        eo, rf = m.eo_xy[own], m.ref_xy[own]
        ex, ey, rx, ry = eo[:, 0], eo[:, 1], rf[:, 0], rf[:, 1]
        line = _sample(ortho.line, ex, ey)
        samp = _sample(ortho.samp, ex, ey)
        mx = tt.c + (rx + 0.5) * tt.a
        my = tt.f + (ry + 0.5) * tt.e
        parts.append((line, samp, mx, my, m.score[own]))
    if not parts:
        empty = np.zeros(0)
        return TiePoints(*([empty] * 8))
    line, samp, mx, my, score = (np.concatenate(p) for p in zip(*parts, strict=True))
    lon, lat = rasterio.warp.transform(grid.crs, WGS84, mx, my)
    lon, lat = np.asarray(lon), np.asarray(lat)
    return TiePoints(lon, lat, heights.heights(lon, lat), line, samp, mx, my, score)


def _fit(model: RpcModel, tp: TiePoints, huber_px: float) -> tuple[BiasFit, bool] | None:
    """Affine bias, or shift-only when the affine terms cannot be fixed; None if neither."""
    for order in (BiasOrder.AFFINE, BiasOrder.SHIFT):
        try:
            fit = fit_bias(model, tp.lon, tp.lat, tp.height, tp.line, tp.samp,
                           weights=tp.score, order=order, huber_px=huber_px)  # fmt: skip
        except ValueError:
            continue
        return fit, order is BiasOrder.SHIFT
    return None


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
) -> RegisterResult:
    """Register ``image`` (with RPC ``model``) against the orthophoto ``ortho``.

    ``route`` is "auto" (the default), "cpu" or "gpu", and ``matcher`` one of the route's
    matchers (default: its first); see ``georeg.matching.route``.
    Paths may be strings, for GDAL virtual paths such as ``/vsimem/`` (a ``Path`` would
    turn their slashes into backslashes on Windows).
    """
    dev = device or select_device()
    job = choose_route(dev, route, matcher)
    with open_image(image) as src, rasterio.open(ortho) as ref:
        h0 = model.height_off
        grid = footprint_grid(src, model, ref, h0)
        gsd = gsd_m(model, h0)
        tp = collect_tie_points(src, model, heights, ref, grid, job, params)
        blocks = CheckBlocks.regular(grid, size=params.block_px,
                                     spacing=params.block_spacing_px)  # fmt: skip
        held = blocks.held_out(tp.map_x, tp.map_y, buffer_m=params.buffer_m)
        train = tp.subset(~held)
        fitted = _fit(model, train, params.huber_px) if train.count else None
        fit = ver = None
        shift_only = False
        inputs = GradeInputs.unsolved(vendor_ce90_m, eros_c=eros_c)
        if fitted is not None:
            fit, shift_only = fitted
            family = verifier_family([Family(job.family)])
            if family is not None:
                ver = verify(src, model, heights, ref, blocks, correction=fit.bias,
                             family=family, params=params.verify, device=dev,
                             nodata=params.nodata)  # fmt: skip
            measured = _measure(fit, train, (src.height, src.width), gsd, params.huber_px)
            inputs = dataclasses.replace(
                measured, shift_only=shift_only, vendor_ce90_m=vendor_ce90_m, eros_c=eros_c,
                verifier_ce90_m=ver.ce90_m if ver is not None else None,
            )  # fmt: skip
        return RegisterResult(grade(inputs, params.grade), fit.bias if fit else None,
                              shift_only, train.count, int(held.sum()), ver, gsd,
                              job.route.value, job.matcher)  # fmt: skip


def _measure(
    fit: BiasFit, tp: TiePoints, shape: tuple[int, int], gsd: float, huber_px: float
) -> GradeInputs:
    """The grade inputs the run measures itself; the caller fills in the rest."""
    res = fit.residuals
    inlier = np.isfinite(res).all(axis=1) & (np.hypot(*res.T) <= 3.0 * huber_px)
    line, samp, dl, ds = tp.line[inlier], tp.samp[inlier], res[inlier, 0], res[inlier, 1]
    # The run's own estimate: inlier residual CE90, at least the fit's RMSE as CE90.
    own = check_error(ds * gsd, dl * gsd)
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
        pattern_z=residual_pattern(line, samp, ds, dl, shape).z,
    )
