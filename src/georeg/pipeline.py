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

import math
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path

import cv2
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
from georeg.geometry.ortho import WGS84, TargetGrid, orthorectify
from georeg.geometry.rpc import RpcModel
from georeg.matching.route import JobRoute, choose_route
from georeg.preprocess.masks import nodata_weight
from georeg.preprocess.radiometry import harmonise
from georeg.qa.grade import GradeInputs, GradeParams, GradeResult, grade
from georeg.qa.metrics import (
    CE90_PER_SIGMA,
    Coverage,
    check_error,
    coverage,
    residual_pattern,
)
from georeg.qa.verify import (
    CheckBlocks,
    Family,
    VerifyParams,
    VerifyResult,
    read_reference,
    verifier_family,
    verify,
)


@dataclass(frozen=True, slots=True)
class RegisterParams:
    """Pipeline settings. Defaults are provisional, to be tuned on the benchmark."""

    #: Matching tile side on the orthophoto grid, in pixels.
    tile_px: int = 1024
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


def footprint_grid(
    src: DatasetReader, model: RpcModel, ref: DatasetReader, height: float
) -> TargetGrid:
    """The window of the orthophoto grid under the image, at ``height``."""
    h, w = src.height, src.width
    line = np.array([0.0, 0.0, h - 1.0, h - 1.0, (h - 1) / 2])
    samp = np.array([0.0, w - 1.0, 0.0, w - 1.0, (w - 1) / 2])
    g = model.image_to_ground(line, samp, np.full(5, height))
    if not g.converged.all():
        raise ValueError("the image corners do not project to the ground")
    x, y = rasterio.warp.transform(WGS84, ref.crs, g.lon, g.lat)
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


def _tiles(width: int, height: int, size: int) -> list[tuple[Window, int, int]]:
    """Tiles of at most ``size`` covering the grid, each with its first new column and row.

    The last row and column end at the grid's edge, so a remainder narrower than a tile
    overlaps the previous tile rather than being dropped; matches in the overlap were
    already found by the previous tile and are skipped, so no point counts twice.
    """

    def starts(n: int) -> list[tuple[int, int]]:
        if n <= size:
            return [(0, 0)]
        first = list(range(0, n - size, size))
        return [(s, 0) for s in first] + [(n - size, first[-1] + size - (n - size))]

    return [(Window(c, r, min(size, width), min(size, height)), new_c, new_r)
            for r, new_r in starts(height) for c, new_c in starts(width)]  # fmt: skip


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
    for win, new_c, new_r in _tiles(grid.width, grid.height, params.tile_px):
        tt = window_transform(win, grid.transform)
        tile = TargetGrid(grid.crs, tt, int(win.width), int(win.height))
        ortho = orthorectify(src, model, heights, tile)
        if ortho.valid.mean() < 0.1:
            continue
        rt = read_reference(ref, tile)
        ew = nodata_weight(ortho.values, nodata=params.nodata)
        if params.nodata is not None:  # bilinear pixels next to no-data blend with it
            ew = np.asarray(cv2.erode(ew, np.ones((3, 3), np.uint8)), np.float32)
        rw = nodata_weight(rt)
        e, o = harmonise(ortho.values, rt, ew, rw)
        m = route.match_tile(e, o, ew, rw)
        rx, ry = m.ref_xy[:, 0], m.ref_xy[:, 1]
        new = (rx >= new_c - 0.5) & (ry >= new_r - 0.5)
        if not new.any():
            continue
        ex, ey, rx, ry = m.eo_xy[new, 0], m.eo_xy[new, 1], rx[new], ry[new]
        line = _sample(ortho.line, ex, ey)
        samp = _sample(ortho.samp, ex, ey)
        mx = tt.c + (rx + 0.5) * tt.a
        my = tt.f + (ry + 0.5) * tt.e
        parts.append((line, samp, mx, my, m.score[new]))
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
    image: Path,
    ortho: Path,
    heights: HeightService,
    model: RpcModel,
    *,
    vendor_ce90_m: float,
    eros_c: bool = False,
    params: RegisterParams = RegisterParams(),
    device: ComputeDevice | None = None,
    route: str | None = None,
) -> RegisterResult:
    """Register ``image`` (with RPC ``model``) against the orthophoto ``ortho``.

    ``route`` is "auto" (the default), "cpu" or "gpu"; see ``georeg.matching.route``.
    """
    dev = device or select_device()
    job = choose_route(dev, route)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        src = rasterio.open(image)
    with src, rasterio.open(ortho) as ref:
        h0 = model.height_off
        grid = footprint_grid(src, model, ref, h0)
        gsd = gsd_m(model, h0)
        tp = collect_tie_points(src, model, heights, ref, grid, job, params)
        blocks = CheckBlocks.regular(grid, size=params.block_px,
                                     spacing=params.block_spacing_px)  # fmt: skip
        held = blocks.held_out(tp.map_x, tp.map_y, buffer_m=params.buffer_m)
        train = tp.subset(~held)
        fitted = _fit(model, train, params.huber_px) if train.count else None
        if fitted is None:
            g = grade(_unsolved(vendor_ce90_m, eros_c), params.grade)
            return RegisterResult(g, None, False, train.count, int(held.sum()), None, gsd,
                                  job.route.value)  # fmt: skip
        fit, shift_only = fitted
        family = verifier_family([Family(job.family)])
        ver = None
        if family is not None:
            ver = verify(src, model, heights, ref, blocks, correction=fit.bias, family=family,
                         params=params.verify, device=dev)  # fmt: skip
        g = grade(_inputs(fit, shift_only, train, src, gsd, ver, vendor_ce90_m, eros_c, params),
                  params.grade)  # fmt: skip
        return RegisterResult(g, fit.bias, shift_only, train.count, int(held.sum()), ver, gsd,
                              job.route.value)  # fmt: skip


def _unsolved(vendor_ce90_m: float, eros_c: bool) -> GradeInputs:
    return GradeInputs(False, None, 0.0, Coverage(0, 16, 0.0), False, 0.0, vendor_ce90_m, 0.0,
                       eros_c)  # fmt: skip


def _inputs(  # noqa: PLR0917 (gathers the grade's inputs)
    fit: BiasFit,
    shift_only: bool,
    tp: TiePoints,
    src: DatasetReader,
    gsd: float,
    ver: VerifyResult | None,
    vendor_ce90_m: float,
    eros_c: bool,
    params: RegisterParams,
) -> GradeInputs:
    res = fit.residuals
    inlier = np.isfinite(res).all(axis=1) & (np.hypot(*res.T) <= 3.0 * params.huber_px)
    shape = (src.height, src.width)
    cov = coverage(tp.line[inlier], tp.samp[inlier], shape)
    pat = residual_pattern(tp.line[inlier], tp.samp[inlier], res[inlier, 1], res[inlier, 0], shape)
    # The run's own estimate: inlier residual CE90, at least the fit's RMSE as CE90.
    own = check_error(res[inlier, 1] * gsd, res[inlier, 0] * gsd)
    est = own.ce90 if own.n else math.inf
    if math.isfinite(fit.rmse_px):
        est = max(est, CE90_PER_SIGMA * fit.rmse_px * gsd)  # rmse_px is per axis
    # Correction size at the scene centre, where the normalised image coordinates are 0.
    correction = math.hypot(fit.bias.line[0], fit.bias.samp[0]) * gsd
    return GradeInputs(
        solved=True,
        verifier_ce90_m=ver.ce90_m if ver is not None else None,
        estimated_ce90_m=est if math.isfinite(est) else 1e9,
        coverage=cov,
        shift_only=shift_only,
        correction_m=correction,
        vendor_ce90_m=vendor_ce90_m,
        pattern_z=pat.z,
        eros_c=eros_c,
    )
