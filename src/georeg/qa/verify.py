"""Independent verification (architecture, "Independent verification"; SRS section 9).

The grade is not final until a check that shares as little as possible with the main
run confirms it:

- **Check blocks fixed before matching.** A regular grid of square blocks on the
  orthophoto grid is held out of the solve: tie points within ``buffer_m`` of a block
  are dropped (``CheckBlocks.held_out``), so the blocks are never seen by the fit.
- **A second orthorectification.** GDAL's RPC transformer, not our own RPC kernel,
  projects each block's pixels into the image (with the refined correction added), and
  OpenCV's ``remap``, not our resampler, reads the image there.
- **A different matcher family.** The displacement of each EO block against the
  orthophoto is measured by a family the main run did not use (``verifier_family``).
- **Measured, not modelled.** The residual is that displacement, in metres, and the
  check error is computed from it alone, never from the solve's residuals.

Heights come from the same height service as the main run: they are input data, and an
error in them is what the check must see, not hide.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, cast

import cv2
import numpy as np
import torch
from numpy.typing import ArrayLike
from rasterio.io import DatasetReader
from rasterio.rpc import RPC
from rasterio.transform import RPCTransformer
from rasterio.windows import Window

from georeg.compute.device import ComputeDevice, select_device
from georeg.geometry._kernels import F32, F64, Bool
from georeg.geometry.height import HeightService
from georeg.geometry.ortho import Band, TargetGrid, ground_coordinates, read_band, read_reference
from georeg.geometry.rpc import RpcModel
from georeg.matching.classical import SiftParams, sift_match
from georeg.matching.phasecorr import phase_correlate
from georeg.parsers.rpc import rpc_to_gdal_metadata
from georeg.preprocess.radiometry import percentile_stretch
from georeg.qa.metrics import CheckError, check_error


class Similarity(StrEnum):
    """What the area family correlates (``VerifyParams.similarity``)."""

    INTENSITY = "intensity"
    EDGES = "edges"


class Family(StrEnum):
    """Matcher families, as the architecture groups them for method diversity."""

    #: Handcrafted features: SIFT with RANSAC.
    CLASSICAL = "classical"
    #: Area-based: phase correlation, NCC, CFOG or HOPC templates.
    AREA = "area"
    #: Learned matchers: SuperPoint + LightGlue, RoMa, ELoFTR.
    LEARNED = "learned"


#: Families the verifier can run, in order of preference.
VERIFIER_FAMILIES: tuple[Family, ...] = (Family.AREA, Family.CLASSICAL)


def verifier_family(used: Collection[Family | str]) -> Family | None:
    """The first family the verifier can run that the main run did not use, else None.

    None means verification is not possible, which caps the grade at B.
    """
    seen = {Family(f) for f in used}
    return next((f for f in VERIFIER_FAMILIES if f not in seen), None)


class ImageCorrection(Protocol):
    """An image-space RPC correction: offsets in pixels at RPC image positions (line,
    samp), which are added to them (the affine bias adjustment has this shape)."""

    def correction(self, model: RpcModel, line: F64, samp: F64) -> tuple[F64, F64]: ...


# ---------------------------------------------------------------- check blocks

#: Smallest block side the matchers can measure, in pixels.
MIN_BLOCK = 16
#: Median absolute deviation to standard deviation, for normal errors.
MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True, slots=True)
class CheckBlocks:
    """A regular grid of square check blocks on a target grid, in its pixels.

    Block (i, j) covers rows ``row0 + i * spacing`` to ``+ size`` and the same in columns.
    """

    grid: TargetGrid
    size: int
    spacing: int
    row0: int
    col0: int
    rows: int
    cols: int

    @classmethod
    def regular(cls, grid: TargetGrid, *, size: int = 256, spacing: int = 1024) -> CheckBlocks:
        """Blocks of ``size`` pixels every ``spacing`` pixels, centred on the grid."""
        if size < MIN_BLOCK or spacing < size:
            raise ValueError(f"size must be at least {MIN_BLOCK} and spacing at least size")
        if grid.transform.b != 0.0 or grid.transform.d != 0.0:
            raise ValueError("check blocks need a north-up grid")
        rows = max((grid.height - size) // spacing + 1, 0)
        cols = max((grid.width - size) // spacing + 1, 0)
        row0 = (grid.height - (rows - 1) * spacing - size) // 2 if rows else 0
        col0 = (grid.width - (cols - 1) * spacing - size) // 2 if cols else 0
        return cls(grid, size, spacing, row0, col0, rows, cols)

    @staticmethod
    def spacing_for(size: int, buffer_px: float, share: float) -> int:
        """The densest spacing at which each ``size`` block and the ``buffer_px`` around it
        (the rounded square :meth:`held_out` marks) cover at most ``share`` of the scene."""
        area = size * size + 4 * size * buffer_px + math.pi * buffer_px * buffer_px
        return math.ceil(math.sqrt(area / share))

    @property
    def windows(self) -> list[Window]:
        s = self.spacing
        return [
            Window(self.col0 + j * s, self.row0 + i * s, self.size, self.size)
            for i in range(self.rows)
            for j in range(self.cols)
        ]

    def centres(self) -> tuple[F64, F64]:
        """Map (x, y) of each block's centre, in the order of :attr:`windows`."""
        t = self.grid.transform
        w = self.windows
        col = np.array([b.col_off + b.width / 2 for b in w], np.float64)
        row = np.array([b.row_off + b.height / 2 for b in w], np.float64)
        return t.c + col * t.a, t.f + row * t.e

    def held_out(self, x: ArrayLike, y: ArrayLike, *, buffer_m: float = 200.0) -> Bool:
        """True for points (map coordinates in the grid's CRS) within ``buffer_m`` of a block.

        These tie points must be dropped from the solve. O(n): on a regular lattice the
        nearest block along each axis is the one whose centre is nearest.
        """
        if buffer_m < 0.0:
            raise ValueError("buffer_m must be non-negative")
        t = self.grid.transform
        xs = np.asarray(x, dtype=np.float64).ravel()
        ys = np.asarray(y, dtype=np.float64).ravel()
        if xs.shape != ys.shape:
            raise ValueError("x and y must have the same size")
        if not (self.rows and self.cols):
            return np.zeros(xs.shape, bool)
        col = (xs - t.c) / t.a
        row = (ys - t.f) / t.e

        def gap_px(p: F64, start: int, count: int) -> F64:
            centre0 = start + self.size / 2
            k = np.clip(np.rint((p - centre0) / self.spacing), 0, count - 1)
            return np.maximum(np.abs(p - (centre0 + k * self.spacing)) - self.size / 2, 0.0)

        dx = gap_px(col, self.col0, self.cols) * abs(t.a)
        dy = gap_px(row, self.row0, self.rows) * abs(t.e)
        with np.errstate(invalid="ignore"):
            out: Bool = np.hypot(dx, dy) <= buffer_m
        return out


# ---------------------------------------------------------------- second ortho path


def gdal_ortho(
    src: DatasetReader,
    model: RpcModel,
    correction: ImageCorrection | None,
    heights: HeightService,
    grids: Sequence[TargetGrid],
    *,
    band: Band = 1,
    nodata: float | None = None,
) -> list[F32]:
    """Orthorectify each of ``grids`` through GDAL's RPC transformer and OpenCV's remap.

    The verifier's own path: it shares neither the RPC evaluation nor the resampling
    with ``geometry.ortho``. Returns float32 arrays, NaN where the image does not cover
    the pixel or holds no data (bilinear needs all four neighbours).
    """
    rpc = RPC.from_gdal(rpc_to_gdal_metadata(model))
    with RPCTransformer(rpc, RPC_PIXEL_ERROR_THRESHOLD=0.001) as tr:
        return [_ortho_one(src, model, correction, heights, g, tr, band, nodata) for g in grids]


def _ortho_one(  # noqa: PLR0917 (private helper of gdal_ortho)
    src: DatasetReader,
    model: RpcModel,
    correction: ImageCorrection | None,
    heights: HeightService,
    grid: TargetGrid,
    tr: RPCTransformer,
    band: Band,
    nodata: float | None,
) -> F32:
    # The grid-to-geographic lattice is map projection, not RPC: sharing it costs no
    # independence, and it is exact to far below a pixel.
    lon, lat = ground_coordinates(grid)
    h = heights.heights(lon, lat)
    # np.positive is a no-op ufunc, so rowcol keeps the fractions.
    rows, cols = tr.rowcol(lon.ravel(), lat.ravel(), zs=h.ravel(), op=np.positive)
    # GDAL reports pixel corners; the RPC convention has pixel centres at integers.
    line = np.asarray(rows, dtype=np.float64).reshape(lon.shape) - 0.5
    samp = np.asarray(cols, dtype=np.float64).reshape(lon.shape) - 0.5
    if correction is not None:
        dl, ds = correction.correction(model, line, samp)
        line, samp = line + dl, samp + ds
    ok = np.isfinite(line) & np.isfinite(samp)
    fl, fs = line[ok], samp[ok]
    r0 = max(math.floor(fl.min()) - 1, 0) if fl.size else 0
    c0 = max(math.floor(fs.min()) - 1, 0) if fs.size else 0
    r1 = min(math.ceil(fl.max()) + 2, src.height) if fl.size else 0
    c1 = min(math.ceil(fs.max()) + 2, src.width) if fs.size else 0
    if r1 <= r0 or c1 <= c0:
        return np.full(lon.shape, np.nan, np.float32)
    img = read_band(src, band, Window(c0, r0, c1 - c0, r1 - r0), nodata=nodata)
    # Maps relative to the window keep float32 precision far below 0.01 px. Past the
    # outer pixel centres the NaN border enters the interpolation, so those are NaN.
    mx = np.where(ok, samp - c0, -1.0).astype(np.float32)
    my = np.where(ok, line - r0, -1.0).astype(np.float32)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=math.nan)  # fmt: skip
    return cast(F32, out)


# ---------------------------------------------------------------- block displacement


@dataclass(frozen=True, slots=True)
class VerifyParams:
    """Verifier thresholds. Defaults are provisional, to be tuned on the benchmark."""

    #: A block needs at least this share of valid pixels in both rasters.
    min_valid: float = 0.9
    #: Area family: what is correlated (``Similarity``). "edges" compares gradient magnitude, which
    #: ignores brightness, contrast and contrast reversal between sensors and years;
    #: "intensity" compares grey values. On synthetic cross-sensor pairs (tone curve,
    #: partly reversed contrast, changed fields, blur) intensity accepted wrong peaks on
    #: most blocks it measured, edges on almost none, and measured 2-3 times more blocks.
    similarity: Similarity = Similarity.EDGES
    #: Area family: least normalised cross-correlation at the refined peak, for
    #: intensity and for edges (gradient magnitudes correlate lower on the same ground);
    #: ``ncc_floor`` picks the one for ``similarity``.
    min_ncc: float = 0.7
    min_ncc_edges: float = 0.4
    #: Area family: the NCC search reaches this far, in pixels, around the phase
    #: correlation's estimate.
    refine_px: int = 3
    #: SIFT: least inliers to accept a block.
    min_matches: int = 8
    #: Verification counts as possible only when at least this share of the usable check
    #: blocks (with data in both rasters) was measured and kept, or at least
    #: ``enough_kept`` blocks were; otherwise a few easy blocks could stand for the scene.
    min_measured: float = 0.5
    #: Kept blocks that are enough whatever their share: the CE90 estimate's confidence
    #: rests on how many blocks it has, so 50 pin it well even under half of a large
    #: cross-sensor scene (Lior's choice, Phase 1).
    enough_kept: int = 50
    #: And at least this many blocks must be kept, so a few blocks cannot stand for a
    #: mostly masked scene.
    min_blocks: int = 5
    #: A block whose residual is further from the median residual than ``outlier_mad``
    #: robust standard deviations (1.4826 MAD), and more than ``outlier_floor_m``, is a
    #: false match (repetitive texture: orchards, field grids) and is not counted. The
    #: floor is the accuracy target (the CLI sets it to the mission's), so a residual
    #: within it is never called false.
    outlier_mad: float = 5.0
    outlier_floor_m: float = 3.0
    #: More rejected than this share of the measured blocks is not a few false matches
    #: but a region the correction misses: verification is then not possible.
    max_rejected: float = 0.25
    sift: SiftParams = field(default_factory=SiftParams)

    def __post_init__(self) -> None:
        if self.refine_px < 1:
            raise ValueError("refine_px must be at least 1")
        object.__setattr__(self, "similarity", Similarity(self.similarity))
        if not (-1.0 <= self.min_ncc <= 1.0 and -1.0 <= self.min_ncc_edges <= 1.0):
            raise ValueError("min_ncc and min_ncc_edges must be in [-1, 1]")
        if not 0.0 < self.min_measured <= 1.0:
            raise ValueError("min_measured must be in (0, 1]")
        if self.min_blocks < 1 or self.outlier_mad <= 0.0 or self.outlier_floor_m < 0.0:
            raise ValueError("min_blocks, outlier_mad and outlier_floor_m must be positive")
        if self.enough_kept < 1:
            raise ValueError("enough_kept must be at least 1 (min_blocks still applies)")
        if not 0.0 <= self.max_rejected <= 1.0:
            raise ValueError("max_rejected must be in [0, 1]")

    @property
    def ncc_floor(self) -> float:
        """The NCC threshold for ``similarity``."""
        return self.min_ncc_edges if self.similarity == Similarity.EDGES else self.min_ncc


#: Pixels of an edge image that a NaN pixel reaches through the blur and the Sobel.
_EDGE_REACH = 4


def _edges(a: F32) -> F32:
    """Gradient magnitude after a light blur: the structure of a block, not its tones.

    NaN pixels (no data, up to ``1 - min_valid``) are filled for the filters, and the
    edge pixels they reach are then set to the mean edge, so a hole's rim, which only
    one raster has, does not become the strongest structure in the block.
    """
    b = cv2.GaussianBlur(_filled(a), (0, 0), 1.0)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    out = cast(F32, cv2.magnitude(gx, gy))
    hole = ~np.isfinite(a)
    if hole.any():
        from georeg.preprocess.masks import dilate  # noqa: PLC0415 (layering)

        near = dilate(hole, _EDGE_REACH)
        if not near.all():
            out[near] = out[~near].mean()
    return out


def _filled(a: F32) -> F32:
    """NaN replaced by the mean of the finite pixels, so the FFT sees no edges."""
    finite = np.isfinite(a)
    out: F32 = np.where(finite, a, a[finite].mean() if finite.any() else 0.0).astype(np.float32)
    return out


def _parabola(left: float, centre: float, right: float) -> float:
    """Sub-pixel offset of a peak from its two neighbours, in (-0.5, 0.5)."""
    d = left - 2.0 * centre + right
    return 0.5 * (left - right) / d if d < 0.0 else 0.0


def _ncc_refine(eo: F32, ref: F32, coarse: F64, params: VerifyParams) -> F64 | None:
    """(dx, dy) to a few hundredths of a pixel: NCC of the reference block's interior
    over the EO block, around ``coarse``, with a parabola through the peak on each axis.

    Phase correlation alone is biased by up to half a pixel on smooth, resampled imagery,
    which is a sixth of the 3 m target; normalised cross-correlation is smooth near its
    peak, so the parabola is accurate there. A shift too large for the margin (a quarter
    of the block) keeps the phase correlation's estimate: half a pixel does not matter
    there, and dropping the block would hide the worst errors.
    """
    h, w = ref.shape
    my, mx, r = h // 4, w // 4, params.refine_px
    cx, cy = round(coarse[0]), round(coarse[1])
    y0, x0 = my + cy - r, mx + cx - r
    th, tw = h - 2 * my, w - 2 * mx
    if y0 < 0 or x0 < 0 or y0 + th + 2 * r > h or x0 + tw + 2 * r > w:
        return coarse
    score = cv2.matchTemplate(
        eo[y0 : y0 + th + 2 * r, x0 : x0 + tw + 2 * r],
        ref[my : my + th, mx : mx + tw],
        cv2.TM_CCOEFF_NORMED,
    )
    _, best, _, (ix, iy) = cv2.minMaxLoc(score)
    if best < params.ncc_floor or not (0 < ix < 2 * r and 0 < iy < 2 * r):
        return None  # weak, or the peak sits on the search edge
    fx = _parabola(score[iy, ix - 1], score[iy, ix], score[iy, ix + 1])
    fy = _parabola(score[iy - 1, ix], score[iy, ix], score[iy + 1, ix])
    return np.array([x0 + ix + fx - mx, y0 + iy + fy - my])


def _usable(eo: F32, ref: F32, params: VerifyParams) -> bool:
    """A block pair can be measured: same shape, big enough, enough valid pixels in both."""
    return bool(
        eo.shape == ref.shape
        and min(eo.shape) >= MIN_BLOCK
        and np.isfinite(eo).mean() >= params.min_valid
        and np.isfinite(ref).mean() >= params.min_valid
    )


def outliers(residuals_m: F64, params: VerifyParams = VerifyParams()) -> Bool:
    """True for measured blocks whose residual (metres) is far from the others' (false matches).

    Robust: distances to the median residual against 1.4826 times their median (MAD).
    Needs three measured blocks; fewer reject nothing. ``max_rejected`` in ``verify``
    keeps this from hiding a region the correction misses.
    """
    ok = np.isfinite(residuals_m).all(axis=1)
    out = np.zeros(len(residuals_m), bool)
    if ok.sum() < 3:
        return out
    r = residuals_m[ok]
    d = np.hypot(*(r - np.median(r, axis=0)).T)
    limit = max(params.outlier_mad * MAD_TO_SIGMA * float(np.median(d)), params.outlier_floor_m)
    out[ok] = d > limit
    return out


def block_shifts(
    eo: Sequence[F32],
    ref: Sequence[F32],
    family: Family,
    params: VerifyParams = VerifyParams(),
    device: ComputeDevice | None = None,
) -> F64:
    """(n, 2) displacement (dx, dy) in pixels of each EO block against its reference block.

    ``eo[k]`` shows the ground of ``ref[k]`` at ``ref`` position minus the displacement:
    ``eo[y, x] ~= ref[y - dy, x - dx]``. Rows are NaN where the block could not be
    measured (smaller than ``MIN_BLOCK``, too few valid pixels, no clear peak or too few
    matches). The area family's batched FFT runs on ``device`` (default: the best one).
    """
    if len(eo) != len(ref):
        raise ValueError("eo and ref must hold the same number of blocks")
    out = np.full((len(eo), 2), np.nan)
    usable = [k for k, (a, b) in enumerate(zip(eo, ref, strict=True)) if _usable(a, b, params)]
    if not usable:
        return out
    if family == Family.AREA:
        edges = params.similarity == Similarity.EDGES
        prep = _edges if edges else _filled
        filled_eo = [prep(eo[k]) for k in usable]
        filled_ref = [prep(ref[k]) for k in usable]
        # Coarse: phase correlation, all blocks in one batched FFT. A light blur keeps
        # the whitening from weighting resampling noise at the highest frequencies
        # (edges are already blurred).
        both = filled_ref + filled_eo
        blur = both if edges else [cv2.GaussianBlur(a, (0, 0), 1.0) for a in both]
        n = len(usable)
        dev = (device or select_device()).torch_device
        batch = torch.from_numpy(np.stack(blur)).to(dev)
        res = phase_correlate(batch[:n], batch[n:])
        coarse = res.shift.cpu().numpy().astype(np.float64)[:, ::-1]  # (dy, dx) -> (dx, dy)
        for i, k in enumerate(usable):
            fine = _ncc_refine(filled_eo[i], filled_ref[i], coarse[i], params)
            if fine is not None:
                out[k] = fine
    elif family == Family.CLASSICAL:
        for k in usable:
            # SIFT takes harmonised tiles in [0, 1]; NaN pixels are masked out.
            a, b = percentile_stretch(eo[k]), percentile_stretch(ref[k])
            tm = sift_match(a, b, params=params.sift)
            if tm.count >= params.min_matches:
                out[k] = np.median(tm.eo_xy - tm.ref_xy, axis=0)
    else:
        raise ValueError(f"the verifier cannot run the {family} family yet")
    return out


# ---------------------------------------------------------------- verify


@dataclass(frozen=True, slots=True)
class VerifyResult:
    family: Family
    #: (n_blocks, 2) residual (east, north) in metres: where the corrected RPC puts the
    #: ground relative to the orthophoto. NaN rows were not measured; rows flagged in
    #: ``rejected`` are false matches, left out of ``error``.
    residuals_m: F64
    #: Check error in metres over the measured blocks that are not outliers.
    error: CheckError
    #: Enough usable blocks were measured and kept (``min_blocks``, and ``min_measured``
    #: or ``enough_kept``) and few were rejected (``max_rejected``) for the check error
    #: to stand for the scene.
    #: When False, verification is not possible.
    possible: bool
    #: (n_blocks,) measured blocks rejected as false matches (``outliers``).
    rejected: Bool
    #: (n_blocks,) blocks with data in both rasters: the base of ``min_measured``.
    usable_mask: Bool

    @property
    def usable(self) -> int:
        """Blocks with data in both rasters."""
        return int(self.usable_mask.sum())

    @property
    def measured(self) -> int:
        """Blocks measured, kept or rejected."""
        return self.error.n + int(self.rejected.sum())

    @property
    def ce90_m(self) -> float | None:
        """The grade's verifier CE90: None when verification was not possible."""
        return self.error.ce90 if self.possible else None

    def within(self, mask: Bool, params: VerifyParams) -> VerifyResult:
        """The check restricted to the blocks in ``mask`` (for example those in an area of
        interest), with its error and possibility recomputed there. False matches stay
        as the whole check flagged them."""
        res, rej, usable = self.residuals_m[mask], self.rejected[mask], self.usable_mask[mask]
        return VerifyResult.summarise(self.family, res, rej, usable, params)

    @classmethod
    def summarise(
        cls, family: Family, residuals_m: F64, rejected: Bool, usable: Bool, params: VerifyParams
    ) -> VerifyResult:
        """The check from per-block residuals: its error over the kept blocks, and whether
        it is possible (:func:`check_possible`)."""
        kept = residuals_m[~rejected]
        err = check_error(kept[:, 0], kept[:, 1])
        possible = check_possible(err.n, int(rejected.sum()), int(usable.sum()), params)
        return cls(family, residuals_m, err, possible, rejected, usable)


def verify(
    src: DatasetReader,
    model: RpcModel,
    heights: HeightService,
    ref: DatasetReader,
    blocks: CheckBlocks,
    *,
    correction: ImageCorrection | None,
    family: Family,
    params: VerifyParams = VerifyParams(),
    device: ComputeDevice | None = None,
    nodata: float | None = None,
    band: Band = 1,
) -> VerifyResult:
    """Measure the corrected RPC's error on the held-out check blocks.

    ``nodata`` is the image's no-data value when its file does not declare it, and
    ``band`` the image band to measure (see :data:`georeg.geometry.ortho.Band`).

    ``ref`` is the orthophoto; ``blocks`` lie on its grid or on a pixel-aligned window of
    it (such as the image footprint). Each block is orthorectified
    by ``gdal_ortho`` and its displacement against the orthophoto measured by ``family``.
    """
    grid = blocks.grid
    windows = blocks.windows
    subs = [grid.window(w) for w in windows]
    rf = [read_reference(ref, s) for s in subs]
    eo = gdal_ortho(src, model, correction, heights, subs, band=band, nodata=nodata)
    shifts = block_shifts(eo, rf, family, params, device)
    t = grid.transform
    # Pixels to metres on a north-up grid: t.a > 0 east per column, t.e < 0 north per row.
    res_m = shifts * np.array([t.a, t.e])
    usable = np.array([_usable(a, b, params) for a, b in zip(eo, rf, strict=True)], bool)
    return VerifyResult.summarise(family, res_m, outliers(res_m, params), usable, params)


def check_possible(kept: int, rejected: int, usable: int, params: VerifyParams) -> bool:
    """Whether ``kept`` check blocks (of ``usable``, after ``rejected`` false matches) are
    enough for their CE90 to stand for the scene."""
    share = kept >= params.min_measured * usable or kept >= params.enough_kept
    return (
        kept >= params.min_blocks and share and rejected <= params.max_rejected * (kept + rejected)
    )
