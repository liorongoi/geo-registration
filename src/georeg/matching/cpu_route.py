"""The CPU route for one tile pair: phase-correlation pre-alignment, then a matcher.

The CPU route (plan, Phase 1) is chosen per job, never mixed with the GPU route inside one
job. Per tile, phase correlation gives the bulk offset; when its peak is clear, the
matcher searches around that offset, otherwise (or when that search finds nothing) around
zero, the RPC's own error. The matcher is guided SIFT (classical family) or CFOG
templates (area family, :mod:`georeg.matching.cfog`), one per job. Learned matchers for
hard tiles come later.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from georeg.geometry._kernels import F32
from georeg.matching.cfog import CfogParams, describe, search
from georeg.matching.classical import (
    SiftParams,
    TileMatches,
    detect_features,
    match_features,
)
from georeg.matching.prealign import PreAlign, prealign


@dataclass(frozen=True, slots=True)
class CpuRouteParams:
    """Settings for the CPU route. Defaults are provisional, to be tuned on the benchmark."""

    sift: SiftParams = field(default_factory=SiftParams)
    cfog: CfogParams = field(default_factory=CfogParams)
    #: Block size for the pre-alignment correlation (1024² tile -> 256² FFT at 4).
    downsample: int = 4
    #: Smallest correlation peak trusted as an offset. Unrelated 1024² synthetic tiles
    #: peak below 0.03; matching tiles with heavy noise still reach about 0.12.
    min_peak: float = 0.08

    def __post_init__(self) -> None:
        if self.downsample < 1:
            raise ValueError("downsample must be >= 1")
        if not 0.0 <= self.min_peak <= 1.0:
            raise ValueError("min_peak must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class CpuTileResult:
    """Tie points of one tile pair and how they were found."""

    matches: TileMatches
    prealign: PreAlign
    #: Whether the matches come from the search around the pre-alignment offset (peak at
    #: or above min_peak and matches found there); else from the search around zero.
    used_offset: bool


def _search(
    pre: PreAlign,
    params: CpuRouteParams,
    run: Callable[[tuple[float, float] | None], TileMatches],
    blind_px: float,
) -> CpuTileResult:
    """Search around the pre-alignment offset when its peak is clear, else (or when that
    finds nothing) blind around zero, the RPC's own error, with radius ``blind_px``.
    ``run(prior)`` matches; a prior of None asks for the blind search."""
    if pre.peak >= params.min_peak:
        matches = run(pre.offset)
        # A wrong but confident offset (an aliased peak on repetitive texture) must not
        # lose a tile that the blind search would match. When the offset is within half
        # the radius, that search covers nearly the same ground: skip it.
        if matches.count or math.hypot(*pre.offset) <= blind_px / 2:
            return CpuTileResult(matches, pre, used_offset=True)
    return CpuTileResult(run(None), pre, used_offset=False)


def match_tile_cpu(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    params: CpuRouteParams = CpuRouteParams(),
) -> CpuTileResult:
    """Tie points between an EO tile and its orthophoto tile on the CPU route, with SIFT.
    Features are detected once and matched around each prior tried."""
    sp = params.sift
    pre = prealign(
        eo, ref, eo_weight, ref_weight, downsample=params.downsample, min_weight=sp.min_weight
    )
    fa, fb = detect_features(eo, eo_weight, sp), detect_features(ref, ref_weight, sp)

    def run(prior: tuple[float, float] | None) -> TileMatches:
        return match_features(fa, fb, params=sp, prior=prior or (0.0, 0.0))

    return _search(pre, params, run, sp.max_shift_px)


def match_tile_cfog(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    params: CpuRouteParams = CpuRouteParams(),
    device: torch.device | str = "cpu",
) -> CpuTileResult:
    """Tie points between an EO tile and its orthophoto tile on the CPU route, with CFOG
    templates on ``device``. The tiles are described once and searched around each prior
    tried."""
    cp = params.cfog
    pre = prealign(
        eo, ref, eo_weight, ref_weight, downsample=params.downsample, min_weight=cp.min_weight
    )
    tiles = describe(eo, ref, eo_weight, ref_weight, params=cp, device=device)
    return _search(pre, params, lambda prior: search(tiles, prior), cp.blind_search_px)
