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
from dataclasses import dataclass, field

import numpy as np
import torch

from georeg.geometry._kernels import F32
from georeg.matching.cfog import CfogParams, cfog_match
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


def match_tile_cpu(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    params: CpuRouteParams = CpuRouteParams(),
) -> CpuTileResult:
    """Tie points between an EO tile and its orthophoto tile on the CPU route."""
    sp = params.sift
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    pre = prealign(
        eo, ref, eo_weight, ref_weight, downsample=params.downsample, min_weight=sp.min_weight
    )
    fa, fb = detect_features(eo, eo_weight, sp), detect_features(ref, ref_weight, sp)
    if pre.peak >= params.min_peak:
        matches = match_features(fa, fb, params=sp, prior=pre.offset)
        # A wrong but confident offset (an aliased peak on repetitive texture) must not
        # lose a tile that the search around zero would match. When the offset is within
        # half the radius, that search covers nearly the same ground: skip it.
        if matches.count or math.hypot(*pre.offset) <= sp.max_shift_px / 2:
            return CpuTileResult(matches, pre, used_offset=True)
    return CpuTileResult(match_features(fa, fb, params=sp), pre, used_offset=False)


def match_tile_cfog(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    params: CpuRouteParams = CpuRouteParams(),
    device: torch.device | str = "cpu",
) -> CpuTileResult:
    """Tie points between an EO tile and its orthophoto tile with CFOG templates, searched
    as :func:`match_tile_cpu` searches with SIFT. The templates run on ``device``."""
    cp = params.cfog
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    pre = prealign(
        eo, ref, eo_weight, ref_weight, downsample=params.downsample,
        min_weight=params.sift.min_weight,
    )  # fmt: skip

    def run(prior: tuple[float, float] | None) -> TileMatches:
        return cfog_match(eo, ref, eo_weight, ref_weight, params=cp, prior=prior, device=device)

    if pre.peak >= params.min_peak:
        matches = run(pre.offset)
        # As for SIFT: a confident but wrong offset must not lose the tile, unless the
        # blind search would cover nearly the same ground.
        if matches.count or math.hypot(*pre.offset) <= cp.blind_search_px / 2:
            return CpuTileResult(matches, pre, used_offset=True)
    return CpuTileResult(run(None), pre, used_offset=False)
