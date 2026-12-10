"""The CPU route for one tile pair: phase-correlation pre-alignment, then guided SIFT.

The CPU route (plan, Phase 1) is chosen per job, never mixed with the GPU route inside one
job. Per tile, phase correlation gives the bulk offset; when its peak is clear, SIFT
searches around that offset, otherwise (or when that search finds nothing) around zero,
the RPC's own error. Learned
matchers for hard tiles come later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from georeg.geometry._kernels import F32
from georeg.matching.classical import SiftParams, TileMatches, sift_match
from georeg.matching.prealign import PreAlign, prealign


@dataclass(frozen=True, slots=True)
class CpuRouteParams:
    """Settings for the CPU route. Defaults are provisional, to be tuned on the benchmark."""

    sift: SiftParams = field(default_factory=SiftParams)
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
    pre = prealign(
        eo, ref, eo_weight, ref_weight, downsample=params.downsample, min_weight=sp.min_weight
    )
    if pre.peak >= params.min_peak:
        matches = sift_match(eo, ref, eo_weight, ref_weight, params=sp, prior=pre.offset)
        if matches.count:
            return CpuTileResult(matches, pre, used_offset=True)
        # A wrong but confident offset (an aliased peak on repetitive texture) must not
        # lose a tile that the plain search around zero would match.
    matches = sift_match(eo, ref, eo_weight, ref_weight, params=sp)
    return CpuTileResult(matches, pre, used_offset=False)
