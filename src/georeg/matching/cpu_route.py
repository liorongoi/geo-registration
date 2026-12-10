"""The CPU route for one tile pair: phase-correlation pre-alignment, then guided SIFT.

The CPU route (plan, Phase 1) is chosen per job, never mixed with the GPU route inside one
job. Per tile, phase correlation gives the bulk offset; when its peak is clear, SIFT
searches around that offset, otherwise around zero (the RPC's own error). Learned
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
        if not 0.0 <= self.min_peak <= 1.0:
            raise ValueError("min_peak must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class CpuTileResult:
    matches: TileMatches
    prealign: PreAlign
    #: Whether SIFT searched around the pre-alignment offset (peak at or above min_peak).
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
    pre = prealign(eo, ref, eo_weight, ref_weight, downsample=params.downsample)
    used = pre.peak >= params.min_peak
    prior = pre.offset if used else (0.0, 0.0)
    matches = sift_match(eo, ref, eo_weight, ref_weight, params=params.sift, prior=prior)
    return CpuTileResult(matches, pre, used)
