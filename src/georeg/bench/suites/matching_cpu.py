"""CPU-route matcher benchmarks on one 1024 x 1024 tile pair: SIFT with MAGSAC++,
phase-correlation pre-alignment, and the two together.

The CPU route (plan, Phase 1) is measured on the Windows VMs with 8 and 16 threads; this is
the classical step of it.
"""

from __future__ import annotations

import cv2

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry._kernels import F32
from georeg.geometry.synthetic import texture
from georeg.matching.classical import sift_match
from georeg.matching.cpu_route import match_tile_cpu
from georeg.matching.prealign import prealign


@register("matching.sift_tile", "SIFT, ratio test and MAGSAC++ affine for one tile pair (CPU).")
def sift_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    big = texture((size + 64, size + 64), seed=7)
    eo = big[32 : 32 + size, 32 : 32 + size]
    ref = big[37 : 37 + size, 29 : 29 + size]  # a (3, -5) px offset

    def run() -> object:
        return sift_match(eo, ref)

    return Workload(
        run,
        items=size * size / 1e6,
        unit="Mpx",
        params={"tile": size, "threads": cv2.getNumThreads()},
    )


def _offset_pair(size: int) -> tuple[F32, F32]:
    """EO and orthophoto tiles with orthophoto position = EO position + offset, beyond
    SIFT's 32 px search radius: (141, -57) px on a full tile and (45, -38) px on a quick
    one, whose pre-alignment finds shifts only up to 128 px (half of 256 / 4, times 4)."""
    dx, dy = (141, -57) if size >= 1024 else (45, -38)
    big = texture((size + 320, size + 320), seed=7)
    eo = big[160 : 160 + size, 160 : 160 + size]
    ref = big[160 - dy : 160 - dy + size, 160 - dx : 160 - dx + size]
    return eo, ref


@register("matching.prealign_tile", "Phase-correlation pre-alignment of one tile pair (CPU).")
def prealign_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    eo, ref = _offset_pair(size)

    def run() -> object:
        return prealign(eo, ref)

    return Workload(run, items=size * size / 1e6, unit="Mpx", params={"tile": size})


@register("matching.cpu_route_tile", "CPU route for one tile pair: pre-alignment and SIFT.")
def cpu_route_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    eo, ref = _offset_pair(size)

    def run() -> object:
        return match_tile_cpu(eo, ref)

    return Workload(
        run,
        items=size * size / 1e6,
        unit="Mpx",
        params={"tile": size, "threads": cv2.getNumThreads()},
    )
