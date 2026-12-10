"""CPU-route matcher benchmark: SIFT plus per-tile MAGSAC++ on one 1024 x 1024 tile pair.

The CPU route (plan, Phase 1) is measured on the Windows VMs with 8 and 16 threads; this is
the classical step of it.
"""

from __future__ import annotations

import cv2

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry.synthetic import texture
from georeg.matching.classical import sift_match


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
