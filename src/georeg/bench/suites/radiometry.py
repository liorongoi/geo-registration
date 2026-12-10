"""Radiometric harmonisation benchmark: one EO tile and one orthophoto tile, 1024 x 1024.

Harmonisation runs on the CPU for every tile pair ahead of the GPU matchers.
"""

from __future__ import annotations

import numpy as np

from georeg.bench.registry import BenchContext, Workload, register
from georeg.preprocess.radiometry import harmonise


@register(
    "radiometry.harmonise_tile",
    "Luminance, percentile stretch, histogram match and CLAHE for an EO/orthophoto pair.",
)
def harmonise_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    rng = np.random.default_rng(6)
    scene = rng.uniform(0.0, 1.0, (size, size)).astype(np.float32)
    eo = (4095.0 * scene**1.8).astype(np.float32)
    rgb = np.stack([(255 * scene).astype(np.uint8)] * 3)
    weight = (rng.random((size, size)) > 0.05).astype(np.float32)

    def run() -> object:
        return harmonise(eo, rgb, weight, weight)

    return Workload(run, items=size * size / 1e6, unit="Mpx", params={"tile": size})
