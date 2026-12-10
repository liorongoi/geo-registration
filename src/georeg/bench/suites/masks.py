"""Mask benchmarks: the validity raster and tile measures for one 1024 x 1024 tile.

Masks run on the CPU for every tile ahead of the GPU matchers, so they must keep up with
the prefetch pipeline.
"""

from __future__ import annotations

import numpy as np

from georeg.bench.registry import BenchContext, Workload, register
from georeg.preprocess.masks import (
    cloud_weight,
    nodata_weight,
    shadow_weight,
    side_peak_ratio,
    texture_strength,
    validity,
    water_mask,
)


def _tile(ctx: BenchContext) -> tuple[int, np.random.Generator]:
    return (256 if ctx.quick else 1024), np.random.default_rng(5)


@register("masks.validity_tile", "Validity raster for a tile: no-data, cloud, water, shadow.")
def validity_tile(ctx: BenchContext) -> Workload:
    size, rng = _tile(ctx)
    pan = rng.normal(800.0, 200.0, (size, size)).astype(np.float32)
    pan[: size // 8] = 50.0  # a shadowed strip
    green = rng.normal(300.0, 50.0, (size, size)).astype(np.float32)
    nir = rng.normal(400.0, 80.0, (size, size)).astype(np.float32)
    cloud = rng.random((size, size)) > 0.999

    def run() -> object:
        nd = nodata_weight(pan, nodata=0.0, saturation=4095.0)
        valid = nd > 0
        water = (~water_mask(green, nir)).astype(np.float32)
        return validity(nd, cloud_weight(cloud), water, shadow_weight(pan, valid))

    return Workload(run, items=size * size / 1e6, unit="Mpx", params={"tile": size})


@register("masks.tile_measures", "Texture strength and repetitiveness of a tile.")
def tile_measures(ctx: BenchContext) -> Workload:
    size, rng = _tile(ctx)
    pan = rng.normal(800.0, 200.0, (size, size)).astype(np.float32)
    weight = np.ones_like(pan)

    def run() -> object:
        return texture_strength(pan, weight), side_peak_ratio(pan)

    return Workload(run, items=size * size / 1e6, unit="Mpx", params={"tile": size})
