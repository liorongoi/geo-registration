"""GPU-route matcher benchmark: ALIKED + LightGlue and MAGSAC++ on one 1024 x 1024 tile
pair. Needs the fetched weights (``$GEOREG_WEIGHTS``, see georeg/matching/weights.toml)."""

from __future__ import annotations

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry.synthetic import shifted_pair
from georeg.matching.learned import LearnedModels, LearnedParams, match_tile_learned


@register(
    "matching.learned_tile",
    "ALIKED keypoints, LightGlue and MAGSAC++ affine for one tile pair (GPU route).",
    requires_gpu=True,
)
def learned_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    eo, ref = shifted_pair(size, 3, -5, seed=7)
    params = LearnedParams()
    models = LearnedModels.load(ctx.device, params=params)

    def run() -> object:
        return match_tile_learned(eo, ref, models=models, params=params)

    return Workload(run, items=size * size / 1e6, unit="Mpx",
                    params={"tile": size, "keypoints": params.max_keypoints})  # fmt: skip
