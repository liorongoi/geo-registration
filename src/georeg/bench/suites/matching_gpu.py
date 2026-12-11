"""GPU-route matcher benchmarks on one 1024 x 1024 tile pair: ALIKED + LightGlue, and
RoMa (skipped without the roma extra and its weights), each with MAGSAC++. They need the
fetched weights (``$GEOREG_WEIGHTS``, see georeg/matching/weights*.toml)."""

from __future__ import annotations

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry.synthetic import shifted_pair
from georeg.matching import roma
from georeg.matching.learned import LearnedModels, LearnedParams, match_tile_learned, weights_root
from georeg.matching.roma import RomaParams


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


def _roma_missing() -> str | None:
    if not roma.installed():
        return "the roma extra: pip install georeg[roma]"
    if weights_root(roma.MANIFEST) is None:
        return f"RoMa's weights under $GEOREG_WEIGHTS (georeg/matching/{roma.MANIFEST})"
    return None


@register(
    "matching.roma_tile",
    "RoMa dense matches and MAGSAC++ affine for one tile pair (GPU route, steep terrain).",
    requires_gpu=True,
    missing=_roma_missing,
)
def roma_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    eo, ref = shifted_pair(size, 3, -5, seed=7)
    model = roma.load(ctx.device)
    params = RomaParams()
    dev = ctx.device.torch_device

    def run() -> object:
        return roma.match_tile_roma(eo, ref, model=model, device=dev, params=params)

    return Workload(run, items=size * size / 1e6, unit="Mpx",
                    params={"tile": size, "samples": params.samples})  # fmt: skip
