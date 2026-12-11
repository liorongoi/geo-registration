"""GPU-route matcher benchmarks on one 1024 x 1024 tile pair: ALIKED + LightGlue and
MAGSAC++ (needs the fetched weights, ``$GEOREG_WEIGHTS``, see georeg/matching/weights.toml),
and SuperPoint's keypoints and descriptors (random weights)."""

from __future__ import annotations

import numpy as np
import torch

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry.synthetic import shifted_pair
from georeg.matching.learned import LearnedModels, LearnedParams, match_tile_learned
from georeg.matching.superpoint import SuperPoint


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


@register(
    "matching.superpoint_detect",
    "SuperPoint keypoints and descriptors for an EO and an orthophoto tile (job device).",
)
def superpoint_detect(ctx: BenchContext) -> Workload:
    # Random weights: the cost does not depend on them, and the released ones are not in
    # the default bundle. Threshold 0 keeps max_keypoints per tile, the worst case.
    size = 256 if ctx.quick else 1024
    eo, ref = shifted_pair(size, 3, -5, seed=7)
    torch.manual_seed(0)
    dev = ctx.device.torch_device
    net = SuperPoint(threshold=0.0).eval().to(dev)
    x = torch.from_numpy(np.stack([eo, ref]))[:, None].to(dev)

    def run() -> object:
        with (
            torch.inference_mode(),
            torch.autocast(dev.type, dtype=ctx.device.half_dtype, enabled=ctx.device.is_gpu),
        ):
            return net(x)

    return Workload(run, items=2 * size * size / 1e6, unit="Mpx",
                    params={"tile": size, "keypoints": net.max_keypoints})  # fmt: skip
