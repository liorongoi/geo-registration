"""RoMa dense matching (Edstedt et al., CVPR 2024) for steep terrain on the GPU route.

RoMa matches every pixel through DINOv2 features and a dense warp, so it holds where
template and keypoint matchers lose the scene: steep relief seen from another angle and
date. On the Himalaya pair it gave the only grade A (1.64 m verified, against CFOG's
2.93 m), but it is about twenty times slower than CFOG and no better on flat scenes, so
the pipeline tries it only after CFOG grades B or worse on a steep scene (see
``RegisterParams.steep_fallback_share``).

It is an optional install (``pip install georeg[roma]``: the ``romatch`` package, MIT).
Its weights, RoMa outdoor (MIT) and DINOv2 ViT-L/14 (Apache-2.0), are pinned in
``weights-roma.toml`` and loaded from ``$GEOREG_WEIGHTS`` after their checksums, never
downloaded at run time.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from georeg.compute.device import ComputeDevice
from georeg.geometry._kernels import F32
from georeg.matching.classical import MIN_FIT, TileMatches, fit_local_affine, no_matches, to_u8
from georeg.matching.learned import load_weights, weights_missing

MANIFEST = "weights-roma.toml"


@dataclass(frozen=True, slots=True)
class RomaParams:
    """Settings for RoMa. Defaults are those of the comparison runs on the Mac."""

    #: Matches drawn from the dense warp per tile (RoMa's certainty-balanced sampling).
    samples: int = 4000
    #: Pixels whose validity weight is below this are no-data: no matches there.
    min_weight: float = 0.5
    #: MAGSAC++ residual threshold for the tile's local affine, in pixels.
    ransac_px: float = 1.5
    #: Fewest MAGSAC++ inliers for the tile to give tie points.
    min_inliers: int = 8
    #: Seed of RoMa's random sampling of the warp, so a run repeats exactly.
    seed: int = 0

    def __post_init__(self) -> None:
        if self.samples < 1 or self.ransac_px <= 0.0 or self.min_inliers < MIN_FIT:
            raise ValueError(f"samples and ransac_px must be positive, min_inliers >= {MIN_FIT}")
        if not 0.0 <= self.min_weight <= 1.0:
            raise ValueError("min_weight must be in [0, 1]")


class RomaModel(Protocol):
    """The parts of romatch's matcher used here."""

    def match(self, im_a: Any, im_b: Any, *, device: torch.device) -> tuple[Any, Any]: ...
    def sample(self, warp: Any, certainty: Any, num: int) -> tuple[Any, Any]: ...
    def to_pixel_coordinates(
        self, coords: Any, h_a: int, w_a: int, h_b: int, w_b: int
    ) -> tuple[Any, Any]: ...


def installed() -> bool:
    """Whether the optional ``romatch`` package is installed."""
    return importlib.util.find_spec("romatch") is not None


def missing() -> str | None:
    """What RoMa lacks here (its package or its weights), or None."""
    if not installed():
        return "its optional package: pip install georeg[roma]"
    return weights_missing(MANIFEST)


def load(device: ComputeDevice, root: Path | None = None) -> RomaModel:
    """RoMa outdoor on ``device``, its weights from ``root`` (default ``$GEOREG_WEIGHTS``)
    after their checksums."""
    from romatch import roma_outdoor  # noqa: PLC0415 (optional dependency)

    dev = device.torch_device
    model: RomaModel = roma_outdoor(
        device=dev,
        weights=load_weights("roma-outdoor", root, MANIFEST),
        dinov2_weights=load_weights("dinov2-vitl14", root, MANIFEST),
        use_custom_corr=False,  # a CUDA extension; MPS and CPU have none
        amp_dtype=device.half_dtype if device.is_gpu else torch.float32,
    )
    return model


def match_tile_roma(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    model: RomaModel,
    device: torch.device,
    params: RomaParams = RomaParams(),
) -> TileMatches:
    """Match an EO tile to its orthophoto tile with RoMa, keep matches on valid pixels at
    both ends, and keep the MAGSAC++ inliers; the certainty is the tie point's weight.
    Tiles and weights are as for :func:`~georeg.matching.classical.sift_match`."""
    from PIL import Image  # noqa: PLC0415 (comes with the optional dependency)

    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    a, ma = to_u8(eo, eo_weight, params.min_weight)
    b, mb = to_u8(ref, ref_weight, params.min_weight)
    va, vb = ma.view(bool), mb.view(bool)
    if not (va.any() and vb.any()):
        return no_matches()
    # RoMa resizes and normalises 8-bit RGB images itself.
    ia, ib = (Image.fromarray(x).convert("RGB") for x in (a, b))
    h, w = a.shape
    gpu = [] if device.type == "cpu" else [device.index or 0]
    with torch.inference_mode():
        warp, certainty = model.match(ia, ib, device=device)
        # Seeded here only: the caller's random state is left as it was.
        with torch.random.fork_rng(devices=gpu, device_type=device.type):
            torch.manual_seed(params.seed)
            m, c = model.sample(warp, certainty, num=params.samples)
        ka, kb = model.to_pixel_coordinates(m, h, w, h, w)
        # RoMa puts pixel i's centre at i + 0.5; georeg at i.
        rows = torch.cat([ka.float() - 0.5, kb.float() - 0.5, c.float()[:, None]], dim=1)
    r = rows.cpu().numpy().astype(np.float64)  # one copy back per tile
    lim = np.array([w - 1, h - 1])
    pa = np.clip(np.round(r[:, 0:2]).astype(np.intp), 0, lim)
    pb = np.clip(np.round(r[:, 2:4]).astype(np.intp), 0, lim)
    keep = va[pa[:, 1], pa[:, 0]] & vb[pb[:, 1], pb[:, 0]] & (r[:, 4] > 0.0)
    r = r[keep]
    return fit_local_affine(r[:, 0:2], r[:, 2:4], np.minimum(r[:, 4], 1.0),
                            ransac_px=params.ransac_px, min_inliers=params.min_inliers)  # fmt: skip
