"""Learned matching for the GPU route: ALIKED keypoints matched by LightGlue.

ALIKED (BSD-3-Clause) and LightGlue (Apache-2.0) run through kornia. SuperPoint, the
usual partner of LightGlue, is left out: its weights are for non-commercial research only.

The weights are never downloaded at run time. ``weights.toml`` (next to this module)
pins each file's URL, size and SHA-256; ``georeg-data fetch`` puts them under a root
directory once, and ``$GEOREG_WEIGHTS`` names that root. A file is checked against its
checksum before it is loaded, and loaded with ``torch.load(weights_only=True)``.

Per tile: both tiles are stretched to [0, 1] over their valid pixels, ALIKED finds up to
``max_keypoints`` keypoints in each (none on invalid pixels), LightGlue matches them, and
MAGSAC++ keeps the matches that fit one local affine, as the classical matcher does.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Final

import numpy as np
import torch
from kornia.feature import LightGlue
from kornia.feature.aliked.aliked import ALIKED

from georeg.compute.device import ComputeDevice
from georeg.data import manifest as mf
from georeg.data.fetch import hash_file, item_path
from georeg.geometry._kernels import F32, F64
from georeg.matching.classical import TileMatches, fit_local_affine, no_matches

#: Root directory of the fetched weights (``georeg-data fetch ... --root``).
WEIGHTS_ENV: Final = "GEOREG_WEIGHTS"


@dataclass(frozen=True, slots=True)
class LearnedParams:
    """Settings for the learned matcher. Defaults are provisional, to be tuned on the benchmark."""

    #: Keypoints per tile kept by ALIKED (the strongest).
    max_keypoints: int = 2048
    #: Pixels whose validity weight is below this are no-data: no keypoints there.
    min_weight: float = 0.5
    #: Least LightGlue matching score kept; it is also the tie point's weight.
    min_score: float = 0.2
    #: MAGSAC++ residual threshold for the tile's local affine, in pixels.
    ransac_px: float = 1.5
    #: Fewest MAGSAC++ inliers for the tile to give tie points.
    min_inliers: int = 8

    def __post_init__(self) -> None:
        if self.max_keypoints < 1 or self.min_inliers < 3 or self.ransac_px <= 0.0:
            raise ValueError("max_keypoints, min_inliers (>= 3) and ransac_px must be positive")
        if not (0.0 <= self.min_weight <= 1.0 and 0.0 < self.min_score <= 1.0):
            raise ValueError("min_weight must be in [0, 1] and min_score in (0, 1]")


def _manifest() -> mf.Manifest:
    return mf.loads(resources.files(__package__).joinpath("weights.toml").read_text("utf-8"))


def weights_root() -> Path | None:
    """``$GEOREG_WEIGHTS`` when it holds every weights file (checksums are checked at
    load), else None: the GPU route is then not available to ``auto``."""
    env = os.environ.get(WEIGHTS_ENV, "")
    if not env:
        return None
    root, m = Path(env).expanduser(), _manifest()
    return root if all(item_path(root, m, it).is_file() for it in m.items) else None


def _weights(item_id: str, root: Path) -> dict[str, torch.Tensor]:
    """The state dict of manifest item ``item_id`` under ``root``, after its checksum."""
    m = _manifest()
    item = next(it for it in m.items if it.id == item_id)
    path = item_path(root, m, item)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: fetch the matcher weights with "
            f"'georeg-data fetch <georeg>/matching/weights.toml --root {root}'"
        )
    sha, size = hash_file(path)
    if (sha, size) != (item.sha256, item.size):
        raise ValueError(f"{path} does not match its pinned checksum; fetch it again")
    sd: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    return sd


@dataclass(frozen=True, slots=True, eq=False)
class LearnedModels:
    """ALIKED and LightGlue on one device, in eval mode; build once per job."""

    aliked: ALIKED
    lightglue: LightGlue
    device: ComputeDevice

    @classmethod
    def load(
        cls, device: ComputeDevice, root: Path | None = None, params: LearnedParams | None = None
    ) -> LearnedModels:
        """Load the weights from ``root`` (default ``$GEOREG_WEIGHTS``) onto ``device``."""
        if root is None:
            env = os.environ.get(WEIGHTS_ENV, "")
            if not env:
                raise RuntimeError(f"set {WEIGHTS_ENV} to the matcher weights' root directory")
            root = Path(env)
        root = root.expanduser()
        p = params or LearnedParams()
        aliked = ALIKED(model_name="aliked-n16", max_num_keypoints=p.max_keypoints)
        aliked.load_state_dict(_weights("aliked-n16", root))
        # LightGlue runs its own autocast (``mp``), at the precision kornia picks per device.
        lightglue = LightGlue(features=None, input_dim=128, mp=device.is_gpu)
        sd = _weights("aliked-lightglue", root)
        for i in range(lightglue.conf.n_layers):  # the release's names, as kornia renames them
            for kind in ("self_attn", "cross_attn"):
                old, new = f"{kind}.{i}.", f"transformers.{i}.{kind}."
                sd = {k.replace(old, new): v for k, v in sd.items()}
        missing = lightglue.load_state_dict(sd, strict=False).missing_keys
        if any(k != "confidence_thresholds" for k in missing):  # a derived buffer
            raise ValueError(f"LightGlue weights are missing {missing}")
        dev = device.torch_device
        return cls(aliked.eval().to(dev), lightglue.eval().to(dev), device)


def _prepare(tile: F32, weight: F32 | None, min_weight: float) -> tuple[F32, np.ndarray]:
    """The tile stretched to [0, 1] over its valid pixels (0 elsewhere), and the valid mask."""
    t = np.asarray(tile, dtype=np.float32)
    if t.ndim != 2:
        raise ValueError(f"tiles must be 2-D (one band), got shape {t.shape}")
    valid = np.isfinite(t)
    if weight is not None:
        if np.shape(weight) != t.shape:
            raise ValueError("tile and weight must have the same shape")
        valid &= np.asarray(weight) >= min_weight
    if not valid.any():
        return np.zeros(t.shape, np.float32), valid
    lo = float(np.min(t, where=valid, initial=np.inf))
    hi = float(np.max(t, where=valid, initial=-np.inf))
    gain = 1.0 / (hi - lo) if hi > lo else 0.0
    out: F32 = np.where(valid, (t - lo) * gain, 0.0).astype(np.float32)
    return out, valid


def _on_valid(xy: torch.Tensor, valid: np.ndarray) -> torch.Tensor:
    """Which keypoints (x, y) fall on valid pixels."""
    h, w = valid.shape
    ij = xy.round().long().cpu().numpy()
    x, y = np.clip(ij[:, 0], 0, w - 1), np.clip(ij[:, 1], 0, h - 1)
    return torch.from_numpy(valid[y, x]).to(xy.device)


def match_tile_learned(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    models: LearnedModels,
    params: LearnedParams = LearnedParams(),
) -> TileMatches:
    """Match an EO tile to its orthophoto tile with ALIKED + LightGlue and keep the
    MAGSAC++ inliers. Tiles and weights are as for :func:`~georeg.matching.classical.sift_match`."""
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    (a, va), (b, vb) = (
        _prepare(eo, eo_weight, params.min_weight),
        _prepare(ref, ref_weight, params.min_weight),
    )
    if not (va.any() and vb.any()):
        return no_matches()
    dev = models.device
    h, w = a.shape
    size = torch.tensor([[w, h]], device=dev.torch_device)
    amp = (
        torch.autocast(dev.torch_device.type, dtype=dev.half_dtype) if dev.is_gpu else nullcontext()
    )
    with torch.inference_mode():
        x = torch.from_numpy(np.stack([a, b]))[:, None].to(dev.torch_device)
        with amp:
            fa, fb = models.aliked(x)
        sides = []
        for f, v in ((fa, va), (fb, vb)):
            keep = _on_valid(f.keypoints, v)
            kp, desc = f.keypoints[keep][None].float(), f.descriptors[keep][None].float()
            sides.append({"keypoints": kp, "descriptors": desc, "image_size": size})
        if min(s["keypoints"].shape[1] for s in sides) < params.min_inliers:
            return no_matches()
        out = models.lightglue({"image0": sides[0], "image1": sides[1]})
    pairs = out["matches"][0].cpu().numpy()
    score: F64 = out["scores"][0].float().cpu().numpy().astype(np.float64)
    good = score >= params.min_score
    pa: F64 = sides[0]["keypoints"][0].float().cpu().numpy().astype(np.float64)[pairs[good, 0]]
    pb: F64 = sides[1]["keypoints"][0].float().cpu().numpy().astype(np.float64)[pairs[good, 1]]
    return fit_local_affine(pa, pb, score[good], ransac_px=params.ransac_px,
                            min_inliers=params.min_inliers)  # fmt: skip
