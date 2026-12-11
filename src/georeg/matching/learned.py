"""Learned matching for the GPU route: ALIKED (or SuperPoint) keypoints matched by LightGlue.

ALIKED (BSD-3-Clause) and LightGlue (Apache-2.0) run through kornia, and are the default.
SuperPoint (:mod:`georeg.matching.superpoint`), the usual partner of LightGlue, is an
opt-in comparison: its weights are for academic or non-profit noncommercial research
only, so they sit in their own manifest, ``weights-noncommercial.toml``, outside the
default bundle.

The weights are never downloaded at run time. ``weights.toml`` (next to this module)
pins each file's URL, size and SHA-256; ``georeg-data fetch`` puts them under a root
directory once, and ``$GEOREG_WEIGHTS`` names that root. A file is checked against its
checksum before it is loaded, and loaded with ``torch.load(weights_only=True)``.

Per tile: both tiles are stretched to [0, 1] over their valid pixels, the keypoint
network finds up to ``max_keypoints`` keypoints in each (none on invalid pixels),
LightGlue matches them, and MAGSAC++ keeps the matches that fit one local affine, as the
classical matcher does.
"""

from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Final

import numpy as np
import torch
from kornia.feature import LightGlue
from kornia.feature.aliked.aliked import ALIKED, ALIKEDFeatures

from georeg.compute.device import ComputeDevice
from georeg.data import manifest as mf
from georeg.data.fetch import FetchError, check, hash_file, item_path
from georeg.geometry._kernels import F32
from georeg.matching.classical import TileMatches, fit_local_affine, no_matches, stretch
from georeg.matching.superpoint import Features, SuperPoint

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


#: Weights manifests next to this module, by the keypoints they serve: the default
#: bundle (permissive licences) and SuperPoint's (non-commercial research only).
MANIFESTS: Final = {"aliked": "weights.toml", "superpoint": "weights-noncommercial.toml"}


@functools.cache
def _manifest(name: str = "weights.toml") -> tuple[mf.Manifest, dict[str, mf.Item]]:
    m = mf.loads(resources.files(__package__).joinpath(name).read_text("utf-8"))
    return m, {it.id: it for it in m.items}


def _env_root() -> Path | None:
    env = os.environ.get(WEIGHTS_ENV, "")
    return Path(env).expanduser() if env else None


def weights_root(features: str = "aliked") -> Path | None:
    """``$GEOREG_WEIGHTS`` when it holds every weights file for ``features`` (checksums
    are checked at load), else None: that learned matcher is then not available."""
    root, (m, _) = _env_root(), _manifest(MANIFESTS[features])
    if root is None:
        return None
    return root if all(item_path(root, m, it).is_file() for it in m.items) else None


def _weights(item_id: str, root: Path, manifest: str) -> dict[str, torch.Tensor]:
    """The state dict of item ``item_id`` of ``manifest`` under ``root``, after its
    checksum."""
    m, items = _manifest(manifest)
    path = item_path(root, m, items[item_id])
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: fetch the matcher weights with "
            f"'georeg-data fetch <georeg>/matching/{manifest} --root {root}'"
        )
    try:
        check(items[item_id], *hash_file(path))
    except FetchError as e:
        raise ValueError(f"{path} does not match its pinned checksum; fetch it again") from e
    sd: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    return sd


#: The LightGlue release names its attention layers ``self_attn.<i>.``; kornia,
#: ``transformers.<i>.self_attn.``.
_RENAME = re.compile(r"^(self_attn|cross_attn)\.(\d+)\.")


@dataclass(frozen=True, slots=True, eq=False)
class LearnedModels:
    """A keypoint network (ALIKED or SuperPoint) and the LightGlue trained for it, on one
    device in eval mode; build once per job."""

    detector: torch.nn.Module
    lightglue: LightGlue
    device: ComputeDevice

    @classmethod
    def load(
        cls,
        device: ComputeDevice,
        root: Path | None = None,
        params: LearnedParams | None = None,
        features: str = "aliked",
    ) -> LearnedModels:
        """Load the weights for ``features`` ("aliked" or "superpoint") from ``root``
        (default ``$GEOREG_WEIGHTS``) onto ``device``."""
        if features not in MANIFESTS:
            raise ValueError(f"features must be one of {sorted(MANIFESTS)}")
        root = root.expanduser() if root is not None else _env_root()
        if root is None:
            raise RuntimeError(f"set {WEIGHTS_ENV} to the matcher weights' root directory")
        p = params or LearnedParams()
        manifest = MANIFESTS[features]
        detector: torch.nn.Module
        if features == "aliked":
            detector = ALIKED(model_name="aliked-n16", max_num_keypoints=p.max_keypoints)
            detector.load_state_dict(_weights("aliked-n16", root, manifest))
            dim = 128
        else:
            detector = SuperPoint(max_keypoints=p.max_keypoints)
            detector.load_state_dict(_weights("superpoint-v1", root, manifest))
            dim = 256
        # LightGlue runs its own autocast (``mp``), at the precision kornia picks per device.
        lightglue = LightGlue(features=None, input_dim=dim, mp=device.is_gpu)
        sd = {_RENAME.sub(r"transformers.\2.\1.", k): v
              for k, v in _weights(f"{features}-lightglue", root, manifest).items()}  # fmt: skip
        missing = lightglue.load_state_dict(sd, strict=False).missing_keys
        if any(k != "confidence_thresholds" for k in missing):  # a derived buffer
            raise ValueError(f"LightGlue weights are missing {missing}")
        dev = device.torch_device
        return cls(detector.eval().to(dev), lightglue.eval().to(dev), device)


def _side(
    f: ALIKEDFeatures | Features, valid: torch.Tensor, size: torch.Tensor
) -> dict[str, torch.Tensor]:
    """LightGlue's input for one tile: its keypoints on valid pixels (``valid`` on the
    device), as float32."""
    h, w = valid.shape
    xy = f.keypoints.round().long()
    keep = valid[xy[:, 1].clamp(0, h - 1), xy[:, 0].clamp(0, w - 1)]
    return {"keypoints": f.keypoints[keep][None].float(),
            "descriptors": f.descriptors[keep][None].float(), "image_size": size}  # fmt: skip


def match_tile_learned(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    models: LearnedModels,
    params: LearnedParams = LearnedParams(),
) -> TileMatches:
    """Match an EO tile to its orthophoto tile with the models' keypoints + LightGlue and keep the
    MAGSAC++ inliers. Tiles and weights are as for :func:`~georeg.matching.classical.sift_match`."""
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    a, va = stretch(eo, eo_weight, params.min_weight)
    b, vb = stretch(ref, ref_weight, params.min_weight)
    if not (va.any() and vb.any()):
        return no_matches()
    dev = models.device
    td = dev.torch_device
    h, w = a.shape
    with torch.inference_mode():
        x = torch.from_numpy(np.stack([a, b]))[:, None].to(td)
        valid = torch.from_numpy(np.stack([va, vb])).to(td)
        with torch.autocast(td.type, dtype=dev.half_dtype, enabled=dev.is_gpu):
            fa, fb = models.detector(x)
        size = torch.tensor([[w, h]], device=td)
        s0, s1 = _side(fa, valid[0], size), _side(fb, valid[1], size)
        if min(s0["keypoints"].shape[1], s1["keypoints"].shape[1]) < params.min_inliers:
            return no_matches()
        out = models.lightglue({"image0": s0, "image1": s1})
        pairs, score = out["matches"][0], out["scores"][0].float()
        good = score >= params.min_score
        pairs = pairs[good]
        rows = torch.cat([s0["keypoints"][0][pairs[:, 0]], s1["keypoints"][0][pairs[:, 1]],
                          score[good][:, None]], dim=1)  # fmt: skip
    r = rows.cpu().numpy().astype(np.float64)  # one copy back per tile
    return fit_local_affine(r[:, 0:2], r[:, 2:4], r[:, 4], ransac_px=params.ransac_px,
                            min_inliers=params.min_inliers)  # fmt: skip
