"""SuperPoint's network contract, on random weights (the released ones are not fetched in
CI: they are for non-commercial research only); test_learned covers them when present."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from georeg.compute import select_device
from georeg.geometry.synthetic import texture
from georeg.matching import learned
from georeg.matching.learned import LearnedModels, match_tile_learned
from georeg.matching.superpoint import SuperPoint


@pytest.fixture(scope="module")
def net() -> SuperPoint:
    torch.manual_seed(0)
    return SuperPoint(max_keypoints=300, threshold=0.0).eval()


@pytest.mark.parametrize("shape", [(128, 128), (100, 75)])  # 75 and 100: not multiples of 8
def test_keypoints_and_descriptors(net: SuperPoint, shape: tuple[int, int]) -> None:
    img = torch.from_numpy(texture(shape, seed=1))[None, None].repeat(2, 1, 1, 1)
    with torch.inference_mode():
        a, b = net(img)
    h, w = shape
    assert 0 < a.keypoints.shape[0] <= 300
    assert a.descriptors.shape == (a.keypoints.shape[0], 256)
    torch.testing.assert_close(a.descriptors.norm(dim=1), torch.ones(len(a.keypoints)))
    x, y = a.keypoints.T
    assert ((x >= 4) & (x < w - 4) & (y >= 4) & (y < h - 4)).all()  # off the border
    torch.testing.assert_close(a.keypoints, b.keypoints)  # one image twice: one answer


def test_keypoints_are_local_maxima(net: SuperPoint) -> None:
    img = torch.from_numpy(texture((96, 96), seed=2))[None, None]
    with torch.inference_mode():
        (f,) = net(img)
    d = torch.cdist(f.keypoints, f.keypoints) + 99 * torch.eye(len(f.keypoints))
    assert (d.min(1).values > 4.0).all()  # one keypoint per 9 x 9 neighbourhood


def test_a_flat_image_has_no_keypoints_past_the_threshold() -> None:
    with torch.inference_mode():
        (f,) = SuperPoint(threshold=1.0).eval()(torch.zeros(1, 1, 64, 64))
    assert f.keypoints.shape == (0, 2)
    assert f.descriptors.shape == (0, 256)


def test_learned_models_load_superpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    torch.manual_seed(0)
    glue = learned.LightGlue(features=None, input_dim=256).state_dict()
    states = {  # random weights, keyed as the releases are
        "superpoint-v1": SuperPoint().state_dict(),
        "superpoint-lightglue": {
            re.sub(r"^transformers\.(\d+)\.(self_attn|cross_attn)\.", r"\2.\1.", k): v
            for k, v in glue.items()
        },
    }
    monkeypatch.setattr(learned, "_weights", lambda item, root, manifest: states[item])
    models = LearnedModels.load(select_device("cpu"), tmp_path, features="superpoint")
    assert isinstance(models.detector, SuperPoint)
    eo = texture((128, 128), seed=3)
    m = match_tile_learned(eo, eo, models=models)  # random weights: only the plumbing
    assert m.count >= 0
    with pytest.raises(ValueError, match="features must be one of"):
        LearnedModels.load(select_device("cpu"), tmp_path, features="sift")
