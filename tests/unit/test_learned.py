from __future__ import annotations

import dataclasses
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from georeg.compute import select_device
from georeg.compute.device import DeviceKind
from georeg.data.fetch import item_path
from georeg.geometry.synthetic import fourier_shift, shifted_pair, texture
from georeg.matching import learned
from georeg.matching.learned import LearnedModels, LearnedParams, match_tile_learned

# Read at collection, before the autouse fixture hides the variable from every test.
WEIGHTS = os.environ.get(learned.WEIGHTS_ENV, "")
ROOT = Path(WEIGHTS).expanduser() if WEIGHTS else None
needs_weights = pytest.mark.skipif(
    ROOT is None or not ROOT.is_dir(), reason=f"set {learned.WEIGHTS_ENV} to the fetched weights"
)


@pytest.fixture(scope="module")
def models() -> LearnedModels:
    assert ROOT is not None
    return LearnedModels.load(select_device("cpu"), ROOT)


@needs_weights
def test_recovers_a_shift_across_a_tone_curve(models: LearnedModels) -> None:
    eo, ref = shifted_pair(512, -5, 3)
    m = match_tile_learned(eo, ref**0.7, models=models)
    assert m.count > 100
    assert np.median(m.ref_xy - m.eo_xy, axis=0) == pytest.approx([-5.0, 3.0], abs=0.1)
    assert m.affine is not None
    assert ((m.score > 0.0) & (m.score <= 1.0)).all()


@needs_weights
def test_refinement_brings_matches_to_sub_pixel(models: LearnedModels) -> None:
    eo = texture((512, 512), seed=3)
    ref = fourier_shift(eo, -5.3, 2.4).clip(0.0, 1.0) ** 0.7
    errors = []
    for template_px in (0, 32):
        m = match_tile_learned(eo, ref, models=models,
                               params=LearnedParams(refine_template_px=template_px))  # fmt: skip
        d = m.ref_xy - m.eo_xy - [-5.3, 2.4]
        errors.append(float(np.sqrt((d**2).sum(1).mean())))
        assert m.count > 100
    # About 0.27 px without refinement and 0.05 px with it (ALIKED keypoints sit on the
    # pixel grid only roughly; CFOG ZNCC finds the peak).
    assert errors[1] < 0.1 < errors[0]


@needs_weights
def test_no_keypoints_on_invalid_pixels(models: LearnedModels) -> None:
    eo = texture((384, 384), seed=1)
    w = np.ones_like(eo)
    w[:, :192] = 0.0
    m = match_tile_learned(eo, eo.copy(), w, None, models=models)
    assert m.count > 20
    assert (m.eo_xy[:, 0] >= 191.0).all()
    none = match_tile_learned(eo, eo, np.zeros_like(eo), None, models=models)
    assert none.count == 0
    flat = match_tile_learned(np.ones_like(eo), np.ones_like(eo), models=models)
    assert flat.count == 0
    with pytest.raises(ValueError, match="same shape"):
        match_tile_learned(eo, eo[:-1], models=models)


@needs_weights
def test_runs_under_autocast_on_a_gpu_device(models: LearnedModels) -> None:
    """The GPU path (autocast at the device's half precision), here on the CPU in bf16."""
    gpu = dataclasses.replace(models.device, kind=DeviceKind.MPS, half_dtype=torch.bfloat16)
    eo, ref = shifted_pair(256, 2, 0, seed=2)
    m = match_tile_learned(eo, ref, models=dataclasses.replace(models, device=gpu))
    assert m.count > 20
    assert np.median(m.ref_xy[:, 0] - m.eo_xy[:, 0]) == pytest.approx(2.0, abs=0.25)


@needs_weights
@pytest.mark.gpu
def test_matches_on_the_gpu() -> None:
    assert ROOT is not None
    dev = select_device("auto")
    eo, ref = shifted_pair(512, 0, -4, seed=3)
    m = match_tile_learned(eo, ref, models=LearnedModels.load(dev, ROOT))
    assert m.count > 100
    assert np.median(m.ref_xy[:, 1] - m.eo_xy[:, 1]) == pytest.approx(-4.0, abs=0.1)


def _fake_root(tmp_path: Path, content: bytes) -> Path:
    m, _ = learned._manifest()
    for it in m.items:
        p = item_path(tmp_path, m, it)
        p.parent.mkdir(parents=True)
        p.write_bytes(content)
    return tmp_path


def test_weights_are_checked_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _fake_root(tmp_path, b"not the weights")
    with pytest.raises(ValueError, match="pinned checksum"):
        LearnedModels.load(select_device("cpu"), root)
    monkeypatch.setenv(learned.WEIGHTS_ENV, str(root))
    assert learned.weights_root() == root
    shutil.rmtree(root / "weights" / "aliked-n16")
    assert learned.weights_root() is None
    with pytest.raises(FileNotFoundError, match="georeg-data fetch"):
        LearnedModels.load(select_device("cpu"))
    monkeypatch.delenv(learned.WEIGHTS_ENV)
    assert learned.weights_root() is None
    with pytest.raises(RuntimeError, match=learned.WEIGHTS_ENV):
        LearnedModels.load(select_device("cpu"))


@pytest.mark.parametrize(
    "bad",
    [
        {"max_keypoints": 0},
        {"min_inliers": 2},
        {"ransac_px": 0.0},
        {"min_weight": 2.0},
        {"min_score": 0.0},
        {"refine_template_px": 7},
        {"refine_template_px": -1},
        {"refine_px": 0},
    ],
)
def test_params_are_validated(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        LearnedParams(**bad)  # type: ignore[arg-type]
