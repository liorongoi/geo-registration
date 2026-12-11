"""RoMa's wrapper, on a stand-in for romatch's matcher (the real model needs the optional
``roma`` extra and 1.7 GB of weights; the Mac comparison runs cover it)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from georeg.compute import select_device
from georeg.geometry.synthetic import texture
from georeg.matching import roma
from georeg.matching.roma import RomaParams, match_tile_roma


class Shifted:
    """Matches every sampled EO point to itself plus (dx, dy), as a perfect RoMa would."""

    def __init__(self, dx: float, dy: float, h: int, w: int, n: int = 500) -> None:
        g = torch.Generator().manual_seed(0)
        xy = torch.rand(n, 2, generator=g) * torch.tensor([w - 40.0, h - 40.0]) + 20.0
        self.a, self.b = xy, xy + torch.tensor([dx, dy])
        self.cert = torch.linspace(0.2, 1.0001, n)  # past 1 by rounding at the top
        self.images: list[Any] = []

    def match(self, im_a: Any, im_b: Any, *, device: torch.device) -> tuple[Any, Any]:
        self.images = [im_a, im_b]
        return "warp", "certainty"

    def sample(self, warp: Any, certainty: Any, num: int) -> tuple[Any, Any]:
        order = torch.randperm(len(self.a))  # RoMa samples at random too
        return torch.cat([self.a, self.b], 1)[order][:num], self.cert[order][:num]

    def to_pixel_coordinates(
        self, coords: Any, h_a: int, w_a: int, h_b: int, w_b: int
    ) -> tuple[Any, Any]:
        return coords[:, :2], coords[:, 2:]


def test_matches_fit_and_carry_their_certainty() -> None:
    eo = texture((256, 256), seed=1)
    model = Shifted(-4.25, 2.5, 256, 256)
    m = match_tile_roma(eo, eo, model=model, device=torch.device("cpu"))
    assert m.count == 500
    np.testing.assert_allclose(m.ref_xy - m.eo_xy, np.tile([-4.25, 2.5], (500, 1)), atol=1e-5)
    assert ((m.score > 0.0) & (m.score <= 1.0)).all()
    assert m.affine is not None
    assert [im.mode for im in model.images] == ["RGB", "RGB"]  # RoMa takes 8-bit RGB
    few = match_tile_roma(eo, eo, model=model, device=torch.device("cpu"),
                          params=RomaParams(samples=5))  # fmt: skip
    assert few.count == 0  # under min_inliers


def test_sampling_repeats_and_leaves_the_callers_random_state() -> None:
    eo = texture((256, 256), seed=4)
    model = Shifted(1.0, 1.0, 256, 256)
    params = RomaParams(samples=100)
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    runs = [match_tile_roma(eo, eo, model=model, device=torch.device("cpu"), params=params)
            for _ in range(2)]  # fmt: skip
    np.testing.assert_array_equal(runs[0].eo_xy, runs[1].eo_xy)
    assert torch.equal(torch.random.get_rng_state(), before)


def test_pixel_centres_follow_georeg() -> None:
    eo = texture((64, 64), seed=5)
    model = Shifted(0.0, 0.0, 64, 64, n=20)
    model.a = model.b = torch.floor(model.a) + 0.5  # pixel centres, as RoMa places them
    m = match_tile_roma(eo, eo, model=model, device=torch.device("cpu"))
    assert m.count == 20
    np.testing.assert_array_equal(m.eo_xy, np.round(m.eo_xy))  # at georeg's centres


def test_no_matches_on_invalid_pixels() -> None:
    eo = texture((256, 256), seed=2)
    w = np.ones_like(eo)
    w[:, :128] = 0.0
    model = Shifted(0.0, 0.0, 256, 256)
    m = match_tile_roma(eo, eo, w, None, model=model, device=torch.device("cpu"))
    assert 0 < m.count < 500
    assert (m.eo_xy[:, 0] >= 127.0).all()
    none = match_tile_roma(eo, eo, np.zeros_like(eo), None, model=model,
                           device=torch.device("cpu"))  # fmt: skip
    assert none.count == 0
    with pytest.raises(ValueError, match="same shape"):
        match_tile_roma(eo, eo[:-1], model=model, device=torch.device("cpu"))


def test_load_passes_the_checksummed_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def roma_outdoor(**kw: Any) -> str:
        seen.update(kw)
        return "model"

    monkeypatch.setitem(sys.modules, "romatch", types.SimpleNamespace(roma_outdoor=roma_outdoor))

    def load_weights(item: str, root: Path, manifest: str) -> dict[str, str]:
        return {"item": item, "manifest": manifest}

    monkeypatch.setattr(roma, "load_weights", load_weights)
    assert roma.load(select_device("cpu"), tmp_path) == "model"
    assert seen["weights"] == {"item": "roma-outdoor", "manifest": roma.MANIFEST}
    assert seen["dinov2_weights"] == {"item": "dinov2-vitl14", "manifest": roma.MANIFEST}
    assert seen["use_custom_corr"] is False
    assert seen["amp_dtype"] == torch.float32  # on the CPU


@pytest.mark.parametrize(
    "bad", [{"samples": 0}, {"ransac_px": 0.0}, {"min_inliers": 2}, {"min_weight": 1.5}]
)
def test_params_are_validated(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        RomaParams(**bad)  # type: ignore[arg-type]


def test_installed_tracks_the_optional_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(roma.importlib.util, "find_spec", lambda name: None)
    assert not roma.installed()
    monkeypatch.setattr(roma.importlib.util, "find_spec", lambda name: object())
    assert roma.installed()


def test_missing_names_the_package_then_the_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(roma, "installed", lambda: False)
    assert "pip install georeg[roma]" in (roma.missing() or "")
    monkeypatch.setattr(roma, "installed", lambda: True)
    monkeypatch.setattr(roma, "weights_missing", lambda manifest: f"fetch {manifest}")
    assert roma.missing() == f"fetch {roma.MANIFEST}"
    monkeypatch.setattr(roma, "weights_missing", lambda manifest: None)
    assert roma.missing() is None
