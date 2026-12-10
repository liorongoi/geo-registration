from __future__ import annotations

from dataclasses import replace

import pytest

from georeg.compute import DeviceKind, select_device
from georeg.geometry.synthetic import shifted_pair
from georeg.matching import route as route_mod
from georeg.matching.classical import TileMatches
from georeg.matching.route import Route, choose_route

CPU = select_device("cpu")
FAKE_GPU = replace(CPU, kind=DeviceKind.MPS, name="fake")


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(route_mod.ENV_VAR, raising=False)


def test_auto_takes_cpu_without_a_gpu_matcher() -> None:
    assert choose_route(CPU).route is Route.CPU
    assert choose_route(FAKE_GPU).route is Route.CPU  # no GPU matcher registered yet


def test_auto_takes_gpu_when_both_are_there(monkeypatch: pytest.MonkeyPatch) -> None:
    built_for: list[object] = []

    def build(device: object) -> route_mod.TileMatcher:
        built_for.append(device)

        def gpu(*_: object) -> TileMatches:
            raise AssertionError("not called")

        return gpu

    monkeypatch.setitem(route_mod.MATCHERS, Route.GPU, route_mod.RouteMatcher("learned", build))
    job = choose_route(FAKE_GPU)
    assert job.route is Route.GPU
    assert job.family == "learned"
    assert built_for == [FAKE_GPU]  # the matcher is built for the job's own device
    assert choose_route(CPU).route is Route.CPU
    assert choose_route(FAKE_GPU, "cpu").route is Route.CPU  # asked for explicitly


def test_requests_that_cannot_run_are_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="needs a GPU"):
        choose_route(CPU, "gpu")
    with pytest.raises(ValueError, match="no matcher yet"):
        choose_route(FAKE_GPU, "gpu")
    with pytest.raises(ValueError, match="unknown route"):
        choose_route(CPU, "fpga")
    monkeypatch.setenv(route_mod.ENV_VAR, "gpu")
    with pytest.raises(ValueError, match="needs a GPU"):
        choose_route(CPU)
    assert choose_route(CPU, " CPU ").route is Route.CPU  # the argument wins over the env


def test_job_route_matches_tiles_on_its_route() -> None:
    job = choose_route(CPU)
    assert job.family == "classical"
    eo, ref = shifted_pair(256, 20, -10, seed=4)
    m = job.match_tile(eo, ref)
    assert m.count > 20
    assert m.affine is not None
    assert m.affine[:, 2] == pytest.approx([20, -10], abs=0.5)
