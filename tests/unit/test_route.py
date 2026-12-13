from __future__ import annotations

from dataclasses import replace

import pytest

from georeg.compute import DeviceKind, select_device
from georeg.geometry.synthetic import shifted_pair
from georeg.matching import route as route_mod
from georeg.matching.classical import TileMatches
from georeg.matching.route import Route, choose_route, fallback_route

CPU = select_device("cpu")
FAKE_GPU = replace(CPU, kind=DeviceKind.MPS, name="fake")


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

    learned = {"lightglue": route_mod.RouteMatcher("learned", build)}
    monkeypatch.setitem(route_mod.MATCHERS, Route.GPU, learned)
    assert choose_route(FAKE_GPU).route is Route.CPU  # auto keeps CPU until GPU wins
    monkeypatch.setattr(route_mod, "AUTO_GPU", True)
    job = choose_route(FAKE_GPU)
    assert job.route is Route.GPU
    assert job.family == "learned"
    assert built_for == [FAKE_GPU]  # the matcher is built for the job's own device
    assert choose_route(CPU).route is Route.CPU
    assert choose_route(FAKE_GPU, "cpu").route is Route.CPU  # asked for explicitly


def test_only_a_matcher_on_a_gpu_leaves_the_cpu_free() -> None:
    # The pipeline prepares the next tile meanwhile only then (pipeline._ahead).
    assert choose_route(FAKE_GPU, matcher="cfog").matches_on_gpu
    assert not choose_route(FAKE_GPU, matcher="sift").matches_on_gpu  # SIFT is on the CPU
    assert not choose_route(CPU, matcher="cfog").matches_on_gpu


def test_requests_that_cannot_run_are_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="needs a GPU"):
        choose_route(CPU, "gpu")
    with pytest.raises(ValueError, match="needs the matcher weights"):
        choose_route(FAKE_GPU, "gpu")
    assert choose_route(FAKE_GPU).route is Route.CPU  # auto: no weights, so the CPU route
    with pytest.raises(ValueError, match="unknown route"):
        choose_route(CPU, "fpga")
    monkeypatch.setenv(route_mod.ENV_VAR, "gpu")
    with pytest.raises(ValueError, match="needs a GPU"):
        choose_route(CPU)
    assert choose_route(CPU, " CPU ").route is Route.CPU  # the argument wins over the env


def test_job_route_matches_tiles_on_its_route() -> None:
    job = choose_route(CPU, matcher="sift")
    assert job.family == "classical"
    eo, ref = shifted_pair(256, 20, -10, seed=4)
    m = job.match_tile(eo, ref)
    assert m.count > 20
    assert m.affine is not None
    assert m.affine[:, 2] == pytest.approx([20, -10], abs=0.5)


def test_matcher_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (choose_route(CPU).matcher, choose_route(CPU).family) == ("cfog", "area")
    job = choose_route(CPU, matcher=" SIFT ")
    assert (job.matcher, job.family) == ("sift", "classical")
    monkeypatch.setenv(route_mod.MATCHER_ENV_VAR, "sift")
    assert choose_route(CPU).matcher == "sift"
    assert choose_route(CPU, matcher="cfog").matcher == "cfog"  # the argument wins
    with pytest.raises(ValueError, match="no matcher 'orb'"):
        choose_route(CPU, matcher="orb")
    monkeypatch.setenv(route_mod.MATCHER_ENV_VAR, "lightglue")  # another route's matcher
    assert choose_route(CPU).matcher == "cfog"
    eo, ref = shifted_pair(256, 7, -5, seed=4)
    m = job.match_tile(eo, ref)
    assert m.count >= 8
    assert m.affine is not None
    assert m.affine[:, 2] == pytest.approx([7, -5], abs=0.2)


def test_fallback_only_when_the_matcher_was_not_chosen(monkeypatch: pytest.MonkeyPatch) -> None:
    job = choose_route(CPU, "cpu")
    alt = fallback_route(job)
    assert alt is not None
    assert (job.matcher, alt.matcher, alt.family) == ("cfog", "sift", "classical")
    assert fallback_route(alt) is None  # the end of the route's list
    assert fallback_route(choose_route(CPU, "cpu", "cfog")) is None  # the job chose it
    monkeypatch.setenv(route_mod.MATCHER_ENV_VAR, "cfog")
    assert fallback_route(choose_route(CPU, "cpu")) is None  # the environment chose it


def test_another_routes_matcher_in_the_environment_keeps_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(route_mod.MATCHER_ENV_VAR, "lightglue")  # not a CPU matcher
    job = choose_route(CPU, "cpu")
    assert job.matcher == "cfog"
    alt = fallback_route(job)
    assert alt is not None
    assert alt.matcher == "sift"


def test_roma_runs_only_when_named_and_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = route_mod.MATCHERS[Route.GPU]
    assert not gpu["roma"].automatic
    assert route_mod._next(Route.GPU, "aliked-lightglue") is None  # not a fallback

    def build(_: object) -> route_mod.TileMatcher:
        raise AssertionError("not built")

    monkeypatch.setitem(gpu, "aliked-lightglue", route_mod.RouteMatcher("learned", build))
    monkeypatch.setattr(route_mod.roma, "installed", lambda: False)
    with pytest.raises(ValueError, match=r"pip install georeg\[roma\]"):
        choose_route(FAKE_GPU, "gpu", "roma")
    monkeypatch.setattr(route_mod.roma, "installed", lambda: True)
    with pytest.raises(ValueError, match=r"weights-roma\.toml"):  # no weights here
        choose_route(FAKE_GPU, "gpu", "roma")


def test_a_job_knows_whether_its_route_or_matcher_was_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = select_device("cpu")
    assert not choose_route(cpu).requested
    assert choose_route(cpu, "cpu").requested
    assert choose_route(cpu, None, "sift").requested
    monkeypatch.setenv(route_mod.MATCHER_ENV_VAR, "lightglue")  # not a CPU matcher: ignored
    job = choose_route(cpu)
    assert not job.requested
    alt = fallback_route(job)
    assert alt is not None
    assert not alt.requested
    alt = fallback_route(choose_route(cpu, "cpu"))
    assert alt is not None
    assert alt.requested


def test_learned_matchers_build_their_models_once_per_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []
    tiles = shifted_pair(32, 1, 2, seed=1)
    found = TileMatches.__new__(TileMatches)

    def load(name: str) -> object:
        def go(*_: object, **__: object) -> str:
            loads.append(name)
            return name

        return go

    def match(*_: object, **kw: object) -> TileMatches:
        assert kw[("model" if "model" in kw else "models")] in ("roma", "aliked")
        return found

    monkeypatch.setattr(route_mod.roma, "load", load("roma"))
    monkeypatch.setattr(route_mod.roma, "match_tile_roma", match)
    monkeypatch.setattr(route_mod.LearnedModels, "load", load("aliked"))
    monkeypatch.setattr(route_mod, "match_tile_learned", match)
    for build in (route_mod._roma_matcher, route_mod._aliked_matcher):
        tile_matcher = build(FAKE_GPU)
        assert tile_matcher(*tiles, None, None) is found
        assert tile_matcher(*tiles, None, None) is found
    assert loads == ["roma", "aliked"]
