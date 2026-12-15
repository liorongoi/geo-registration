from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import rasterio
import rasterio.warp
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.crs import CRS
from rasterio.transform import from_origin

from georeg import cli, pipeline
from georeg.aoi import Aoi, RpcScope
from georeg.compute import ComputeDevice, DeviceKind, select_device
from georeg.geometry.bias import AdjustedRpc, RpcBias
from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import TargetGrid, orthorectify
from georeg.geometry.synthetic import (
    SMALL_SCENE,
    ground_points,
    open_rpc_image,
    scene_model,
    texture,
)
from georeg.matching.classical import no_matches
from georeg.matching.learned import WEIGHTS_ENV
from georeg.matching.route import JobRoute, Route
from georeg.parsers.metadata import SensorMetadata
from georeg.parsers.rpc import read_rpc, read_rpc_text, rpc_to_text
from georeg.pipeline import (
    RegisterParams,
    RegisterResult,
    TiePoints,
    _fit,
    _tiles,
    _warnings,
    block_spacing,
    footprint_bounds,
    footprint_grid,
    gsd_m,
    open_image,
    register,
    scene_dem_le90_m,
    terrain_error_m,
)
from georeg.qa.grade import Action, Grade, GradeInputs, grade
from georeg.qa.report import MAX_FOLD_ERROR_PX
from georeg.qa.verify import CheckBlocks

# End-to-end runs: the coverage job runs these with compiled kernels (see ci.yml).
pytestmark = pytest.mark.e2e

MODEL = scene_model(scene=SMALL_SCENE)
#: The vendor RPC is off by +3 lines and -2 samples: the run must find (-3, +2).
BIASED = dataclasses.replace(MODEL, line_off=MODEL.line_off + 3.0, samp_off=MODEL.samp_off - 2.0)
UTM36N = CRS.from_epsg(32636)
DEM_T = from_origin(35.20, 31.78, 0.0005, 0.0005)
_lon = DEM_T.c + (np.arange(40) + 0.5) * DEM_T.a
_lat = DEM_T.f + (np.arange(40) + 0.5) * DEM_T.e
DEM = 400.0 + 10000.0 * (_lon[np.newaxis, :] - 35.21) + 5000.0 * (_lat[:, np.newaxis] - 31.77)
HEIGHTS = HeightService.from_dem(Grid(DEM.astype(np.float32), DEM_T), None)
PARAMS = RegisterParams(tile_px=512, block_px=128, block_spacing_px=400, buffer_m=20.0)


def _grid(size: int) -> TargetGrid:
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), UTM36N, [35.21], [31.77])
    half = size / 2
    return TargetGrid(UTM36N, from_origin(x[0] - half, y[0] + half, 1.0, 1.0), size, size)


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """An EO image carrying the biased RPC and an orthophoto made with the true one."""
    d = tmp_path_factory.mktemp("pipeline")
    data = (1000.0 + 400.0 * texture((1000, 1000), seed=5)).astype(np.float32)
    true_img, img = d / "true.tif", d / "eo.tif"
    open_rpc_image(true_img, MODEL, data[np.newaxis]).close()
    open_rpc_image(img, BIASED, data[np.newaxis]).close()
    grid = _grid(1200)
    with open_image(true_img) as src:
        ortho = orthorectify(src, MODEL, HEIGHTS, grid)
    ref = d / "ref.tif"
    with rasterio.open(ref, "w", driver="GTiff", width=grid.width, height=grid.height,
                       count=1, dtype="float32", crs=grid.crs, transform=grid.transform,
                       nodata=np.nan) as dst:  # fmt: skip
        dst.write(ortho.values, 1)
    return img, ref


def test_gsd_and_footprint(scene: tuple[Path, Path]) -> None:
    assert gsd_m(MODEL, 500.0) == pytest.approx(1.0, rel=0.1)
    img, ref = scene
    with open_image(img) as src, rasterio.open(ref) as r:
        g = footprint_grid(src, MODEL, r, 500.0)
    assert g.crs == UTM36N
    assert 900 <= g.width <= 1200
    assert 900 <= g.height <= 1200


def test_register_recovers_the_bias(scene: tuple[Path, Path]) -> None:
    img, ref = scene
    r = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=PARAMS)
    assert r.matcher == "cfog"  # the CPU route's default
    assert r.verify is not None
    assert r.verify.family == "classical"  # a family the matcher is not
    assert r.bias is not None
    assert not r.shift_only
    assert r.bias.line[0] == pytest.approx(-3.0, abs=0.05)
    assert r.bias.samp[0] == pytest.approx(2.0, abs=0.05)
    assert r.tie_points > 100
    assert r.held_out > 0
    assert r.verify is not None
    assert r.verify.possible
    assert r.grade.verified
    assert r.grade.ce90_m < 1.0
    assert r.grade.grade == Grade.A, r.grade.reasons


@pytest.mark.parametrize("depth", [0, 1, 3])
def test_ahead_keeps_order_and_overlaps_on_one_thread(depth: int) -> None:
    names: set[str] = set()

    def f(i: int) -> int:
        names.add(threading.current_thread().name)
        return i * i

    assert list(pipeline._ahead(f, range(5), depth)) == [0, 1, 4, 9, 16]
    assert list(pipeline._ahead(f, [], depth)) == []
    (name,) = names  # one thread prepares every item
    expected = "georeg-tile" if depth else threading.current_thread().name
    assert name.startswith(expected)


def test_ahead_raises_an_item_error_and_can_be_left_early() -> None:
    def f(i: int) -> int:
        if i == 2:
            raise ValueError("tile 2")
        return i

    with pytest.raises(ValueError, match="tile 2"):
        list(pipeline._ahead(f, range(4), 2))
    it = pipeline._ahead(f, range(4), 2)
    assert next(it) == 0
    it.close()  # the thread ends with the generator


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_ahead_prepares_at_most_depth_items_ahead(depth: int) -> None:
    started: list[int] = []
    ahead: list[int] = []
    lock = threading.Lock()

    def f(i: int) -> int:
        with lock:
            started.append(i)
        return i

    for taken, i in enumerate(pipeline._ahead(f, range(20), depth)):
        time.sleep(0.005)  # the GPU's match: the thread runs as far ahead as it may
        with lock:
            ahead.append(len(started) - taken - 1)
        assert i == taken
    assert max(ahead) == depth
    assert started == list(range(20))


def test_overlapped_tiles_give_the_same_tie_points(
    scene: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    img, ref = scene
    plain = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=PARAMS)
    ahead = pipeline._ahead
    monkeypatch.setattr(pipeline, "_ahead", lambda f, items, _: ahead(f, items, 2))
    over = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=PARAMS)
    assert over.tie_points == plain.tie_points
    assert over.bias == plain.bias
    assert over.grade.ce90_m == plain.grade.ce90_m


def test_kept_tie_points_are_read_back_not_matched_again(
    scene: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img, ref = scene
    p = dataclasses.replace(AOI_PARAMS, scope=RpcScope.AOI_FOCUS)
    calls: list[int] = []
    collect = pipeline.collect_tie_points
    monkeypatch.setattr(pipeline, "collect_tie_points",
                        lambda *a: calls.append(1) or collect(*a))  # fmt: skip
    kw: dict[str, Any] = {"vendor_ce90_m": 10.0, "params": p, "route": "cpu", "aoi": AOI}
    first = register(img, ref, HEIGHTS, BIASED, ties=tmp_path, **kw)
    again = register(img, ref, HEIGHTS, BIASED, ties=tmp_path, **kw)
    assert len(calls) == 1
    assert [f.name for f in tmp_path.iterdir()] == ["ties-cpu-cfog.npz"]
    assert again.tie_points == first.tie_points
    assert again.bias == first.bias
    # Scope aoi matches only around its area: never kept, never read.
    aoi_only = dataclasses.replace(AOI_PARAMS, scope=RpcScope.AOI)
    register(img, ref, HEIGHTS, BIASED, ties=tmp_path, **(kw | {"params": aoi_only}))
    assert len(calls) == 2


def _ties(n: int) -> pipeline.TiePoints:
    return pipeline.TiePoints(*(np.arange(n, dtype=np.float64) for _ in range(8)))


def test_kept_tie_points_are_matched_again_when_unusable(tmp_path: Path) -> None:
    job = cast(JobRoute, SimpleNamespace(route=Route.CPU, matcher="cfog"))
    calls: list[int] = []

    def collect() -> pipeline.TiePoints:
        calls.append(1)
        return _ties(3)

    pipeline._kept_ties(tmp_path, job, "a", collect)
    pipeline._kept_ties(tmp_path, job, "b", collect)  # matched from other inputs
    (tmp_path / "ties-cpu-cfog.npz").write_bytes(b"not a zip")  # damaged
    assert pipeline._kept_ties(tmp_path, job, "b", collect).count == 3
    assert len(calls) == 3
    assert pipeline._kept_ties(tmp_path, job, "b", collect).count == 3  # read back now
    assert len(calls) == 3


@pytest.mark.parametrize(("k", "n"), [(4, 1), (4, 3), (4, 5), (0, 2), (10, 4)])
def test_tile_batches_split_the_tiles_in_order(k: int, n: int) -> None:
    items = list(range(k))
    parts = [pipeline._batch(items, (i, n)) for i in range(n)]
    assert [x for p in parts for x in p] == items
    assert max(map(len, parts)) - min(map(len, parts)) <= 1  # nearly equal
    with pytest.raises(ValueError, match="tile batch"):
        pipeline._batch(items, (n, n))


@pytest.mark.parametrize("n", [4, 12])  # 12: more batches than the scene's 9 tiles
def test_tile_batches_on_several_workers_give_the_single_node_result(
    scene: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int
) -> None:
    """The Phase 5 gate: an image's tiles matched in batches, in any order on any worker,
    then joined for one fit, give one node's result (within 0.05 px; in fact the same)."""
    img, ref = scene
    kw: dict[str, Any] = {"vendor_ce90_m": 10.0, "params": PARAMS, "route": "cpu"}
    single = register(img, ref, HEIGHTS, BIASED, **kw)
    counts = [pipeline.match_batch(img, ref, HEIGHTS, BIASED, tmp_path, (i, n), params=PARAMS,
                                   route="cpu")
              for i in reversed(range(n))]  # fmt: skip
    assert sum(counts) == single.tie_points + single.held_out
    if n == 12:
        assert 0 in counts  # an empty batch is kept too
    monkeypatch.setattr(pipeline, "collect_tie_points",
                        lambda *a: pytest.fail("matched again"))  # fmt: skip
    joined = register(img, ref, HEIGHTS, BIASED, ties=tmp_path, **kw)
    assert single.train is not None
    assert joined.train is not None
    for f in dataclasses.fields(TiePoints):
        assert np.array_equal(getattr(joined.train, f.name), getattr(single.train, f.name))
    assert single.bias is not None
    assert joined.bias is not None
    lon, lat, h = ground_points(MODEL, 200)
    a = AdjustedRpc(BIASED, single.bias).ground_to_image(lon, lat, h)
    b = AdjustedRpc(BIASED, joined.bias).ground_to_image(lon, lat, h)
    assert np.hypot(a[0] - b[0], a[1] - b[1]).max() < 0.05
    assert joined.grade == single.grade


def test_tile_batches_are_joined_only_when_all_are_kept(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    job = cast(JobRoute, SimpleNamespace(route=Route.CPU, matcher="cfog"))
    keep = pipeline._write_ties
    keep(pipeline._ties_path(tmp_path, job, (0, 3)), "k", _ties(2))
    keep(pipeline._ties_path(tmp_path, job, (2, 3)), "k", _ties(1))
    assert pipeline._joined_batches(tmp_path, job, "k") is None  # batch 1 is missing
    with caplog.at_level(logging.WARNING, logger="georeg.pipeline"):
        assert pipeline._kept_ties(tmp_path, job, "k", lambda: _ties(4)).count == 4
    assert "matching every tile again" in caplog.text
    (tmp_path / "ties-cpu-cfog.npz").unlink()
    keep(pipeline._ties_path(tmp_path, job, (1, 3)), "other inputs", _ties(1))
    assert pipeline._joined_batches(tmp_path, job, "k") is None
    keep(pipeline._ties_path(tmp_path, job, (1, 3)), "k", TiePoints.empty())
    joined = pipeline._joined_batches(tmp_path, job, "k")
    assert joined is not None
    assert joined.lon.tolist() == [0.0, 1.0, 0.0]
    for i in range(3):
        keep(pipeline._ties_path(tmp_path, job, (i, 3)), "k", TiePoints.empty())
    joined = pipeline._joined_batches(tmp_path, job, "k")
    assert joined is not None
    assert joined.count == 0


def test_tile_batches_are_for_whole_images(scene: tuple[Path, Path], tmp_path: Path) -> None:
    img, ref = scene
    with pytest.raises(ValueError, match="whole images"):
        pipeline.match_batch(
            img,
            ref,
            HEIGHTS,
            BIASED,
            tmp_path,
            (0, 2),
            params=dataclasses.replace(PARAMS, scope=RpcScope.AOI_FOCUS),
        )


#: Read at collection, before the autouse fixture hides it (see tests/conftest.py).
_WEIGHTS = os.environ.get(WEIGHTS_ENV, "")


@pytest.mark.skipif(not _WEIGHTS, reason=f"set {WEIGHTS_ENV} to the fetched weights")
def test_register_on_the_gpu_route(
    scene: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The GPU route, asked for: learned tie points, area verifier."""
    monkeypatch.setenv(WEIGHTS_ENV, _WEIGHTS)  # the route checks it; load() expands ~
    gpu = dataclasses.replace(select_device("cpu"), kind=DeviceKind.MPS, half_dtype=torch.bfloat16)
    img, ref = scene
    r = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=PARAMS, device=gpu,
                 route="gpu")  # fmt: skip
    assert (r.route, r.matcher) == ("gpu", "aliked-lightglue")
    assert r.verify is not None
    assert r.verify.family == "area"
    assert r.bias is not None
    assert r.bias.line[0] == pytest.approx(-3.0, abs=0.05)
    assert r.bias.samp[0] == pytest.approx(2.0, abs=0.05)
    assert r.grade.grade == Grade.A, r.grade.reasons


def test_register_with_the_true_model_finds_nothing_to_fix(scene: tuple[Path, Path]) -> None:
    img, ref = scene
    r = register(img, ref, HEIGHTS, MODEL, vendor_ce90_m=10.0, params=PARAMS)
    assert r.bias is not None
    # Tie points at pixel centres: a half-pixel slip in the map conversion would show here.
    assert abs(r.bias.line[0]) < 0.05
    assert abs(r.bias.samp[0]) < 0.05


# ---------------------------------------------------------------- failures


def test_featureless_image_is_f(scene: tuple[Path, Path], tmp_path: Path) -> None:
    _, ref = scene
    flat = tmp_path / "flat.tif"
    open_rpc_image(flat, BIASED, np.full((1, 1000, 1000), 900.0, np.float32)).close()
    r = register(flat, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, eros_c=True, params=PARAMS)
    assert r.bias is None
    assert r.verify is None
    assert (r.grade.grade, r.grade.action) == (Grade.F, Action.NOT_REGISTERED)


def test_image_off_the_orthophoto(scene: tuple[Path, Path]) -> None:
    img, ref = scene
    far = dataclasses.replace(BIASED, lon_off=BIASED.lon_off + 0.1)
    with pytest.raises(ValueError, match="overlap"):
        register(img, ref, HEIGHTS, far, vendor_ce90_m=10.0, params=PARAMS)


def test_tile_params() -> None:
    with pytest.raises(ValueError, match="tile_px"):
        RegisterParams(tile_px=32)
    with pytest.raises(ValueError, match="tile_overlap_px"):
        RegisterParams(tile_px=256, tile_overlap_px=65)


# ---------------------------------------------------------------- command line


@pytest.fixture(scope="module")
def dem_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("dem") / "dem.tif"
    with rasterio.open(path, "w", driver="GTiff", width=40, height=40, count=1,
                       dtype="float32", crs="EPSG:4326", transform=DEM_T) as dst:  # fmt: skip
        dst.write(DEM.astype(np.float32), 1)
    return path


@pytest.fixture
def cli_args(
    scene: tuple[Path, Path], dem_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """``georeg register`` arguments for the test scene, with the test's block layout."""
    img, ref = scene
    rpc = tmp_path / "eo_rpc.txt"
    rpc.write_text(rpc_to_text(BIASED))
    monkeypatch.setattr("georeg.cli.RegisterParams", lambda **kw: dataclasses.replace(PARAMS, **kw))
    return ["register", str(img), str(ref), "--dem", str(dem_file), "--rpc", str(rpc),
            "--tile-px", "512"]  # fmt: skip


def test_cli_register(cli_args: list[str], tmp_path: Path) -> None:
    """End to end with the other matcher: SIFT (classical family), so the verifier is CFOG.
    (One full run per matcher: the coverage job runs without compiled kernels.)"""
    out = tmp_path / "report.json"
    args = ["--vendor-ce90", "10", "--route", "cpu", "--matcher", "sift", "--out", str(out)]
    code = cli.main([*cli_args, *args])
    assert code == 0
    rep = json.loads(out.read_text())
    assert rep["grade"] == "A"
    assert rep["verified"]
    assert (rep["route"], rep["matcher"]) == ("cpu", "sift")
    assert rep["bias"]["line"][0] == pytest.approx(-3.0, abs=0.05)
    assert rep["verifier"]["family"] == "area"
    assert rep["ce90_m"] < 1.0
    assert rep["target_ce90_m"] == 3.0  # the default gate
    assert "rpc_out" not in rep


def test_cli_writes_the_corrected_rpc(cli_args: list[str], tmp_path: Path) -> None:
    """The written RPC projects like the true model: the bias is in its coefficients."""
    # A GeoTIFF copy of the image with the RPC in its tag (the scene image is a GeoTIFF).
    rpc_out, out = tmp_path / "corrected.tif", tmp_path / "report.json"
    args = [*cli_args, "--vendor-ce90", "10", "--route", "cpu", "--out", str(out)]
    assert cli.main([*args, "--rpc-out", str(rpc_out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["rpc_out"]["fold_error_px"] < MAX_FOLD_ERROR_PX
    assert rep["rpc_out"]["path"] == str(rpc_out)
    assert (rep["rpc_out"]["format"], rep["rpc_out"]["format_error_px"]) == ("geotiff", 0.0)
    assert not rpc_out.with_name(rpc_out.name + ".tmp").exists()
    lon, lat, h = ground_points(MODEL, 200)
    got, want = (
        read_rpc(rpc_out).ground_to_image(lon, lat, h),
        MODEL.ground_to_image(lon, lat, h),
    )
    assert np.hypot(got[0] - want[0], got[1] - want[1]).max() < 0.1


def test_cli_errors(
    scene: tuple[Path, Path], dem_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    img, ref = scene
    base = ["register", str(img), str(ref), "--dem", str(dem_file), "--vendor-ce90", "10"]
    assert cli.main([*base, "--rpc", str(img.parent / "missing.txt")]) == 1
    assert "not a regular file" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([*base[:-1], "-1"])
    for target in ("2.9", "10.5", "nan"):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args([*base, "--target-ce90", target])
    assert "3 to 10 m" in capsys.readouterr().err
    assert cli.build_parser().parse_args([*base, "--target-ce90", "5"]).target_ce90 == 5.0


def test_cli_sets_the_mission_target(cli_args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[RegisterParams] = []

    def stop(*_: object, params: RegisterParams, **__: object) -> None:
        seen.append(params)
        raise RuntimeError("stop")

    monkeypatch.setattr(cli, "register", stop)
    with pytest.raises(RuntimeError, match="stop"):
        cli.main([*cli_args, "--vendor-ce90", "10", "--target-ce90", "10"])
    assert (seen[0].grade.target_m, seen[0].verify.outlier_floor_m) == (10.0, 10.0)


def test_report_without_a_fit() -> None:
    r = RegisterResult(
        grade(GradeInputs.unsolved(5.0)), None, False, 0, 0, None, 1.0, "cpu", "sift"
    )
    rep = cli.report(Path("x.tif"), r, 5.0)
    assert rep["target_ce90_m"] == 5.0
    assert (rep["grade"], rep["bias"], rep["verifier"], rep["ce90_m"]) == ("F", None, None, None)
    json.dumps(rep, allow_nan=False)


def test_fit_falls_back_to_shift_only() -> None:
    lon, lat = np.array([35.209, 35.21, 35.211]), np.array([31.769, 31.77, 31.771])
    h = np.full(3, 500.0)
    line, samp = MODEL.ground_to_image(lon, lat, h)
    tp = TiePoints(lon, lat, h, line + 1.5, samp, lon, lat, np.ones(3))
    fitted = _fit(MODEL, tp, 1.0)
    assert fitted is not None
    fit, shift_only = fitted
    assert shift_only
    assert fit.bias.line[0] == pytest.approx(1.5, abs=1e-6)
    assert _fit(MODEL, tp.subset(np.array([True, False, False])), 1.0) is None


def test_cli_prints_the_report(cli_args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    # A 3 px correction is implausible for a 1 mm vendor CE90: grade D, exit status 2.
    assert cli.main([*cli_args, "--vendor-ce90", "0.001"]) == 2
    rep = json.loads(capsys.readouterr().out)
    assert rep["grade"] == "D"
    # No matcher was named, so SIFT was tried too; both grade D.
    assert rep["warnings"][-1].startswith("matcher cfog graded D, so sift was also run (graded D)")


def _canned(monkeypatch: pytest.MonkeyPatch, grade_: Grade, *, fitted: bool = True) -> None:
    """Make the CLI's run return at once, with the test scene's correction and ``grade_``:
    the coverage job runs without compiled kernels, where a full run is slow."""
    g = dataclasses.replace(grade(GradeInputs.unsolved(10.0)), grade=grade_, action=Action.PUBLISH)
    bias = RpcBias(line=(-3.0, 0.0, 0.0), samp=(2.0, 0.0, 0.0))
    result = RegisterResult(g, bias if fitted else None, False, 100, 10, None, 1.0, "cpu", "sift")
    monkeypatch.setattr(cli, "register", lambda *_, **__: result)


def test_cli_writes_no_rpc_for_a_failed_grade(
    cli_args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    _canned(monkeypatch, Grade.D)
    rpc_out = tmp_path / "corrected_RPC.TXT"
    rpc_out.write_text("an earlier run's correction")
    assert cli.main([*cli_args, "--vendor-ce90", "10", "--rpc-out", str(rpc_out)]) == 2
    assert not rpc_out.exists()  # the stale file is removed
    assert json.loads(capsys.readouterr().out)["rpc_out"] is None


def test_cli_reports_a_failed_fold(
    cli_args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """A passing run whose RPC cannot be folded keeps its report and exits 1."""
    _canned(monkeypatch, Grade.A)
    monkeypatch.setattr("georeg.qa.report.MAX_FOLD_ERROR_PX", 0.0)
    rpc_out = tmp_path / "corrected_RPC.TXT"
    assert cli.main([*cli_args, "--vendor-ce90", "10", "--rpc-out", str(rpc_out)]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["grade"] == "A"
    assert rep["rpc_out"]["path"] is None
    assert "fold is off" in rep["rpc_out"]["error"]
    assert not rpc_out.exists()


def test_cli_reports_a_run_without_a_fit(
    cli_args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    _canned(monkeypatch, Grade.C, fitted=False)
    rpc_out = tmp_path / "corrected_RPC.TXT"
    assert cli.main([*cli_args, "--vendor-ce90", "10", "--rpc-out", str(rpc_out)]) == 1
    assert json.loads(capsys.readouterr().out)["rpc_out"]["error"] == "no bias was fitted"


def test_cli_refuses_to_overwrite_the_input_rpc(
    cli_args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rpc_in = Path(cli_args[cli_args.index("--rpc") + 1])
    for target in (rpc_in, rpc_in.parent / "." / rpc_in.name):
        assert cli.main([*cli_args, "--vendor-ce90", "10", "--rpc-out", str(target)]) == 1
        assert "must not overwrite" in capsys.readouterr().err
    assert rpc_in.read_text().startswith("LINE_OFF")


def test_cli_refuses_to_overwrite_a_file_read_with_the_image(
    cli_args: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Any file GDAL reads with the image (here its DIMAP RPC_*.XML) is an input.
    supplier = tmp_path / "RPC_X.XML"
    supplier.write_text("<supplier/>")
    monkeypatch.setattr(cli, "check_image_copy", lambda *_: None)
    image = SimpleNamespace(files=[str(supplier)])
    monkeypatch.setattr(cli, "open_image", lambda _: contextlib.nullcontext(image))
    assert cli.main([*cli_args, "--vendor-ce90", "10", "--rpc-out", str(supplier)]) == 1
    assert "must not overwrite" in capsys.readouterr().err
    assert supplier.read_text() == "<supplier/>"


def test_cli_refuses_to_overwrite_the_orthophoto(
    cli_args: list[str], scene: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*cli_args, "--vendor-ce90", "10", "--rpc-scope", "aoi", "--aoi", "0,0,1,1"]
    assert cli.main([*args, "--crop-out", str(scene[1])]) == 1
    assert "must not overwrite" in capsys.readouterr().err
    assert scene[1].exists()


def test_cli_reports_an_rpc_it_could_not_write(
    cli_args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's report still goes out, and no partial file stays behind."""
    from georeg.parsers.rpc import RpcFormatError  # noqa: PLC0415

    def fail(model: object, path: Path, *_: object) -> None:
        path.write_text("partial")
        raise RpcFormatError("the NITF RPC00B TRE would move the model by 0.2 px")

    monkeypatch.setattr(cli, "write_rpc", fail)
    rpc_out, out = tmp_path / "corrected_RPC.TXT", tmp_path / "report.json"
    args = [*cli_args, "--vendor-ce90", "10", "--route", "cpu", "--out", str(out)]
    assert cli.main([*args, "--rpc-out", str(rpc_out)]) == 1
    entry = json.loads(out.read_text())["rpc_out"]
    assert entry["path"] is None
    assert "would move the model" in entry["error"]
    assert list(tmp_path.glob("corrected*")) == []


def test_cli_checks_an_image_copy_output_first(
    cli_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*cli_args, "--vendor-ce90", "10"]
    aoi = ["--rpc-scope", "aoi", "--aoi", "0,0,1,1"]
    for extra, name, message in (
        (aoi, "out.tif", "the crop"),
        ([], "out.ntf", "not a NITF"),
    ):
        assert cli.main([*args, *extra, "--rpc-out", str(tmp_path / name)]) == 1
        assert message in capsys.readouterr().err


def test_cli_refuses_one_path_for_two_outputs(
    cli_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    same = str(tmp_path / "out.tif")
    args = [*cli_args, "--vendor-ce90", "10", "--rpc-scope", "aoi", "--aoi", "0,0,1,1"]
    assert cli.main([*args, "--rpc-out", same, "--crop-out", same]) == 1
    assert "different files" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("n", "size", "overlap"), [(100, 512, 64), (512, 512, 0), (1100, 512, 64), (2108, 1024, 64)]
)
def test_tiles_overlap_and_own_each_pixel_once(n: int, size: int, overlap: int) -> None:
    owner = np.zeros((n, n), np.int32)
    tiles = _tiles(n, n, size, overlap)
    per_axis = max(-(-(n - 2 * overlap) // (size - 2 * overlap)), 1)
    assert len(tiles) == per_axis**2
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float64)
    for t in tiles:
        w = t.window
        c0, r0 = int(w.col_off), int(w.row_off)
        sub = np.s_[r0 : r0 + int(w.height), c0 : c0 + int(w.width)]
        owner[sub] += t.owns(xs[sub] - c0, ys[sub] - r0)
        cc0 = t.core[0]
        # The window reaches ``overlap`` past the core wherever the grid allows.
        assert cc0 == min(overlap, c0 + cc0)
        assert max(w.width, w.height) <= size
    assert (owner == 1).all()


def test_footprint_bounds_cover_the_height_range(scene: tuple[Path, Path]) -> None:
    img, _ = scene
    with open_image(img) as src:
        w, s_, e, n = footprint_bounds(src, MODEL)
    lon, lat, h = MODEL.lon_off, MODEL.lat_off, MODEL.height_off
    assert w < lon < e
    assert s_ < lat < n
    # Every image pixel at any valid height lies inside.
    rng = np.random.default_rng(0)
    line, samp = rng.uniform(0, 999, (2, 200))
    g = MODEL.image_to_ground(line, samp, rng.uniform(h - 500, h + 500, 200))
    assert ((g.lon > w) & (g.lon < e) & (g.lat > s_) & (g.lat < n)).all()


def test_register_with_a_nodata_collar(scene: tuple[Path, Path], tmp_path: Path) -> None:
    """A no-data collar the file does not declare is masked at the read, not matched."""
    _, ref = scene
    data = (1000.0 + 400.0 * texture((1000, 1000), seed=5)).astype(np.float32)
    data[:, :150] = 0.0
    img = tmp_path / "collar.tif"
    open_rpc_image(img, BIASED, data[np.newaxis]).close()
    params = dataclasses.replace(PARAMS, nodata=0.0)
    r = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=params)
    assert r.bias is not None
    assert r.bias.line[0] == pytest.approx(-3.0, abs=0.05)
    assert r.bias.samp[0] == pytest.approx(2.0, abs=0.05)


# ---------------------------------------------------------------- area of interest

#: A 400 m box near the scene centre, and blocks small enough for several to fit in it.
AOI_BOX = (35.2075, 31.7682, 35.2117, 31.7718)
AOI = Aoi.box(*AOI_BOX)
AOI_PARAMS = dataclasses.replace(PARAMS, block_px=48, block_spacing_px=160, buffer_m=8.0)


def test_register_focused_on_an_aoi(scene: tuple[Path, Path]) -> None:
    img, ref = scene
    p = dataclasses.replace(AOI_PARAMS, scope=RpcScope.AOI_FOCUS)
    r = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=p, route="cpu", aoi=AOI)
    assert r.bias is not None
    assert r.bias.line[0] == pytest.approx(-3.0, abs=0.05)
    assert r.aoi is not None
    assert r.aoi.scope is RpcScope.AOI_FOCUS
    assert 0 < r.aoi.tie_points < r.tie_points
    assert r.aoi.crop is None
    inside, outside = r.aoi.inside, r.aoi.outside
    assert inside is not None
    assert outside is not None
    assert inside.possible
    assert inside.error.n >= 9  # the dense AOI blocks
    assert r.grade.ce90_m == inside.error.ce90  # graded on the AOI
    assert r.grade.grade == Grade.A, r.grade.reasons


def test_register_checks_the_aoi_and_scope(scene: tuple[Path, Path]) -> None:
    img, ref = scene
    with pytest.raises(ValueError, match="AOI goes with"):
        register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=PARAMS, aoi=AOI)
    p = dataclasses.replace(PARAMS, scope=RpcScope.AOI)
    with pytest.raises(ValueError, match="AOI goes with"):
        register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=p)
    with pytest.raises(ValueError, match="does not overlap"):
        register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=p,
                 aoi=Aoi.box(36.0, 31.0, 36.1, 31.1))  # fmt: skip
    with pytest.raises(ValueError, match="aoi_falloff"):
        RegisterParams(aoi_falloff=2.0)
    with pytest.raises(ValueError, match="not a valid RpcScope"):
        RegisterParams(scope="everything")  # type: ignore[arg-type]


def test_cli_writes_the_cropped_aoi_image(
    cli_args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scene: tuple[Path, Path]
) -> None:
    """Scope ``aoi``: the crop carries an RPC with pixel (0, 0) at its corner, which projects
    the AOI's ground like the true model does into the full image, shifted by the crop."""
    monkeypatch.setattr("georeg.cli.RegisterParams",
                        lambda **kw: dataclasses.replace(AOI_PARAMS, **kw))  # fmt: skip
    rpc_out, crop_out, out = (tmp_path / n for n in ("aoi_RPC.TXT", "aoi.tif", "report.json"))
    args = [*cli_args, "--vendor-ce90", "10", "--route", "cpu", "--out", str(out),
            "--aoi", ",".join(map(str, AOI_BOX)), "--rpc-scope", "aoi",
            "--rpc-out", str(rpc_out), "--crop-out", str(crop_out)]  # fmt: skip
    assert cli.main(args) == 0
    rep = json.loads(out.read_text())
    assert rep["grade"] == "A", rep["reasons"]
    assert rep["aoi"]["scope"] == "aoi"
    entry = rep["rpc_out"]
    assert (entry["path"], entry["crop_path"], entry["error"]) == (
        str(rpc_out),
        str(crop_out),
        None,
    )
    r0, c0, rows, cols = rep["aoi"]["crop"].values()
    with open_image(crop_out) as dst, open_image(scene[0]) as src:
        assert (dst.height, dst.width) == (rows, cols)
        np.testing.assert_array_equal(
            dst.read(1), src.read(1, window=rasterio.windows.Window(c0, r0, cols, rows))
        )
    rng = np.random.default_rng(3)
    lon = rng.uniform(AOI_BOX[0], AOI_BOX[2], 200)
    lat = rng.uniform(AOI_BOX[1], AOI_BOX[3], 200)
    h = HEIGHTS.heights(lon, lat)
    want_l, want_s = MODEL.ground_to_image(lon, lat, h)
    for m in (read_rpc(crop_out), read_rpc_text(rpc_out)):
        got_l, got_s = m.ground_to_image(lon, lat, h)
        assert np.hypot(got_l + r0 - want_l, got_s + c0 - want_s).max() < 0.1


def test_cli_crop_needs_scope_aoi(cli_args: list[str], tmp_path: Path) -> None:
    args = [*cli_args, "--vendor-ce90", "10", "--crop-out", str(tmp_path / "aoi.tif")]
    assert cli.main(args) == 1


# ---------------------------------------------------------------- pan-sharpened images

_IMD = """bandId = "BGRN";
BEGIN_GROUP = IMAGE_1
	satId = "WV03";
	firstLineTime = 2020-01-01T08:30:00.000000Z;
	meanSunEl = 40.5;
	meanSatEl = 52.0;
	meanOffNadirViewAngle = 34.5;
	meanCollectedGSD = 1.0;
END_GROUP = IMAGE_1
END;
"""


def test_cli_registers_a_pan_sharpened_image(
    scene: tuple[Path, Path], cli_args: list[str], tmp_path: Path
) -> None:
    """A BGRN WorldView image is matched on the luminance of R, G and B (its blue band is
    hazy), and the report gives the sensor metadata and the off-nadir warning."""
    img, _ = scene
    with open_image(img) as src:
        pan = src.read(1)
    rng = np.random.default_rng(1)
    bgrn = np.stack([0.3 * pan + 700.0, pan, 1.1 * pan, rng.uniform(500, 1500, pan.shape)])
    colour = tmp_path / "ps.tif"
    open_rpc_image(colour, BIASED, bgrn.astype(np.float32)).close()
    (tmp_path / "ps.IMD").write_text(_IMD)
    out = tmp_path / "report.json"
    args = [str(colour) if a == str(img) else a for a in cli_args]
    assert cli.main([*args, "--vendor-ce90", "10", "--route", "cpu", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["grade"] == "A", rep["reasons"]
    assert rep["bias"]["line"][0] == pytest.approx(-3.0, abs=0.05)
    sensor = rep["sensor"]
    assert (sensor["satellite"], sensor["bands"]) == ("WV03", ["B", "G", "R", "N"])
    assert rep["band"] == [3, 2, 1]
    assert (sensor["off_nadir_deg"], sensor["incidence_deg"]) == (34.5, 38.0)
    assert sensor["acquired"] == "2020-01-01T08:30:00+00:00"
    le90 = rep["dem_le90_m"]
    assert 4.0 <= le90 <= 5.66
    assert rep["terrain_error_m"] == pytest.approx(le90 * math.tan(math.radians(38.0)))
    assert rep["warnings"] == [
        "incidence 38.0 degrees is past the 30 degree limit: height errors move the image more",
        f"terrain: a {le90:.1f} m DEM height error (LE90) at this incidence moves the image "
        f"{rep['terrain_error_m']:.1f} m, past the 3 m target",
    ]


def test_cli_bands_option(cli_args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    for bad in ("0", "1,2", "a", "1,2,3,4"):
        with pytest.raises(SystemExit):
            cli.main([*cli_args, "--vendor-ce90", "10", "--bands", bad])
    assert "--bands" in capsys.readouterr().err
    # A band the image does not have is refused before any work.
    assert cli.main([*cli_args, "--vendor-ce90", "10", "--bands", "2"]) == 1
    assert "not in an image of 1 bands" in capsys.readouterr().err


def test_incidence_warning_falls_back_to_off_nadir() -> None:
    p = RegisterParams()
    assert _warnings(SensorMetadata(off_nadir_deg=28.0, incidence_deg=31.0), p, 4.0) == (
        "incidence 31.0 degrees is past the 30 degree limit: height errors move the image more",
    )
    assert _warnings(SensorMetadata(off_nadir_deg=-31.0), p, 4.0)[0].startswith(
        "off-nadir angle (no incidence given) 31.0 degrees"
    )
    assert _warnings(SensorMetadata(off_nadir_deg=29.0), p, 4.0) == ()
    assert _warnings(SensorMetadata(), p, 4.0) == ()


def test_terrain_error_prediction() -> None:
    """A DEM height error dh moves the image dh * tan(incidence); past the target, a warning."""
    assert terrain_error_m(SensorMetadata(), 4.0) is None
    assert terrain_error_m(SensorMetadata(incidence_deg=45.0), 4.0) == pytest.approx(4.0)
    assert terrain_error_m(SensorMetadata(off_nadir_deg=-45.0), 2.0) == pytest.approx(2.0)
    # Corrupt metadata (no view of the ground) gives no prediction, not a negative or huge one.
    assert terrain_error_m(SensorMetadata(incidence_deg=90.0), 4.0) is None
    assert terrain_error_m(SensorMetadata(incidence_deg=100.0), 4.0) is None
    # GLO-30's 4 m LE90 passes the 3 m target beyond 36.9 degrees.
    at36 = SensorMetadata(incidence_deg=36.0)
    assert _warnings(at36, RegisterParams(), 4.0) == (
        "incidence 36.0 degrees is past the 30 degree limit: height errors move the image more",
    )
    at20 = SensorMetadata(incidence_deg=20.0)
    worse = _warnings(at20, RegisterParams(), 10.0)
    assert worse == (
        "terrain: a 10.0 m DEM height error (LE90) at this incidence moves the image 3.6 m, "
        "past the 3 m target",
    )


@settings(deadline=None)
@given(
    angle=st.floats(-89.0, 89.0),
    dh=st.floats(0.1, 50.0),
    k=st.floats(0.1, 10.0),
)
def test_terrain_error_properties(angle: float, dh: float, k: float) -> None:
    """Non-negative, even in the angle, linear in the DEM error and growing with the angle."""
    e = terrain_error_m(SensorMetadata(incidence_deg=angle), dh)
    assert e is not None
    assert e >= 0.0
    assert terrain_error_m(SensorMetadata(incidence_deg=-angle), dh) == pytest.approx(e)
    assert terrain_error_m(SensorMetadata(incidence_deg=angle), k * dh) == pytest.approx(k * e)
    steeper = terrain_error_m(SensorMetadata(incidence_deg=min(abs(angle) + 0.5, 89.5)), dh)
    assert steeper is not None
    assert steeper >= e


def test_a_failing_fallback_keeps_the_first_result(
    scene: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from georeg import pipeline  # noqa: PLC0415

    poor = RegisterResult(grade(GradeInputs.unsolved(5.0)), None, False, 0, 0, None, 1.0,
                          "cpu", "cfog")  # fmt: skip

    def canned(job: JobRoute, **_: object) -> RegisterResult:
        if job.matcher == "sift":
            raise RuntimeError("boom")
        return poor

    monkeypatch.setattr(pipeline, "_register_with", canned)
    img, ref = scene
    r = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=PARAMS)
    assert (r.grade.grade, r.matcher) == (Grade.F, "cfog")
    assert r.warnings == ("matcher cfog graded F; sift failed (RuntimeError: boom); kept cfog",)


@settings(deadline=None)
@given(res=st.floats(0.3, 10.0), share=st.floats(0.15, 0.6))
def test_check_blocks_hold_out_at_most_the_set_share(res: float, share: float) -> None:
    """Uniform tie points: the share within buffer_m of a block stays under max_held_out."""
    params = RegisterParams(max_held_out=share)
    spacing = block_spacing(res, params)
    side = 6 * spacing + params.block_px
    grid = TargetGrid(CRS.from_epsg(32631), from_origin(0.0, side * res, res, res), side, side)
    blocks = CheckBlocks.regular(grid, size=params.block_px, spacing=spacing)
    rng = np.random.default_rng(0)
    # Inside the lattice (no edge effects): from the first block's centre to the last's.
    lo, hi = params.block_px / 2, side - params.block_px / 2
    x, y = rng.uniform(lo, hi, (2, 20_000)) * res
    held = blocks.held_out(x, side * res - y, buffer_m=params.buffer_m).mean()
    assert held <= share + 0.02  # sampling error of 20 000 points


def test_block_spacing_is_set_or_follows_the_resolution() -> None:
    assert block_spacing(2.0, RegisterParams()) == 755  # La Crau's 2 m orthophoto
    assert block_spacing(2.0, RegisterParams(block_spacing_px=1024)) == 1024
    with pytest.raises(ValueError, match="max_held_out"):
        RegisterParams(max_held_out=0.0)
    with pytest.raises(ValueError, match="block_spacing_px"):
        RegisterParams(block_px=256, block_spacing_px=200)


def test_dem_le90_weights_flat_and_steep() -> None:
    p = RegisterParams()
    assert scene_dem_le90_m(0.0, p) == pytest.approx(4.0)
    assert scene_dem_le90_m(1.0, p) == pytest.approx(5.66)
    assert scene_dem_le90_m(0.5, p) == pytest.approx(math.sqrt((16.0 + 5.66**2) / 2))
    # Himalaya fore: nearly all steep at 28.95 degrees incidence passes the 3 m target.
    him = SensorMetadata(incidence_deg=28.95)
    assert terrain_error_m(him, scene_dem_le90_m(0.95, p)) > 3.0
    with pytest.raises(ValueError, match="steep_grade"):
        RegisterParams(steep_grade=0.0)
    with pytest.raises(ValueError, match="LE90"):
        RegisterParams(dem_steep_le90_m=-1.0)


def _graded(g: Grade, ce90: float, route: str, matcher: str) -> RegisterResult:
    base = grade(GradeInputs.unsolved(5.0))
    return RegisterResult(dataclasses.replace(base, grade=g, ce90_m=ce90), None, False, 0, 0,
                          None, 1.0, route, matcher)  # fmt: skip


def _no_steep_fallback(
    scene: tuple[Path, Path], gpu: ComputeDevice, steep: RegisterParams
) -> Iterator[RegisterResult]:
    """Results where the steep fallback does not apply: on a CPU, a scene under the share,
    with it off, or a route or matcher asked for."""
    off = dataclasses.replace(PARAMS, steep_fallback_share=None)
    for device, params, route, matcher in (
        (select_device("cpu"), steep, None, None),
        (gpu, PARAMS, None, None),
        (gpu, off, None, None),
        (gpu, steep, "cpu", None),
        (gpu, steep, None, "cfog"),
    ):
        yield register(*scene, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=params,
                       device=device, route=route, matcher=matcher)  # fmt: skip


@pytest.mark.parametrize(
    ("roma_grade", "kept"),
    [(Grade.A, "roma"), (Grade.C, "cfog"), (None, "cfog")],  # None: RoMa fails
)
def test_steep_scenes_try_roma_after_a_poor_grade(
    scene: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, roma_grade: Grade | None,
    kept: str,
) -> None:  # fmt: skip
    from georeg import pipeline  # noqa: PLC0415
    from georeg.matching import route as route_mod  # noqa: PLC0415

    def canned(job: JobRoute, **_: object) -> RegisterResult:
        if job.matcher == "roma":
            if roma_grade is None:
                raise RuntimeError("boom")
            return _graded(roma_grade, 1.6, "gpu", "roma")
        return _graded(Grade.B, 2.9, "cpu", job.matcher)

    def build(_: object) -> route_mod.TileMatcher:
        return lambda *_: no_matches()

    monkeypatch.setattr(pipeline, "_register_with", canned)
    roma = route_mod.RouteMatcher("learned", build, automatic=False)
    monkeypatch.setitem(route_mod.MATCHERS[Route.GPU], "roma", roma)
    gpu = dataclasses.replace(select_device("cpu"), kind=DeviceKind.MPS)
    img, ref = scene
    steep = dataclasses.replace(PARAMS, steep_fallback_share=0.0)  # the test DEM is gentle
    r = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=steep, device=gpu)
    assert r.matcher == kept
    (note,) = r.warnings
    assert note.startswith("0% of the DEM is steep and matcher cfog graded B")
    assert ("roma failed (RuntimeError: boom)" in note) == (roma_grade is None)
    for other in _no_steep_fallback(scene, gpu, steep):
        assert (other.matcher, other.warnings) == ("cfog", ())


def test_a_steep_scene_says_when_roma_cannot_run(
    scene: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No RoMa weights on the machine: the result says the fallback was not run, and why."""
    from georeg import pipeline  # noqa: PLC0415
    from georeg.matching import route as route_mod  # noqa: PLC0415

    monkeypatch.setattr(pipeline, "_register_with",
                        lambda job, **_: _graded(Grade.B, 2.9, "cpu", job.matcher))  # fmt: skip
    roma = route_mod.RouteMatcher("learned", lambda _: lambda *_: no_matches(), automatic=False,
                                  missing=lambda: "the RoMa weights")  # fmt: skip
    monkeypatch.setitem(route_mod.MATCHERS[Route.GPU], "roma", roma)
    gpu = dataclasses.replace(select_device("cpu"), kind=DeviceKind.MPS)
    img, ref = scene
    steep = dataclasses.replace(PARAMS, steep_fallback_share=0.0)
    r = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=steep, device=gpu)
    assert r.matcher == "cfog"
    assert r.warnings == ("0% of the DEM is steep and matcher cfog graded B; roma was not run "
                          "(it needs the RoMa weights)",)  # fmt: skip
    # Nothing to say where RoMa would not have run anyway.
    for other in _no_steep_fallback(scene, gpu, steep):
        assert other.warnings == ()


def test_roma_follows_a_failed_fallback_on_steep_scenes(
    scene: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from georeg import pipeline  # noqa: PLC0415
    from georeg.matching import route as route_mod  # noqa: PLC0415

    def canned(job: JobRoute, **_: object) -> RegisterResult:
        if job.matcher == "sift":
            raise RuntimeError("boom")
        if job.matcher == "roma":
            return _graded(Grade.A, 1.6, "gpu", "roma")
        return _graded(Grade.D, 9.0, "cpu", "cfog")

    monkeypatch.setattr(pipeline, "_register_with", canned)
    roma = route_mod.RouteMatcher("learned", lambda _: lambda *_: no_matches(), automatic=False)
    monkeypatch.setitem(route_mod.MATCHERS[Route.GPU], "roma", roma)
    gpu = dataclasses.replace(select_device("cpu"), kind=DeviceKind.MPS)
    img, ref = scene
    steep = dataclasses.replace(PARAMS, steep_fallback_share=0.0)
    r = register(img, ref, HEIGHTS, BIASED, vendor_ce90_m=10.0, params=steep, device=gpu)
    assert r.matcher == "roma"
    assert len(r.warnings) == 2  # sift failed, then RoMa ran


def test_write_crop_copies_in_strips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scene: tuple[Path, Path]
) -> None:
    """A crop taller than a strip comes out whole: every strip, the short last one too."""
    monkeypatch.setattr(pipeline, "CROP_STRIP", 7)
    out = tmp_path / "clip.tif"
    pipeline.write_crop(scene[0], out, (101, 53, 30, 41), MODEL)
    with open_image(out) as dst, open_image(scene[0]) as src:
        np.testing.assert_array_equal(
            dst.read(), src.read(window=rasterio.windows.Window(53, 101, 41, 30))
        )
