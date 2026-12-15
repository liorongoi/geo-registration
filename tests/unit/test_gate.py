"""The many-image gate's tool: its synthetic mission, following a job, checking outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform as warp

from georeg import cli, gate
from georeg.jobs.mission import Mission
from georeg.parsers.rpc import read_rpc
from georeg.parsers.rpc_write import parse_rpb, rpc_to_rpb


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("gate")
    gate.make(folder, images=2, side=1000)
    return folder


def test_the_orthophoto_covers_every_image(made: Path) -> None:
    lon, lat = gate._footprints([parse_rpb((made / "truth" / f"img00{i}.RPB").read_text())
                                 for i in (0, 1)])  # fmt: skip
    with rasterio.open(made / "refs" / "ortho.tif") as ortho:
        x, y = warp(CRS.from_epsg(4326), ortho.crs, lon.tolist(), lat.tolist())
        b = ortho.bounds
    assert b.left + 150 < min(x)
    assert max(x) < b.right - 150
    assert b.bottom + 150 < min(y)
    assert max(y) < b.top - 150


def test_make_writes_a_valid_mission(made: Path) -> None:
    mission = Mission.model_validate_json((made / "mission.json").read_text())
    assert [i.name for i in mission.images] == ["img000", "img001"]
    assert mission.joint
    for root in gate.ROOTS:
        assert (made / root).is_dir()
    with rasterio.open(made / "height" / "dem.tif") as dem:
        assert np.all(dem.read(1) == gate.HEIGHT_M)
    vendor = parse_rpb((made / "truth" / "img001.vendor.RPB").read_text())
    delivered = read_rpc(made / "inputs" / "img001.tif")  # the image carries the biased RPC
    assert (delivered.line_off, delivered.samp_off) == pytest.approx(
        (vendor.line_off, vendor.samp_off), abs=1e-9
    )


def test_the_images_see_the_orthophoto_through_the_true_models(made: Path) -> None:
    """Pixel for pixel: a point of the ground has the same value in the image (at the
    true model's pixel) and in the orthophoto, to the image's noise."""
    true = parse_rpb((made / "truth" / "img001.RPB").read_text())
    rng = np.random.default_rng(3)
    line, samp = rng.uniform(50, 950, (2, 400))
    g = true.image_to_ground(line, samp, np.full(line.size, gate.HEIGHT_M))
    with rasterio.open(made / "inputs" / "img001.tif") as img:
        image = img.read(1).astype(np.float64)
    with rasterio.open(made / "refs" / "ortho.tif") as ortho:
        x, y = warp(CRS.from_epsg(4326), ortho.crs, g.lon.tolist(), g.lat.tolist())
        t = ortho.transform
        col, row = (np.asarray(x) - t.c) / t.a, (np.asarray(y) - t.f) / t.e
        ref = ortho.read(1).astype(np.float64)

    def at(a: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:  # bilinear
        r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
        fr, fc = r - r0, c - c0
        return ((1 - fr) * ((1 - fc) * a[r0, c0] + fc * a[r0, c0 + 1])
                + fr * ((1 - fc) * a[r0 + 1, c0] + fc * a[r0 + 1, c0 + 1]))  # fmt: skip

    diff = at(image, line, samp) - at(ref, row - 0.5, col - 0.5)
    assert np.abs(diff).mean() < 6.0  # the noise is 4 DN; half a pixel off would be ~30


def test_the_texture_is_continuous_across_chunks(tmp_path: Path) -> None:
    grid = gate._Grid(CRS.from_epsg(32636), rasterio.Affine(1, 0, 5e5, 0, -1, 4e6), 2 * 4096, 300)
    gate._write_ortho(tmp_path / "o.tif", grid, seed=1)
    with rasterio.open(tmp_path / "o.tif") as src:
        a = src.read(1).astype(np.float64)
    steps = np.abs(np.diff(a, axis=1)).mean(axis=0)
    assert steps[4095] < 3 * np.median(steps)  # no seam where the chunks meet


def _status(state: str, images: list[tuple[str, int, str]]) -> dict[str, Any]:
    return {"job_id": "j1", "state": state, "events": [],
            "images": [{"name": n, "stage": s, "state": st} for n, s, st in images]}  # fmt: skip


def test_follow_times_each_image_until_the_job_ends() -> None:
    script = iter([
        _status("running", [("a", 0, "running"), ("b", 0, "waiting")]),
        _status("running", [("a", 1, "running"), ("b", 0, "running")]),
        _status("done", [("a", 3, "succeeded"), ("b", 3, "succeeded")]),
    ])  # fmt: skip
    posted: list[tuple[str, dict[str, Any]]] = []
    ticks = iter(range(100))

    def api(path: str, body: dict[str, Any] | None = None) -> Any:
        if body is None:
            return next(script)
        posted.append((path, body))
        return {"job_id": "j1"}

    job = gate.follow(api, {"owner": "x"},
                      clock=lambda: float(next(ticks)), sleep=lambda _: None)  # fmt: skip
    assert posted == [("/missions", {"owner": "x"})]
    assert job["state"] == "done"
    assert job["seconds"] == 3.0
    assert job["timeline"]["a"] == {"stage:0": 1.0, "running": 1.0, "stage:1": 2.0,
                                    "stage:3": 3.0, "succeeded": 3.0}  # fmt: skip
    assert job["timeline"]["b"]["waiting"] == 1.0


def test_follow_sees_each_early_export(tmp_path: Path) -> None:
    early = tmp_path / "j1" / "a" / "provisional"
    statuses = [_status("running", [("a", 0, "running")]),
                _status("running", [("a", 1, "running")]),
                _status("done", [("a", 3, "succeeded")])]  # fmt: skip

    def api(path: str, body: dict[str, Any] | None = None) -> Any:
        if body is not None:
            return {"job_id": "j1"}
        if len(statuses) == 2:  # the register task wrote it, as it ended
            early.mkdir(parents=True)
            (early / "a_qa.json").write_text("{}")
        return statuses.pop(0)

    ticks = iter(range(100))
    job = gate.follow(api, {}, output=tmp_path, clock=lambda: float(next(ticks)),
                      sleep=lambda _: None)  # fmt: skip
    assert job["timeline"]["a"]["provisional"] == 2.0


def test_follow_gives_up_after_its_timeout() -> None:
    ticks = iter(range(100))
    with pytest.raises(TimeoutError, match="still running"):
        gate.follow(lambda _, body=None: {"job_id": "j1"} if body else _status("running", []),
                    {}, timeout_s=2, clock=lambda: float(next(ticks)),
                    sleep=lambda _: None)  # fmt: skip


def _finished(made: Path, out: Path, *, fix: bool = True) -> dict[str, Any]:
    """A job that wrote each image's outputs: the true RPC when ``fix``, else the vendor's."""
    for name in ("img000", "img001"):
        folder = out / "j1" / name
        folder.mkdir(parents=True)
        (folder / f"{name}_qa.json").write_text(json.dumps({"grade": "A"}))
        src = made / "truth" / (f"{name}.RPB" if fix else f"{name}.vendor.RPB")
        (folder / f"{name}.RPB").write_text(src.read_text())
    job = _status("done", [("img000", 3, "succeeded"), ("img001", 3, "succeeded")])
    timeline = {"img000": {"succeeded": 8.0}, "img001": {"succeeded": 9.0}}
    return job | {"seconds": 9.0, "timeline": timeline}


def test_check_passes_corrected_outputs(made: Path, tmp_path: Path) -> None:
    report = gate.check(_finished(made, tmp_path), tmp_path, made / "truth", 3.0)
    assert report["passed"]
    assert (report["succeeded"], report["grades"]) == (2, {"A": 2})
    assert (report["first_export_s"], report["last_export_s"]) == (8.0, 9.0)
    assert report["worst_error_p90_m"] == 0.0
    row = report["per_image"]["img001"]
    assert row["before_p90_m"] > 1.0
    assert row["timeline"] == {"succeeded": 9.0}


def test_a_joint_mission_passes_only_with_early_exports(made: Path, tmp_path: Path) -> None:
    job = _finished(made, tmp_path)
    job["timeline"] = {"img000": {"stage:1": 4.0, "provisional": 4.0, "succeeded": 8.0},
                       "img001": {"stage:1": 6.0, "succeeded": 9.0}}  # fmt: skip
    report = gate.check(job, tmp_path, made / "truth", 3.0, joint=True)
    assert (report["passed"], report["not_early"]) == (False, ["img001"])
    job["timeline"]["img001"]["provisional"] = 12.0  # after the block was solved
    assert not gate.check(job, tmp_path, made / "truth", 3.0, joint=True)["passed"]
    job["timeline"]["img001"]["provisional"] = 7.0
    report = gate.check(job, tmp_path, made / "truth", 3.0, joint=True)
    assert report["passed"]
    assert (report["first_provisional_s"], report["last_provisional_s"]) == (4.0, 7.0)
    assert "| first_provisional_s | 4.0 |" in gate.summary(report)
    # An image seen next past the adjustment (it was quick): its register end is then.
    job["timeline"]["img001"] = {"stage:2": 6.0, "provisional": 6.0, "succeeded": 9.0}
    assert gate.check(job, tmp_path, made / "truth", 3.0, joint=True)["passed"]
    for seen in job["timeline"].values():  # the output folder was not watched
        del seen["provisional"]
    report = gate.check(job, tmp_path, made / "truth", 3.0, joint=True)
    assert report["not_early"] == ["img000", "img001"]


def test_check_fails_an_uncorrected_or_missing_output(made: Path, tmp_path: Path) -> None:
    job = _finished(made, tmp_path, fix=False)
    assert not gate.check(job, tmp_path, made / "truth", 3.0)["passed"]
    assert gate.check(job, tmp_path, None, 3.0)["passed"]  # without the truth, only the files count
    (tmp_path / "j1" / "img000" / "img000_qa.json").unlink()
    report = gate.check(job, tmp_path, None, 3.0)
    assert not report["passed"]
    assert report["per_image"]["img000"]["qa"] is False


def test_follow_rides_out_a_coordinator_that_is_away_for_a_while(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate, "MAX_FAILED_POLLS", 2)
    answers: list[Any] = [OSError("reset"), OSError("reset"), _status("done", [])]

    def api(_: str, body: Any = None) -> Any:
        if body is not None:
            return {"job_id": "j1"}
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    ticks = iter(range(100))
    job = gate.follow(api, {"x": 1},
                      clock=lambda: float(next(ticks)), sleep=lambda _: None)  # fmt: skip
    assert job["state"] == "done"
    answers[:] = [OSError("reset")] * 3
    with pytest.raises(OSError, match="reset"):
        gate.follow(api, {"x": 1},
                    clock=lambda: float(next(ticks)), sleep=lambda _: None)  # fmt: skip


@pytest.mark.parametrize(("code", "error"), [(422, ValueError), (503, OSError)])
def test_the_apis_refusal_is_shown(
    monkeypatch: pytest.MonkeyPatch, code: int, error: type[Exception]
) -> None:
    """A refusal ends the run with the API's reason; a server error is waited out."""
    import io  # noqa: PLC0415
    import urllib.error  # noqa: PLC0415

    def refuse(req: Any, timeout: float) -> Any:
        body = io.BytesIO(b'{"detail": ["inputs:img000.tif: no such file"]}')
        raise urllib.error.HTTPError(req.full_url, code, "No", {}, body)  # type: ignore[arg-type]

    monkeypatch.setattr(gate.urllib.request, "urlopen", refuse)
    api = gate.http("http://127.0.0.1:8000")
    with pytest.raises(error, match=rf"POST /missions: {code} .*img000.tif: no such file"):
        api("/missions", {})


def test_http_takes_only_web_addresses() -> None:
    with pytest.raises(ValueError, match="http"):
        gate.http("file:///etc/passwd")
    with pytest.raises(OSError, match="refused"):
        gate.http("http://127.0.0.1:9/")("/health")


def test_the_cli(made: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(["gate", "make", str(tmp_path), "--images", "0"]) == 1
    assert cli.main(["gate", "make", str(tmp_path), "--side", "100"]) == 1
    assert cli.main(["gate", "make", str(tmp_path), "--side", "40000"]) == 1  # OpenCV's limit
    assert cli.main(["gate", "make", str(tmp_path), "--images", "1000"]) == 1  # 50 degrees
    assert cli.main(["gate", "run"]) == 1  # no folder and no mission
    both = ["gate", "run", str(made), "--mission", str(made / "mission.json")]
    assert cli.main(both) == 1
    out = tmp_path / "out"
    job = _finished(made, out)
    for seen in job["timeline"].values():  # a joint mission: exported early
        seen |= {"stage:1": 1.0, "provisional": 1.0}
    monkeypatch.setattr(gate, "http", lambda url: lambda path: [])  # no machine on line
    monkeypatch.setattr(gate, "follow", lambda api, body, poll_s, output: job)
    report, summary = tmp_path / "report.json", tmp_path / "summary.md"
    summary.write_text("earlier steps\n")
    argv = ["gate", "run", "--mission", str(made / "mission.json"), "--output", str(out)]
    assert cli.main([*argv, "--report", str(report), "--summary", str(summary)]) == 0
    assert json.loads(report.read_text())["passed"]
    assert summary.read_text().startswith("earlier steps\n| gate | |")
    assert "| passed | True |" in summary.read_text()
    (out / "j1" / "img001" / "img001.RPB").unlink()
    assert cli.main(argv) == 2


def test_rpb_round_trip_is_exact(made: Path) -> None:
    text = (made / "truth" / "img000.RPB").read_text()
    assert rpc_to_rpb(parse_rpb(text)) == text
