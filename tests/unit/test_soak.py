"""The load and soak tests (georeg.soak), against a scripted coordinator."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from georeg import cli, soak
from georeg.jobs.nodes import rss_mb


class Site:
    """A coordinator whose jobs each run for ``polls`` job-list reads, then end as the next
    of ``ends`` says (``done``; ``done-failed``, done with a failed image; ``stopped``;
    ``done`` when it runs out); its machines lose 10 MiB of free RAM a sample."""

    def __init__(self, polls: int = 2, ends: list[str] | None = None) -> None:
        self.polls, self.ends = polls, list(ends or [])
        self.jobs: dict[str, dict[str, Any]] = {}
        self.missions: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self.free = 8000
        self.lock = threading.Lock()
        self.calls: list[str] = []

    def __call__(self, path: str, body: dict[str, Any] | None = None, *,  # noqa: PLR0911
                 method: str | None = None) -> Any:  # fmt: skip
        with self.lock:
            self.calls.append(path)
        if method == "DELETE":
            self.deleted.append(path.rsplit("/", 1)[1])
            return None
        if body is not None:
            if body.get("refuse"):
                raise ValueError("POST /missions: 422: no such image")
            job_id = f"{len(self.jobs) + 1:032x}"
            self.missions.append(body)
            images = [{"state": "succeeded"}] * len(body["images"])
            self.jobs[job_id] = {
                "job_id": job_id,
                "state": "queued",
                "seen": 0,
                "submitted_at": float(len(self.jobs)),
                "images": images,
            }
            return {"job_id": job_id}
        if path == "/health":
            return {"status": "ok"}
        if path == "/admin/nodes":
            self.free -= 10
            return [{"machine": "w1", "online": True, "ram_available_mb": self.free,
                     "ram_total_mb": 16000, "gpu_used_mb": None}]  # fmt: skip
        if path == "/jobs":
            return [dict(j) for j in self.jobs.values()]
        if path.startswith("/jobs/"):
            j = self.jobs[path.rsplit("/", 1)[1]]
            if j["state"] in ("queued", "running"):
                j["seen"] += 1
                if j["seen"] > self.polls:
                    end = self.ends.pop(0) if self.ends else "done"
                    j["state"] = end.removesuffix("-failed")
                    if end == "done-failed":
                        j["images"] = [{"state": "failed"}, *j["images"][1:]]
                else:
                    j["state"] = "running"
            return dict(j)
        return []


def _ticks(step: float = 30.0) -> Any:
    t = [0.0]

    def clock() -> float:
        t[0] += step
        return t[0]

    return clock


MISSIONS = [
    {"images": [{"path": "a/1.tif"}, {"path": "a/2.tif"}]},
    {"images": [{"path": "b/1.tif"}]},
]


def test_rounds_of_every_folder_with_jobs_in_flight(tmp_path: Path) -> None:
    site = Site(ends=["done", "done-failed", "stopped"])
    for n in range(1, 5):
        (tmp_path / f"{n:032x}").mkdir()
    run = soak.Soak(site, MISSIONS, concurrent=2, rounds=2, sample_s=60.0, poll_s=0.0,
                    delete_done=True, output=tmp_path, clock=_ticks(),
                    sleep=lambda _: None)  # fmt: skip
    report = run.run()
    # Two rounds of the two folders, in order: a, b, a, b.
    assert [len(m["images"]) for m in site.missions] == [2, 1, 2, 1]
    assert report["jobs"] == {"done": 3, "stopped": 1}
    assert report["images"] == 6
    assert report["images_failed"] == 1
    # Only the jobs all done are deleted, with their folders; the others are kept.
    kept = {j["job_id"] for j in report["per_job"] if j["state"] != "done" or j["images_failed"]}
    assert len(site.deleted) == 2
    assert not kept & set(site.deleted)
    assert {p.name for p in tmp_path.iterdir()} == kept
    assert report["in_flight_at_end"] == 0
    # Free RAM falls steadily: the trend shows it, per hour.
    assert report["free_ram_mb_per_hour"]["w1"] < 0
    assert report["lowest_free_ram_mb"]["w1"] < 8000
    assert report["api"]["jobs_ms"]["p50"] is not None
    assert report["coordinator_rss_mb"] is None
    assert "| Images | 6 (1 failed) |" in soak.summary(report)


def test_ctrl_c_ends_the_jobs_in_flight_then_stops_then_raises() -> None:
    site = Site(polls=3)
    run = soak.Soak(site, MISSIONS, concurrent=2, poll_s=0.0, clock=_ticks(),
                    sleep=lambda _: None)  # fmt: skip
    presses = iter([run.interrupt])
    run.sleep = lambda _: next(presses, lambda: None)()
    report = run.run()
    assert len(site.missions) == 2  # none submitted after the Ctrl-C
    assert report["jobs"] == {"done": 2}

    site = Site(polls=100)
    run = soak.Soak(site, MISSIONS, concurrent=2, poll_s=0.0, clock=_ticks(),
                    sleep=lambda _: run.interrupt())  # fmt: skip
    report = run.run()
    assert report["in_flight_at_end"] == 2
    assert report["jobs"] == {}
    with pytest.raises(KeyboardInterrupt):
        run.interrupt()  # a third press


def test_refused_missions_are_reported_and_the_soak_goes_on() -> None:
    site = Site(polls=0)
    report = soak.Soak(site, [{"refuse": True, "images": []}, MISSIONS[1]], rounds=2,
                       poll_s=0.0, clock=_ticks(), sleep=lambda _: None).run()  # fmt: skip
    assert report["refused"] == {"POST /missions: 422: no such image": 2}
    assert report["jobs"] == {"done": 2}
    with pytest.raises(ValueError, match="goes with --delete-done"):
        soak.Soak(site, MISSIONS, output=Path())


def test_an_unreachable_coordinator_is_counted_not_fatal() -> None:
    site = Site(polls=1)
    down = [3]

    def flaky(path: str, body: Any = None, **kw: Any) -> Any:
        if path.startswith("/jobs/") and down[0] > 0:
            down[0] -= 1
            raise OSError("connection refused")
        return site(path, body, **kw)

    report = soak.Soak(flaky, MISSIONS[:1], rounds=1, poll_s=0.0, clock=_ticks(),
                       sleep=lambda _: None).run()  # fmt: skip
    assert report["jobs"] == {"done": 1}
    assert report["unreachable_polls"] >= 1


def test_refusals() -> None:
    with pytest.raises(ValueError, match="at least one"):
        soak.Soak(Site(), [])
    with pytest.raises(ValueError, match="1 or more"):
        soak.Soak(Site(), MISSIONS, concurrent=0)
    with pytest.raises(ValueError, match="1 or more"):
        soak.load(Site(), clients=0)


def test_trends() -> None:
    assert soak.slope_per_hour([0, 1800, 3600], [100, 50, 0]) == -100.0
    assert soak.slope_per_hour([0, 10, 20], [1, 2, 3]) is None  # under a minute
    assert soak.slope_per_hour([0, 1800, 3600], [1, None, 3]) is None  # too few
    assert soak._quarters([1, 1, 5, 5, 9, 9, 9, 9]) == (1.0, 9.0)
    assert soak._quarters([1, 2]) == (None, None)
    assert soak._percentiles([])["p50"] is None


def test_the_coordinators_memory_is_followed_on_linux() -> None:
    site = Site(polls=0)
    report = soak.Soak(site, MISSIONS[:1], rounds=1, poll_s=0.0, pid=os.getpid(),
                       clock=_ticks(), sleep=lambda _: None).run()  # fmt: skip
    if sys.platform == "linux":
        assert report["coordinator_rss_mb"]["last"] > 0
    assert rss_mb(2**22 + 7) is None  # no such process


def test_load_reads_every_path_with_many_clients() -> None:
    site = Site()
    site("/missions", {"images": []})
    report = soak.load(site, clients=4, requests=60)
    assert report["calls"] == 60
    assert set(report["latency_ms"]) == {
        p.replace("{job_id}", f"{1:032x}") for p in soak.LOAD_PATHS
    }
    assert report["error_count"] == 0


def test_load_leaves_out_a_job_when_there_is_none_and_counts_errors() -> None:
    def failing(path: str, body: Any = None) -> Any:
        if path == "/aois":
            raise ValueError("GET /aois: 403 Forbidden")
        return []

    report = soak.load(failing, clients=2, requests=20)
    assert "/jobs/{job_id}" not in report["latency_ms"]
    assert report["error_count"] >= 3
    assert any("/aois" in e for e in report["errors"])
    report = soak.load(failing, clients=1, seconds=0.0)
    assert report["calls"] == 0


def test_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
             capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    site = Site(polls=0)
    listing = {
        "cut": False,
        "kinds": {"1.tif": "raw"},
        "files": [{"name": "1.tif", "path": "a/1.tif"}],
    }

    def api(path: str, body: Any = None, **kw: Any) -> Any:
        return listing if path.startswith("/storage/") else site(path, body, **kw)

    monkeypatch.setattr("georeg.gate.http", lambda url: api)
    mission = tmp_path / "mission.json"
    mission.write_text(json.dumps({"output": "outputs:soak"}))
    out, samples = tmp_path / "soak.json", tmp_path / "samples.jsonl"
    args = ["soak", str(mission), "--source", "inputs:a", "--rounds", "2", "--poll", "0",
            "--report", str(out), "--samples", str(samples)]  # fmt: skip
    assert cli.main(args) == 0
    report = json.loads(out.read_text())
    assert report["sources"] == ["inputs:a"]
    assert report["jobs"] == {"done": 2}
    assert site.missions[0] == {"output": "outputs:soak", "images": [{"path": "a/1.tif"}]}
    assert samples.read_text().count("\n") >= 2
    assert "| Soak |" in capsys.readouterr().out
    assert cli.main(["load", "--requests", "12", "--clients", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["calls"] == 12
