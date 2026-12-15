"""The Phase 5 gate's scripts (georeg.gate5), against a scripted coordinator."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

from georeg import cli, gate, gate5
from georeg.parsers.rpc_write import parse_rpb, rpc_to_rpb


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("gate5")
    gate.make(folder, images=2, side=1000)
    return folder


class Site:
    """Coordinators whose jobs move on one step at each poll round, in the order given."""

    def __init__(self, steps: dict[str, list[str]]) -> None:
        self.steps = steps  # job id: its states, one a round
        self.submitted: list[str] = []
        self.polls: dict[str, int] = {}

    def __call__(self, path: str, body: dict[str, Any] | None = None) -> Any:
        if body is not None:
            job_id = sorted(self.steps)[len(self.submitted)]
            self.submitted.append(job_id)
            return {"job_id": job_id}
        assert path == "/jobs"
        return [self._step(job_id) for job_id in self.submitted]

    def _step(self, job_id: str) -> dict[str, str]:
        n = self.polls[job_id] = self.polls.get(job_id, -1) + 1
        states = self.steps[job_id]
        return {"job_id": job_id, "state": states[min(n, len(states) - 1)]}


def _ticks() -> Any:
    ticks = iter(range(1000))
    return lambda: float(next(ticks))


def test_jobs_that_start_and_end_in_submission_order_pass() -> None:
    site = Site({"j1": ["running", "running", "done"],
                 "j2": ["queued", "running", "running", "done"],
                 "j3": ["queued", "queued", "running", "running", "done"]})  # fmt: skip
    report = gate5.order(site, [{"m": 1}] * 3, poll_s=0.0, clock=_ticks(), sleep=lambda _: None)
    assert report["passed"], report
    assert site.submitted == ["j1", "j2", "j3"]
    assert [j["started_s"] for j in report["jobs"]] < [j["ended_s"] for j in report["jobs"]]
    assert report["most_running"] == 2
    assert report["states"] == {"done": 3}


def test_a_later_job_that_starts_or_ends_first_fails_the_order() -> None:
    site = Site({"j1": ["queued", "queued", "queued", "running", "done"],
                 "j2": ["running", "done"]})  # fmt: skip
    report = gate5.order(site, [{}, {}], poll_s=0.0, clock=_ticks(), sleep=lambda _: None)
    assert not report["passed"]
    assert report["started_before_an_earlier_job"] == ["j2"]
    assert report["ended_before_an_earlier_job"] == ["j2"]
    # Seen a poll apart or less is in order: the polls do not see more finely.
    assert gate5._out_of_order(["j1", "j2"], {"j1": 5.0, "j2": 4.5}, 1.0) == []
    assert gate5._out_of_order(["j1", "j2", "j3"], {"j1": 5.0, "j3": 9.0}, 1.0) == []


def test_a_failed_job_fails_the_order_gate() -> None:
    site = Site({"j1": ["running", "failed"], "j2": ["queued", "running", "done"]})
    report = gate5.order(site, [{}, {}], poll_s=0.0, clock=_ticks(), sleep=lambda _: None)
    assert not report["passed"]
    assert report["states"] == {"failed": 1, "done": 1}


def _run(folder: Path, made: Path, shift_px: float = 0.0) -> Path:
    """A run's job folder holding the true RPCs, their lines moved by ``shift_px``."""
    for name in ("img000", "img001"):
        text = rpc_to_rpb(parse_rpb((made / "truth" / f"{name}.RPB").read_text()))
        if shift_px:
            moved = lambda m: f"lineOffset = {float(m.group(1)) + shift_px!r}"  # noqa: E731
            text = re.sub(r"lineOffset = ([-+.\dEe]+)", moved, text)
        (folder / name).mkdir(parents=True)
        (folder / name / f"{name}.RPB").write_text(text)
    return folder


def test_runs_whose_rpcs_agree_pass_the_comparison(made: Path, tmp_path: Path) -> None:
    one, other = _run(tmp_path / "a", made), _run(tmp_path / "b", made)
    report = gate5.compare(one, other)
    assert report["passed"]
    assert (report["images"], report["largest_px"], report["missing"]) == (2, 0.0, [])


def test_a_shift_beyond_the_tolerance_or_a_missing_image_fails(made: Path, tmp_path: Path) -> None:
    one = _run(tmp_path / "a", made)
    other = _run(tmp_path / "b", made, shift_px=0.2)
    report = gate5.compare(one, other)
    assert not report["passed"]
    assert report["largest_px"] == pytest.approx(0.2, abs=1e-3)
    assert gate5.compare(one, other, tolerance_px=0.25)["passed"]
    (other / "img001" / "img001.RPB").unlink()
    assert gate5.compare(one, other, tolerance_px=1.0)["missing"] == ["img001"]


def test_a_mission_outlives_its_leader(made: Path) -> None:
    alive = {"a": True, "b": True}
    leads = {"a": True, "b": False}
    jobs = [{"job_id": "old"}]

    def connect(url: str) -> Any:
        def call(path: str, body: dict[str, Any] | None = None) -> Any:
            if not alive[url]:
                raise OSError(f"{url} is down")
            if path == "/health":
                return {"role": "leader" if leads[url] else "standby"}
            if path == "/jobs":
                return jobs
            raise AssertionError(path)

        return call

    def stop() -> None:
        alive["a"] = False
        leads["b"] = True  # the standby takes the lock

    def follow(api: Any, mission: dict[str, Any]) -> dict[str, Any]:
        while alive["a"]:  # the drill stops the leader while the job runs
            pass
        assert api("/health")["role"] == "leader"  # answered by b now
        jobs.append({"job_id": "new"})
        return {"job_id": "new", "state": "done"}

    report = gate5.failover(["a", "b"], {}, stop, after_s=0.0, follow=follow, connect=connect,
                            sleep=lambda _: None)  # fmt: skip
    fo = report["failover"]
    assert fo["passed"]
    assert (fo["stopped"], fo["leader"], fo["lost_jobs"], fo["jobs_before"]) == ("a", "b", [], 1)
    assert fo["takeover_s"] >= 0


def test_a_job_lost_in_the_failover_fails_it() -> None:
    state = {"up": True}
    before = [{"job_id": "old"}]

    def connect(url: str) -> Any:
        def call(path: str, body: dict[str, Any] | None = None) -> Any:
            if path == "/health":
                return {"role": "leader" if (url == "a") == state["up"] else "standby"}
            return before if state["up"] else []

        return call

    def stop() -> None:
        state["up"] = False

    def follow(api: Any, mission: dict[str, Any]) -> dict[str, Any]:
        while state["up"]:
            pass
        return {"job_id": "new", "state": "done"}

    report = gate5.failover(["a", "b"], {}, stop, after_s=0.0, follow=follow, connect=connect,
                            sleep=lambda _: None)  # fmt: skip
    assert report["failover"]["lost_jobs"] == ["old"]
    assert not report["failover"]["passed"]
    with pytest.raises(ValueError, match="two coordinators"):
        gate5.failover(["b"], {}, stop, after_s=0, follow=follow, connect=connect)


def test_no_leader_after_the_stop_fails_the_drill() -> None:
    up = {"a": True}

    def connect(url: str) -> Any:
        def call(path: str, body: dict[str, Any] | None = None) -> Any:
            if path == "/health":
                return {"role": "leader" if url == "a" and up["a"] else "standby"}
            return []

        return call

    def follow(api: Any, mission: dict[str, Any]) -> dict[str, Any]:
        return {"job_id": "j", "state": "done"}

    report = gate5.failover(["a", "b"], {}, lambda: up.update(a=False), after_s=0.0,
                            follow=follow, connect=connect, sleep=lambda _: None)  # fmt: skip
    assert (report["failover"]["leader"], report["failover"]["takeover_s"]) == (None, None)
    assert not report["failover"]["passed"]
    with pytest.raises(ValueError, match="leads"):
        gate5.failover(["a", "b"], {}, lambda: None, after_s=0, follow=follow,
                       connect=connect)  # fmt: skip


def test_a_stop_after_the_mission_or_a_failing_stop_fails_the_drill() -> None:
    up = {"a": True}

    def connect(url: str) -> Any:
        def call(path: str, body: dict[str, Any] | None = None) -> Any:
            if path == "/health":
                return {"role": "leader" if (url == "a") == up["a"] else "standby"}
            return []

        return call

    def follow(api: Any, mission: dict[str, Any]) -> dict[str, Any]:
        return {"job_id": "j", "state": "done"}  # over before the drill's stop

    late = gate5.failover(["a", "b"], {}, lambda: up.update(a=False), after_s=0.0,
                          follow=follow, connect=connect,
                          sleep=lambda s: time.sleep(0.05 if s == 0.0 else 0))  # fmt: skip
    assert late["failover"]["during_mission"] is False
    assert not late["failover"]["passed"]

    def broken() -> None:
        raise OSError("systemctl: permission denied")

    up["a"] = True
    failed = gate5.failover(["a", "b"], {}, broken, after_s=0.0, follow=follow,
                            connect=connect, sleep=lambda _: None)  # fmt: skip
    assert failed["failover"]["stop_error"] == "OSError: systemctl: permission denied"
    assert not failed["failover"]["passed"]


def test_a_distance_that_is_not_a_number_fails_the_comparison(
    made: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate5, "_largest_px", lambda one, other: float("nan"))
    one, other = _run(tmp_path / "a", made), _run(tmp_path / "b", made)
    assert not gate5.compare(one, other)["passed"]


def test_any_of_passes_over_a_coordinator_that_is_down() -> None:
    calls: list[str] = []

    def connect(url: str) -> Any:
        def call(path: str) -> Any:
            calls.append(url)
            if url == "a":
                raise OSError("down")
            return url

        return call

    api = gate5.any_of(["a", "b"], connect)
    assert api("/x") == "b"
    assert api("/x") == "b"  # b first now
    assert calls == ["a", "b", "b"]
    with pytest.raises(OSError, match="down"):
        gate5.any_of(["a"], connect)("/x")


def test_scaling_reports_images_per_hour_and_the_speed_up() -> None:
    runs = [{"passed": True, "images": 10, "seconds": 400.0, "workers": {"gpu": 2}},
            {"passed": True, "images": 10, "seconds": 1000.0, "workers": {"gpu": 1, "cpu": 0}},
            {"passed": True, "images": 10, "seconds": 300.0, "workers": {"gpu": 4}}]  # fmt: skip
    result = gate5.scale(runs)
    assert [r["speedup"] for r in result["runs"]] == [1.0, 2.5, 3.33]
    assert [r["efficiency"] for r in result["runs"]] == [1.0, 1.25, 0.83]
    assert result["runs"][0]["images_per_hour"] == 36.0
    table = gate5.scale_table(result)
    assert table.splitlines()[2].startswith("| 1 gpu, 0 cpu | 1000.0 | 36.0 |")
    with pytest.raises(ValueError, match="sizes"):
        gate5.scale([*runs, {"images": 3, "seconds": 1.0, "workers": {"gpu": 1}}])
    with pytest.raises(ValueError, match="no workers"):
        gate5.scale([{"images": 1, "seconds": 1.0}])
    with pytest.raises(ValueError, match="no worker on line"):
        gate5.scale([{"images": 1, "seconds": 1.0, "workers": {}}])
    for bad in ({"passed": False}, {"seconds": 0.0}):
        with pytest.raises(ValueError, match="did not pass"):
            gate5.scale([*runs, runs[0] | bad])
    with pytest.raises(ValueError, match="kinds"):
        gate5.scale([*runs, runs[0] | {"workers": {"gpu": 2, "cpu": 4}}])


def test_the_workers_on_line_are_counted_by_resource() -> None:
    nodes = [{"online": True, "workers": [{"resource": "gpu"}, {"resource": "cpu"}]},
             {"online": False, "workers": [{"resource": "gpu"}]},
             {"online": True, "workers": [{"resource": "gpu"}]}]  # fmt: skip
    assert gate5.workers_on_line(nodes) == {"cpu": 1, "gpu": 2}


def test_the_cli(made: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    one, other = _run(tmp_path / "a", made), _run(tmp_path / "b", made)
    assert cli.main(["gate", "compare", str(one), str(other)]) == 0
    reports = []
    for n, seconds in ((1, 100.0), (2, 60.0)):
        path = tmp_path / f"r{n}.json"
        path.write_text(
            json.dumps({"passed": True, "images": 2, "seconds": seconds, "workers": {"gpu": n}})
        )
        reports.append(str(path))
    assert cli.main(["gate", "scale", *reports]) == 0
    assert cli.main(["gate", "order", str(made), "--jobs", "1"]) == 1
    site = Site({"j1": ["done"], "j2": ["done"]})
    monkeypatch.setattr(gate, "http", lambda url: site)
    assert cli.main(["gate", "order", str(made), "--jobs", "2", "--poll", "0"]) == 0
    assert site.submitted == ["j1", "j2"]
    # Each job's images from a folder the site names.
    site = Site({"j1": ["done"], "j2": ["done"]})
    folders = {"site-a": ["a1.tif", "a1.RPB"], "site-b": ["b1.ntf", "b2.ntf", "notes.txt"]}
    sent: list[dict[str, Any]] = []

    def coordinator(path: str, body: dict[str, Any] | None = None) -> Any:
        if path.startswith("/storage/inputs?path="):
            rel = path.split("=", 1)[1]
            kinds = {"tif": "raw", "ntf": "raw", "RPB": "rpc", "txt": "other"}
            names = folders[rel]
            return {"cut": False, "kinds": {n: kinds[n.rsplit(".", 1)[1]] for n in names},
                    "files": [{"name": n, "path": f"inputs:{rel}/{n}"} for n in names]}  # fmt: skip
        if body is not None:
            sent.append(body)
        return site(path, body)

    monkeypatch.setattr(gate, "http", lambda url: coordinator)
    argv = ["gate", "order", str(made / "mission.json"), "--poll", "0"]
    assert cli.main([*argv, "--source", "inputs:site-a", "--source", "inputs:site-b"]) == 0
    assert [[i["path"] for i in m["images"]] for m in sent] == [
        ["inputs:site-a/a1.tif"],
        ["inputs:site-b/b1.ntf", "inputs:site-b/b2.ntf"],
    ]
    assert sent[0]["output"] == json.loads((made / "mission.json").read_text())["output"]
    assert cli.main([*argv, "--source", "inputs:site-a"]) == 1  # one job has no order
    with pytest.raises(ValueError, match="root:folder"):
        gate5.from_folder(coordinator, {}, "site-a")
