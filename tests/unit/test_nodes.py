"""Worker machines' reports: what is gathered, how speeds move, the reporter, the admin API
and the reports sent through the coordinator's gRPC service."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from georeg.audit import MemoryAuditLog, NullAuditLog
from georeg.coordinator import api
from georeg.jobs import (
    ImageSpec,
    JobSpec,
    MemoryOrchestrator,
    Resource,
    StageSpec,
    TaskContext,
    Worker,
    nodes,
)
from georeg.jobs.nodes import (
    OFFLINE_S,
    MemoryNodeStore,
    Node,
    NodeReport,
    Reporter,
    Speeds,
    WorkerState,
    gather,
    stamped,
)
from georeg.jobs.remote import RemoteError, RemoteQueue, WorkerService, serve_workers
from georeg.jobs.storage import StorageRoots

CPU = Resource.CPU


def test_speeds_are_a_moving_average() -> None:
    s = Speeds()
    s.add("register", 10.0)
    s.add("register", 20.0)
    s.add("export", 1.0)
    s.add("bad kind!", 1.0)  # not a kind's name: passed over
    s.add("export", -1.0)
    assert s.snapshot() == {"register": 13.0, "export": 1.0}


def test_a_worker_measures_its_tasks_and_says_what_it_runs() -> None:
    q = MemoryOrchestrator()
    q.submit(JobSpec("dana", (ImageSpec("a", (StageSpec("x", CPU),)),)))
    seen: list[WorkerState] = []

    def handler(ctx: TaskContext) -> None:
        seen.append(worker.state())

    worker = Worker(q, "m/cpu", CPU, {"x": handler})
    assert worker.state() == WorkerState("m/cpu", "cpu")
    assert worker.run_once()
    [busy] = seen
    assert (busy.task_kind, busy.image) == ("x", "a")
    assert busy.running_s >= 0
    assert set(worker.speeds.snapshot()) == {"x"}
    assert worker.state().task_kind == ""


def test_this_machine_is_gathered(tmp_path: Path) -> None:
    roots = StorageRoots({"outputs": tmp_path})
    w = Worker(MemoryOrchestrator(), "m/cpu", CPU, {})
    speeds = Speeds()
    speeds.add("register", 5.0)
    r = gather("m", roots, [w], speeds)
    assert (r.machine, r.threads >= 1, r.seconds_per_task) == ("m", True, {"register": 5.0})
    assert r.disk_free_mb["outputs"] > 0
    assert r.workers == (WorkerState("m/cpu", "cpu"),)
    total, _available = nodes.ram_mb()
    assert total is None or total > 0
    assert NodeReport.from_json(r.to_json()) == r


def test_a_long_image_path_keeps_its_end() -> None:
    q = MemoryOrchestrator()
    long = "inputs:" + "d/" * 200 + "scene.tif"
    q.submit(JobSpec("dana", (ImageSpec(long, (StageSpec("x", CPU),)),)))
    seen: list[WorkerState] = []
    worker = Worker(q, "m/cpu", CPU, {"x": lambda ctx: seen.append(worker.state())})
    worker.run_once()
    assert seen[0].image.endswith("scene.tif")
    assert len(seen[0].image) == nodes.MAX_TEXT


def test_failures_in_a_row_log_one_traceback(caplog: pytest.LogCaptureFixture) -> None:
    def fail(_: NodeReport) -> None:
        raise ConnectionError("away")

    r = Reporter(lambda: NodeReport("m", "1", "cpu", 4), fail)
    for _ in range(3):
        r.once()
    assert [bool(rec.exc_info) for rec in caplog.records] == [True, False, False]


def test_a_missing_root_is_left_out(tmp_path: Path) -> None:
    roots = StorageRoots({"gone": tmp_path / "gone"})
    assert nodes.disk_free_mb(roots) == {}


@pytest.mark.parametrize(
    "bad",
    [{"machine": "a b"}, {"threads": -1}, {"gpu_total_mb": -5}, {"ram_total_mb": True},
     {"seconds_per_task": {"x": -1.0}}, {"seconds_per_task": {"no way": 1.0}},
     {"version": "v" * 65}, {"workers": [{"name": "x" * 301, "resource": "cpu"}]},
     {"workers": [{"name": "w", "resource": "cpu", "running_s": "long"}]},
     {"workers": [{"name": "w"}]}, {"disk_free_mb": {"a": "lots"}}, {"extra": 1},
     {"version": ["v"]}, {"threads": True}, {"disk_free_mb": {"x" * 200: 1}},
     {"disk_free_mb": {"a": -5}}, {"disk_free_mb": {"a": float("inf")}},
     {"seconds_per_task": {"x": float("nan")}}, {"machine": "a/b"}],
)  # fmt: skip
def test_a_report_is_checked(bad: dict[str, Any]) -> None:
    good = NodeReport("m", "1", "cpu", 4).to_json()
    with pytest.raises(ValueError):  # noqa: PT011 (each case its own message)
        NodeReport.from_json({**good, **bad})


def test_the_reporter_sends_until_stopped_and_survives_failures() -> None:
    sent: list[NodeReport] = []
    calls = [0]

    def make() -> NodeReport:
        calls[0] += 1
        if calls[0] == 1:
            raise OSError("disk gone")
        return NodeReport("m", "1", "cpu", 4)

    stop = threading.Event()
    t = Reporter(make, sent.append, every_s=0.01).start(stop)
    while len(sent) < 2:
        stop.wait(0.01)
    stop.set()
    t.join(5)
    assert not t.is_alive()
    assert sent[0].machine == "m"


def test_stamped_reports_carry_the_coordinators_time() -> None:
    store = MemoryNodeStore()
    stamped(store, clock=lambda: 42.0)(NodeReport("m", "1", "cpu", 4))
    assert store.nodes()[0].seen_at == 42.0


def test_a_node_is_off_line_once_unheard_of() -> None:
    n = Node(NodeReport("m", "1", "cpu", 4), 100.0)
    assert n.view(100.0 + OFFLINE_S - 1)["online"]
    assert not n.view(100.0 + OFFLINE_S)["online"]


def test_reports_through_the_coordinator_are_held_to_the_tokens_machine() -> None:
    store = MemoryNodeStore()
    service = WorkerService(MemoryOrchestrator(), lambda t: t, NullAuditLog(), store,
                            clock=lambda: 7.0)  # fmt: skip
    server, port = serve_workers(service, "127.0.0.1:0", threads=2)
    try:
        remote = RemoteQueue(f"http://127.0.0.1:{port}", "vm-01")
        remote.report(NodeReport("vm-01", "1", "cpu", 8))
        assert [(n.report.machine, n.seen_at) for n in store.nodes()] == [("vm-01", 7.0)]
        with pytest.raises(RemoteError, match="is not machine"):
            remote.report(NodeReport("vm-02", "1", "cpu", 8))
        with pytest.raises(RemoteError, match="not a node report"):
            remote._call("Report", {"report": {"machine": "vm-01", "bogus": 1}})
    finally:
        server.stop(None)


def test_administrators_see_and_forget_machines() -> None:
    audit, store = MemoryAuditLog(), MemoryNodeStore()
    store.report(NodeReport("vm-01", "1", "cpu", 8), 1.0)
    client = TestClient(api.create_app(MemoryOrchestrator(), audit=audit, nodes=store),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    [node] = client.get("/admin/nodes").json()
    assert (node["machine"], node["online"]) == ("vm-01", False)  # last heard at t=1
    assert client.delete("/admin/nodes/vm-01").status_code == 204
    assert client.delete("/admin/nodes/vm-01").status_code == 404
    assert client.delete("/admin/nodes/a%20b").status_code == 422
    assert client.get("/admin/nodes").json() == []
    assert "node.forgotten" in [e.action for e in audit.entries()]
