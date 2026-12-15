"""Prometheus metrics (ADR 0017): the text a scrape gets, and who may scrape."""

from __future__ import annotations

import re
import urllib.error
import urllib.request

import pytest

from georeg.cli import main
from georeg.coordinator import api
from georeg.coordinator.metrics import CONTENT_TYPE, _Allowed, render, scraper, serve_metrics
from georeg.jobs.model import QueueStats
from georeg.jobs.nodes import OFFLINE_S, Node, NodeReport, WorkerState

STATS = QueueStats({"running": 2, "queued": 1}, {("ready", "gpu"): 7, ("leased", "gpu"): 2},
                   oldest_queued_at=1000.0)  # fmt: skip
GPU_BOX = NodeReport(
    "gpu-box", "0.0.1", "Xeon", 32, gpu="RTX", gpu_total_mb=24576, gpu_used_mb=1024,
    ram_total_mb=65536, ram_available_mb=32768, disk_free_mb={"inputs": 2048},
    workers=(WorkerState("gpu-box/gpu", "gpu", task_kind="match"),
             WorkerState("gpu-box/cpu", "cpu")),
    seconds_per_task={"match": 4.5},
)  # fmt: skip


def samples(text: str) -> dict[str, float]:
    return {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1])
            for line in text.splitlines() if not line.startswith("#")}  # fmt: skip


def test_a_scrape_shows_the_queue_and_each_machine() -> None:
    old = Node(NodeReport("old-box", "0.0.1", "i7", 8), seen_at=100.0 - OFFLINE_S)
    text = render(STATS, [Node(GPU_BOX, seen_at=100.0), old], wall=1060.0, clock=101.0)
    got = samples(text)
    assert got['georeg_jobs{state="queued"}'] == 1
    assert got['georeg_tasks{state="ready",resource="gpu"}'] == 7
    # The autoscaler's series are there at zero too.
    assert got['georeg_tasks{state="ready",resource="cpu"}'] == 0
    assert got["georeg_queue_wait_seconds"] == 60
    assert got['georeg_node_up{machine="gpu-box"}'] == 1
    assert got['georeg_node_up{machine="old-box"}'] == 0  # not heard from lately
    assert got['georeg_node_gpu_used_bytes{machine="gpu-box"}'] == 1024 * 2**20
    assert 'georeg_node_gpu_used_bytes{machine="old-box"}' not in got
    # A silent machine's last report is not shown as now: its workers are not on line.
    silent = Node(GPU_BOX, seen_at=100.0 - OFFLINE_S)
    assert "georeg_node_workers{" not in render(STATS, [silent], wall=0.0, clock=101.0)
    assert got['georeg_node_disk_free_bytes{machine="gpu-box",root="inputs"}'] == 2048 * 2**20
    assert got['georeg_node_workers{machine="gpu-box",resource="gpu",state="busy"}'] == 1
    assert got['georeg_node_workers{machine="gpu-box",resource="cpu",state="idle"}'] == 1
    assert got['georeg_task_seconds{machine="gpu-box",kind="match"}'] == 4.5
    # Every family is announced once, before its samples.
    assert text.count("# TYPE georeg_tasks gauge") == 1


def test_an_empty_queue_has_waited_nothing() -> None:
    got = samples(render(QueueStats({}, {}, None), [], wall=5.0, clock=5.0))
    assert got["georeg_queue_wait_seconds"] == 0


def test_label_values_are_escaped() -> None:
    odd = QueueStats({'a"b\\c\nd': 1}, {}, None)
    assert 'georeg_jobs{state="a\\"b\\\\c\\nd"} 1' in render(odd, [], wall=0.0, clock=0.0)


@pytest.mark.parametrize(
    ("client", "ok"),
    [("127.0.0.1", True), ("::1", True), ("::ffff:10.1.2.3", True), ("10.1.2.3", True),
     ("10.2.0.1", False), ("192.168.0.1", False), ("testclient", False)],
)  # fmt: skip
def test_only_this_machine_and_the_allowed_networks_scrape(client: str, ok: bool) -> None:
    assert _Allowed(["10.1.0.0/16"])(client) is ok


def test_the_metrics_are_served_and_a_failed_read_says_so() -> None:
    calls = {"fail": False}

    def stats() -> QueueStats:
        if calls["fail"]:
            raise OSError("the database is down")
        return STATS

    server = serve_metrics(scraper(stats, lambda: [Node(GPU_BOX, 0.0)]), "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=5) as r:  # noqa: S310
            assert r.headers["Content-Type"] == CONTENT_TYPE
            assert b'georeg_node_up{machine="gpu-box"}' in r.read()
        with pytest.raises(urllib.error.HTTPError) as no_page:
            urllib.request.urlopen(f"{url}/other", timeout=5)  # noqa: S310
        assert no_page.value.code == 404
        no_page.value.close()
        calls["fail"] = True
        with pytest.raises(urllib.error.HTTPError) as down:
            urllib.request.urlopen(f"{url}/metrics", timeout=5)  # noqa: S310
        assert down.value.code == 503
        down.value.close()
    finally:
        server.shutdown()
        server.server_close()


def test_serve_starts_the_metrics_beside_the_app(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scraped: list[bytes] = []

    def fake_serve(*_: object, **__: object) -> None:  # while it serves, Prometheus scrapes
        port = re.search(r"metrics: port (\d+)", capsys.readouterr().err)
        assert port is not None
        with urllib.request.urlopen(f"http://127.0.0.1:{port[1]}/metrics", timeout=5) as r:
            scraped.append(r.read())

    monkeypatch.setattr(api, "serve", fake_serve)
    assert main(["serve", "--metrics-port", "0", "--metrics-allow", "10.0.0.0/8"]) == 0
    assert b"georeg_queue_wait_seconds 0" in scraped[0]
