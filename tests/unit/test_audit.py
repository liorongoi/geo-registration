"""The audit log: what is recorded, and that no classified data is ever written."""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from georeg.audit import (
    REDACTED,
    FileAuditLog,
    MemoryAuditLog,
    anchors_in_reports,
    scrub,
    scrub_text,
    worker_actor,
)
from georeg.cli import main
from georeg.coordinator import api
from georeg.jobs import MemoryOrchestrator, Resource, TaskContext, Worker
from georeg.jobs.worker import PermanentTaskError

#: What must never reach the log, and where it hides.
SECRETS = ["hunter2", "s3cr3t-token", "10.20.30.40", "fe80::1ff:fe23:4567:890a",
           "db.internal.example", "5432", "/srv/imagery/secret-site", r"C:\Data\Site",
           r"\\fileserver\share", "35.21234", "31.77788"]  # fmt: skip


#: Random by nature: the chain's hex hashes and the raw float time and duration (the ISO
#: ``time`` stays), which can hold a secret's digits by chance.
_RANDOM = {"prev", "hash", "at", "duration_ms"}


def _dump(log: MemoryAuditLog) -> str:
    return json.dumps([{k: v for k, v in e.as_json().items() if k not in _RANDOM}
                       for e in log.entries(limit=10_000)])  # fmt: skip


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        (
            "connection to georeg@10.20.30.40:5432/georeg refused",
            "connection to [redacted] refused",
        ),
        ("read /srv/imagery/secret-site/scene1.tif", "read scene1.tif"),
        (r"C:\Data\Site\scene.tif is missing", "scene.tif is missing"),
        (r"\\fileserver\share\x\y.tif", "y.tif"),
        (
            "RasterioIOError: /mnt/Imagery Archive/site x/a.tif: no such file",
            "RasterioIOError: a.tif: no such file",
        ),
        (r"N:\Survey Data\inputs\x.tif: no such file", "x.tif: no such file"),
        (r"\\fs01\Survey Data\in\x.tif", "x.tif"),
        (
            "cannot read /data/a.tif: failed, see /var/log/y.txt",
            "cannot read a.tif: failed, see y.txt",
        ),
        ("~/georeg-work/jobs/a.json", "a.json"),
        ("db.internal.example:5432 is down", "[redacted] is down"),
        ("from [fe80::1ff:fe23:4567:890a]:8000", "from [redacted]"),
        ("::1 and 127.0.0.1", "[redacted] and [redacted]"),
        ("https://user:pw@example.org/x", "[redacted]"),
        ("login failed: password=hunter2", "login failed: [redacted]"),
        (
            "graded A, CE90 2.06 m at 12:30:45, ratio 1:2",
            "graded A, CE90 2.06 m at 12:30:45, ratio 1:2",
        ),
        ("inputs:crau/scene.tif", "inputs:crau/scene.tif"),  # stored paths are not folders
    ],
)
def test_text_is_scrubbed(text: str, kept: str) -> None:
    assert scrub_text(text) == kept


@pytest.mark.parametrize("key", ["author", "keypoints", "passes", "connections_max"])
def test_keys_that_only_look_secret_are_kept(key: str) -> None:
    assert scrub({key: "x"}) == {key: "x"}


def test_secrets_and_positions_are_taken_out_by_key() -> None:
    value = {"password": "x", "settings": {"db_dsn": "a", "max_jobs": 3, "API_KEY": "k",
                                           "PGPASSWORD": "p", "authToken": "t"},
             "lon": 3.0, "box": [1, 2], "footprint": "POLYGON(...)", "name": "m1",
             "images": ["a", {"lat": 1.0, "name": "b"}], "when": object()}  # fmt: skip
    out = scrub(value)
    assert isinstance(out, dict)
    assert out["password"] == REDACTED
    assert out["settings"] == {
        "db_dsn": REDACTED,
        "max_jobs": 3,
        "API_KEY": REDACTED,
        "PGPASSWORD": REDACTED,
        "authToken": REDACTED,
    }
    assert out["images"] == ["a", {"name": "b"}]
    assert {"lon", "box", "footprint"}.isdisjoint(out)
    assert out["when"].startswith("<object")


def test_this_machines_names_are_taken_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from georeg import audit  # noqa: PLC0415

    monkeypatch.setattr(socket, "gethostname", lambda: "gpu-node-07")
    monkeypatch.setattr(socket, "getfqdn", lambda: "gpu-node-07.lab.internal")
    audit._host_names.cache_clear()
    try:
        assert scrub_text("worker gpu-node-07/gpu on GPU-NODE-07.lab.internal") == (
            "worker [host]/gpu on [host]"
        )
    finally:
        audit._host_names.cache_clear()
    assert worker_actor("gpu-node-07/gpu") == "worker/gpu"
    assert worker_actor("gpu-node-07/gpu3") == "worker/gpu"  # one of the machine's GPUs
    assert worker_actor("w1") == "worker/w1"


@given(st.tuples(*[st.integers(0, 255)] * 4), st.text(max_size=20), st.text(max_size=20))
def test_no_ip_address_survives(ip: tuple[int, ...], before: str, after: str) -> None:
    address = ".".join(map(str, ip))
    out = scrub_text(f"{before} {address} {after}")
    assert address not in out.split()


def test_long_texts_are_cut() -> None:
    assert len(scrub_text("a" * 5000)) == 500


# ------------------------------------------------------------------- what is recorded


@pytest.fixture
def log() -> MemoryAuditLog:
    return MemoryAuditLog()


@pytest.fixture
def client(log: MemoryAuditLog) -> TestClient:
    return TestClient(api.create_app(MemoryOrchestrator(), audit=log),
                      base_url="http://127.0.0.1:8000")  # fmt: skip


def _job(images: int = 1) -> dict[str, Any]:
    return {"owner": "lior", "images": [{"name": f"img{i}", "stages": [
        {"kind": "a", "resource": "cpu", "tasks": 1}]} for i in range(images)]}  # fmt: skip


def test_every_change_through_the_api_is_recorded(client: TestClient, log: MemoryAuditLog) -> None:
    jid = client.post("/jobs", json=_job(2)).json()["job_id"]
    client.post(f"/jobs/{jid}/pause").raise_for_status()
    client.post(f"/jobs/{jid}/resume", params={"image": "img1"}).raise_for_status()
    settings = client.get("/settings").json()["settings"]
    changed = {"ortho_export": settings["ortho_export"] | {"format": "GeoTIFF"}}
    client.put("/settings", json={"settings": changed, "by": "lior"}).raise_for_status()
    point = {"name": "bm1", "lon": 35.21234, "lat": 31.77788, "source": "gnss", "accuracy_m": 0.05}
    [pid] = client.post("/gcp-library/crau", json={"points": [point], "by": "ana"}).json()["ids"]
    client.delete(f"/gcp-library/crau/{pid}").raise_for_status()
    client.delete(f"/jobs/{jid}").raise_for_status()
    client.get("/jobs").raise_for_status()  # reads are not recorded
    entries = list(reversed(log.entries()))
    assert [(e.actor, e.action) for e in entries] == [
        ("lior", "job.submit"), ("local", "job.pause"), ("local", "job.resume"),
        ("lior", "settings.change"), ("ana", "gcp.add"), ("local", "gcp.remove"),
        ("local", "job.delete")]  # fmt: skip
    assert entries[0].subject == {"job_id": jid}
    assert entries[0].detail == {"images": ["img0", "img1"]}
    assert entries[2].subject == {"job_id": jid, "image": "img1"}
    assert entries[3].detail == {"ortho_export": {"from": settings["ortho_export"],
                                                  "to": changed["ortho_export"]}}  # fmt: skip
    assert entries[4].detail == {"points": 1, "names": ["bm1"]}  # no position
    assert "35.21234" not in _dump(log)  # whole: a timestamp can hold "35.21"


def test_refused_requests_are_recorded(client: TestClient, log: MemoryAuditLog) -> None:
    client.get("/jobs/nope")
    client.get("/jobs", headers={"host": "10.20.30.40:8000"})
    client.get("/jobs", headers={"origin": "https://evil.example"})
    client.post("/jobs", json={"owner": "lior"})
    entries = list(reversed(log.entries()))
    assert [(e.action, e.outcome, e.detail["status"]) for e in entries] == [
        ("request.refused", "refused", 404), ("request.refused", "refused", 400),
        ("request.refused", "refused", 403), ("request.refused", "refused", 422)]  # fmt: skip
    assert entries[0].subject == {"method": "GET", "route": "jobs/{job_id}"}
    assert entries[1].subject == {"method": "GET", "route": "jobs/..."}  # refused before routing
    assert all(e.duration_ms is not None for e in entries)
    assert "10.20.30.40" not in _dump(log)
    assert "evil.example" not in _dump(log)


def test_the_log_is_read_through_the_api(client: TestClient, log: MemoryAuditLog) -> None:
    client.post("/jobs", json=_job()).raise_for_status()
    client.get("/jobs/nope")
    every = client.get("/audit").json()
    assert [e["action"] for e in every] == ["request.refused", "job.submit"]
    assert every[1]["time"].endswith("+00:00")
    assert [e["action"] for e in client.get("/audit", params={"action": "job."}).json()] == [
        "job.submit"]  # fmt: skip
    assert client.get("/audit", params={"since": every[0]["at"] + 1}).json() == []
    assert client.get("/audit", params={"limit": 0}).status_code == 422


def test_the_chain_is_checked_through_the_api_and_the_command(
    client: TestClient, log: MemoryAuditLog, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client.post("/jobs", json=_job()).raise_for_status()
    check = client.get("/audit/verify").json()
    assert (check["intact"], check["entries"], check["broken_at"]) == (True, 1, None)
    assert check["head"] == log.entries()[1].hash  # the check itself is the newest entry
    assert log.entries()[0].action == "audit.verify"
    assert log.verify().intact

    path = tmp_path / "audit.jsonl"
    FileAuditLog(path).record("lior", "job.submit")
    assert main(["audit-verify", "--audit-file", str(path)]) == 0
    assert "1 entries" in capsys.readouterr().out
    path.write_text(path.read_text().replace("lior", "dana"))
    assert main(["audit-verify", "--audit-file", str(path)]) == 2
    assert "broken at audit.jsonl line 1: the entry was changed" in capsys.readouterr().out
    assert main(["audit-verify"]) == 1  # neither store named


def test_workers_record_their_life_and_failed_tasks(log: MemoryAuditLog) -> None:
    q = MemoryOrchestrator()
    q.submit(api.JobIn.model_validate(_job()).spec())

    def fail(ctx: TaskContext) -> None:
        raise PermanentTaskError("cannot read /srv/imagery/secret-site/x.tif on 10.20.30.40")

    worker = Worker(q, f"{socket.gethostname()}/cpu", Resource.CPU, {"a": fail}, audit=log)
    worker.run_once()
    import threading  # noqa: PLC0415

    stop = threading.Event()
    stop.set()
    worker.run(stop)
    failed, started, stopped = reversed(log.entries())
    assert (failed.actor, failed.action, failed.outcome) == ("worker/cpu", "task.failed", "failed")
    assert failed.subject["image"] == "img0"
    assert failed.detail == {"error": "cannot read x.tif on [redacted]", "retry": False}
    assert (started.action, stopped.action) == ("worker.start", "worker.stop")
    assert started.detail["resource"] == "cpu"


def test_a_stopped_task_is_not_a_failure_and_a_missing_handler_is(log: MemoryAuditLog) -> None:
    from georeg.jobs.worker import TaskCancelledError  # noqa: PLC0415

    q = MemoryOrchestrator()
    q.submit(api.JobIn.model_validate(_job()).spec())

    def stopped(ctx: TaskContext) -> None:
        raise TaskCancelledError

    Worker(q, "n/cpu", Resource.CPU, {"a": stopped}, audit=log).run_once()
    assert log.entries() == []
    Worker(q, "n/cpu", Resource.CPU, {}, audit=log).run_once()
    [e] = log.entries()
    assert (e.action, e.detail["retry"]) == ("task.failed", True)
    assert "no handler" in e.detail["error"]


def test_nothing_classified_reaches_the_log(client: TestClient, log: MemoryAuditLog) -> None:
    """Every way in, fed every kind of classified value: none of it is kept."""
    # Requests carrying them, refused or not.
    client.get("/jobs/hunter2", headers={"host": "db.internal.example:5432"})
    client.get("/jobs", headers={"origin": "http://10.20.30.40"})
    client.get("/gcp-library/crau/proposals", params={"image": "inputs:secret-site/x.tif"})
    point = {"name": "10.20.30.40", "lon": 35.21234, "lat": 31.77788, "source": "gnss",
             "accuracy_m": 0.05, "source_name": r"\\fileserver\share\survey"}  # fmt: skip
    client.post("/gcp-library/crau", json={"points": [point], "by": "lior"}).raise_for_status()
    # Anything recorded directly, by a worker or the engine.
    log.record(f"{socket.gethostname()}/gpu", "task.failed", "failed",
               subject={"job_id": "j", "image": r"C:\Data\Site\a.tif"},
               detail={"error": "georeg:s3cr3t-token@db.internal.example:5432/georeg down",
                       "password": "hunter2", "token": "s3cr3t-token",
                       "from": "fe80::1ff:fe23:4567:890a", "dir": "/srv/imagery/secret-site/",
                       "aoi": {"lon": 35.21234, "lat": 31.77788}})  # fmt: skip
    dump = _dump(log)
    assert len(log.entries()) == 5
    for secret in SECRETS:
        if secret.isdigit():
            # A number of its own: "5432", not the digits of a longer number.
            assert not re.search(rf"(?<![0-9]){secret}(?![0-9])", dump), secret
        else:
            assert secret not in dump, secret
    host = socket.gethostname()
    if len(host) >= 3 and host != "localhost":
        assert host not in dump


def test_anchors_are_read_from_reports(tmp_path: Path) -> None:
    h2 = "b" * 64
    runs = tmp_path / "runs" / "j1" / "eo"
    runs.mkdir(parents=True)
    (runs / "eo_qa.json").write_text(json.dumps({"audit": {"head": h2}}))
    (runs / "old_qa.json").write_text(json.dumps({"grade": "A"}))  # from before anchors
    (runs / "bad_qa.json").write_text("{not json")
    (runs / "evil_qa.json").write_text(json.dumps({"audit": {"head": ["x"]}}))
    assert anchors_in_reports([tmp_path / "runs"]) == {h2: "eo_qa.json"}
    assert anchors_in_reports([runs / "eo_qa.json"]) == {h2: "eo_qa.json"}
    with pytest.raises(ValueError, match="no such report or folder: outptus"):
        anchors_in_reports([tmp_path / "outptus"])  # a typo must not pass as "0 anchors"


def test_the_command_checks_the_reports_anchors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "audit.jsonl"
    log = FileAuditLog(path)
    log.record("lior", "job.submit")
    qa = tmp_path / "eo_qa.json"
    qa.write_text(json.dumps({"audit": {"head": log.head()}}))
    assert main(["audit-verify", "--audit-file", str(path), "--reports", str(qa)]) == 0
    assert "1 anchors found" in capsys.readouterr().out
    path.unlink()  # the whole log written again from the start
    FileAuditLog(path).record("lior", "job.submit")
    assert main(["audit-verify", "--audit-file", str(path), "--reports", str(tmp_path)]) == 2
    assert "eo_qa.json (anchor" in capsys.readouterr().out


def test_the_api_checks_the_anchors_the_store_keeps(tmp_path: Path) -> None:
    log = FileAuditLog(tmp_path / "audit.jsonl")
    client = TestClient(api.create_app(MemoryOrchestrator(), audit=log),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    client.post("/jobs", json=_job()).raise_for_status()
    assert log.anchor("job j1 eo") == log.head()
    check = client.get("/audit/verify").json()
    assert (check["intact"], check["anchors"]) == (True, 1)
    anchors = tmp_path / "audit_anchors.jsonl"  # a head this log never held
    with anchors.open("a") as f:
        f.write(json.dumps({"hash": "c" * 64, "where": "job j2 eo", "at": 0}) + "\n")
    check = client.get("/audit/verify").json()
    assert (check["intact"], check["broken_at"]) == (False, "job j2 eo (anchor cccccccccccc)")
    assert log.entries()[0].outcome == "failed"
