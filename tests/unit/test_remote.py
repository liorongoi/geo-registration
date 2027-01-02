"""Workers on other machines, through the coordinator's gRPC service: what a worker token
allows, a whole task through the worker loop, and the coordinator's address rules."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from georeg import cli
from georeg.audit import FileAuditLog, MemoryAuditLog
from georeg.coordinator import api
from georeg.coordinator.worker_tokens import MemoryWorkerTokenStore, WorkerTokens
from georeg.jobs import (
    Ask,
    ImageSpec,
    JobSpec,
    LeaseLostError,
    MemoryOrchestrator,
    NeedsAnswerError,
    Resource,
    StageSpec,
    TaskContext,
    UnknownJobError,
    Worker,
)
from georeg.jobs import remote as remote_module
from georeg.jobs.cache import FetchedRoots
from georeg.jobs.mission import Mission
from georeg.jobs.remote import (
    RemoteAuditLog,
    RemoteError,
    RemoteQueue,
    WorkerService,
    read_token,
    serve_workers,
    system_cas,
)
from georeg.jobs.storage import StorageRoots

GPU, CPU = Resource.GPU, Resource.CPU


@dataclasses.dataclass
class Site:
    queue: MemoryOrchestrator
    audit: MemoryAuditLog
    tokens: WorkerTokens
    url: str

    def client(self, machine: str) -> RemoteQueue:
        secret, _ = self.tokens.issue(machine, "root")
        return RemoteQueue(self.url, secret)

    def job(self, payload: str = "", images: tuple[str, ...] = ("a",)) -> str:
        stages = (StageSpec("match", GPU),)
        return self.queue.submit(JobSpec("dana", tuple(ImageSpec(i, stages) for i in images),
                                         payload))  # fmt: skip


@pytest.fixture
def site() -> Iterator[Site]:
    queue, audit = MemoryOrchestrator(lease_s=30.0), MemoryAuditLog()
    tokens = WorkerTokens(MemoryWorkerTokenStore())

    def machine(secret: str | None) -> str | None:
        token = tokens.check(secret)
        return None if token is None else token.machine

    server, port = serve_workers(WorkerService(queue, machine, audit), "127.0.0.1:0", threads=4)
    yield Site(queue, audit, tokens, f"http://127.0.0.1:{port}")
    server.stop(None)


def test_a_worker_runs_a_task_through_the_coordinator(site: Site) -> None:
    job = site.job(payload='{"mission": 1}')
    remote = site.client("vm-01")
    seen: dict[str, object] = {}

    def match(ctx: TaskContext) -> None:
        seen["payload"] = remote.payload(ctx.lease.job_id)
        seen["status"] = remote.status(ctx.lease.job_id).owner
        remote.log(ctx.lease.job_id, "a: matched on vm-01")
        ctx.report(0.5, "matching")

    worker = Worker(remote, "vm-01/gpu", GPU, {"match": match},
                    audit=RemoteAuditLog(remote))  # fmt: skip
    assert worker.run_once()
    assert seen == {"payload": '{"mission": 1}', "status": "dana"}
    status = site.queue.status(job)
    assert status.state == "done"
    assert "a: matched on vm-01" in status.events
    remote.close()


def test_a_question_and_its_answer_go_through_the_coordinator(site: Site) -> None:
    job = site.job()
    remote = site.client("vm-01")
    answers: list[str | None] = []

    def match(ctx: TaskContext) -> None:
        answers.append(ctx.answer("bands"))
        if answers[-1] is None:
            raise NeedsAnswerError(Ask("bands", "Which bands?", ("RGB", "NIR")))

    worker = Worker(remote, "vm-01/gpu", GPU, {"match": match})
    assert worker.run_once()
    [question] = site.queue.questions(job)
    site.queue.answer(job, question.id, "NIR", by="dana")
    assert worker.run_once()
    assert answers == [None, "NIR"]
    assert site.queue.status(job).state == "done"


def test_a_failure_is_reported_and_audited_by_the_coordinator(site: Site) -> None:
    job = site.job()
    remote = site.client("vm-01")

    def match(ctx: TaskContext) -> None:
        raise RuntimeError("out of film")

    Worker(remote, "vm-01/gpu1", GPU, {"match": match}, audit=RemoteAuditLog(remote)).run_once()
    [entry] = [e for e in site.audit.entries() if e.action == "task.failed"]
    assert entry.actor == "worker/gpu"  # which of the machine's GPUs is not its concern
    assert entry.detail["machine"] == "vm-01"
    assert "out of film" in str(entry.detail["error"])
    again = remote.claim("vm-01/gpu", GPU)  # tried again
    assert again is not None
    assert again.job_id == job
    assert again.attempt == 2


def test_without_a_valid_token_nothing_is_served(site: Site) -> None:
    site.job()
    for secret in ("", "gwk_unknown", "grt_an-mcp-token"):
        with pytest.raises(RemoteError, match="no valid worker token"):
            RemoteQueue(site.url, secret).claim("vm-01/gpu", GPU)
    secret, token = site.tokens.issue("vm-01", "root")
    remote = RemoteQueue(site.url, secret)
    assert remote.claim("vm-01/gpu", GPU) is not None
    site.tokens.remove(token.id)
    with pytest.raises(RemoteError, match="no valid worker token"):
        remote.claim("vm-01/gpu", GPU)


def test_a_machine_acts_only_as_its_own_workers(site: Site) -> None:
    site.job()
    mine, theirs = site.client("vm-01"), site.client("vm-02")
    for worker in ("vm-02/gpu", "vm-01x/gpu", "vm-01/gpu/x", "vm-0"):
        with pytest.raises(RemoteError, match="is not machine"):
            mine.claim(worker, GPU)
    lease = theirs.claim("vm-02", GPU)  # a worker named after its machine
    assert lease is not None
    for call in (mine.renew, mine.complete, lambda x: mine.fail(x, "no")):
        with pytest.raises(RemoteError, match="is not machine"):
            call(lease)
    theirs.complete(lease)


def test_a_worker_reads_only_the_jobs_it_holds_a_task_of(site: Site) -> None:
    held, other = site.job("held"), site.job("other")
    remote = site.client("vm-01")
    with pytest.raises(LeaseLostError, match="holds no task"):
        remote.payload(held)  # nothing claimed yet
    lease = remote.claim("vm-01/gpu", GPU)
    assert lease is not None
    assert lease.job_id == held
    assert remote.payload(held) == "held"
    with pytest.raises(LeaseLostError, match="holds no task"):
        remote.payload(other)
    # A lease forged to name the other job still reads the job of the task it holds.
    remote._held[lease.task_id] = dataclasses.replace(lease, job_id=other)
    assert remote.payload(other) == "held"
    remote._held[lease.task_id] = lease
    remote.complete(lease)
    with pytest.raises(LeaseLostError, match="holds no task"):
        remote.payload(held)  # reported: no longer held


def test_a_lost_lease_is_the_queues_own_error(site: Site) -> None:
    job = site.job()
    remote = site.client("vm-01")
    lease = remote.claim("vm-01/gpu", GPU)
    assert lease is not None
    site.queue.stop(job)
    with pytest.raises(LeaseLostError):
        remote.renew(lease, 0.5)
    with pytest.raises(LeaseLostError):
        remote.complete(lease)
    stale = dataclasses.replace(lease, attempt=lease.attempt + 1)
    with pytest.raises(LeaseLostError):
        remote.fail(stale, "late")


def test_the_queues_refusals_keep_their_kind(site: Site) -> None:
    site.job()
    remote = site.client("vm-01")
    lease = remote.claim("vm-01/gpu", GPU)
    assert lease is not None
    with pytest.raises(ValueError, match="progress"):
        remote.renew(lease, 2.0)
    with pytest.raises(UnknownJobError):
        remote.answers(lease.job_id, "no-such-image")
    with pytest.raises(ValueError, match="gpu-preferred"):
        remote.claim("vm-01/gpu", Resource.GPU_PREFERRED)


def test_a_malformed_request_is_refused_and_never_fails_an_image(site: Site) -> None:
    remote = site.client("vm-01")
    # RemoteError, not ValueError: a worker of another version gets its task tried again.
    with pytest.raises(RemoteError, match="not a lease"):
        remote._call("Complete", {"lease": {"task_id": "x"}})
    with pytest.raises(RemoteError, match="malformed"):
        remote._call("Claim", {"resource": "gpu"})
    with pytest.raises(RemoteError, match="JSON object"):
        remote._call("Claim", [])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("entry", "message"),
    [({"actor": "dana", "action": "task.failed"}, "worker/gpu or worker/cpu"),
     ({"actor": "worker/gpu1", "action": "task.failed"}, "worker/gpu or worker/cpu"),
     ({"actor": "worker/gpu", "action": "worker.token.removed"}, "does not record"),
     ({"actor": "worker/gpu", "action": "task.failed", "subject": "x"}, "JSON objects"),
     ({"actor": "worker/gpu", "action": "task.failed", "duration_ms": "1"}, "milliseconds")],
)  # fmt: skip
def test_a_worker_records_only_its_own_kinds_of_entry(
    site: Site, entry: dict[str, object], message: str
) -> None:
    with pytest.raises(RemoteError, match=message):
        site.client("vm-01")._call("Record", entry)
    assert site.audit.entries() == []


def test_an_exported_image_anchors_the_coordinators_log(tmp_path: Path) -> None:
    queue, audit = MemoryOrchestrator(), FileAuditLog(tmp_path / "audit.jsonl")
    audit.record("dana", "job.submit")
    tokens = WorkerTokens(MemoryWorkerTokenStore())
    service = WorkerService(queue, lambda s: (t := tokens.check(s)) and t.machine, audit)
    server, port = serve_workers(service, "127.0.0.1:0", threads=2)
    try:
        secret, _ = tokens.issue("vm-01", "root")
        remote = RemoteQueue(f"http://127.0.0.1:{port}", secret)
        log = RemoteAuditLog(remote)
        job = queue.submit(JobSpec("dana", (ImageSpec("a", (StageSpec("x", CPU),)),)))
        assert log.anchor(f"job {job} a") is None  # no task of it held
        assert remote.claim("vm-01/cpu", CPU) is not None
        head = log.anchor(f"job {job} a")
        assert head is not None
        assert audit.anchors() == {head: f"job {job} a"}
    finally:
        server.stop(None)


def test_a_renewal_answered_after_the_report_does_not_bring_the_task_back(site: Site) -> None:
    job = site.job()
    remote = site.client("vm-01")
    lease = remote.claim("vm-01/gpu", GPU)
    assert lease is not None
    renewed = remote.renew(lease, 0.5)
    remote.complete(renewed)
    remote._keep(renewed, renewed=True)  # as a late heartbeat reply would
    assert remote._held == {}
    with pytest.raises(LeaseLostError, match="holds no task"):
        remote.payload(job)


def test_the_systems_cas_are_trusted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "ca.pem").write_bytes(b"-----BEGIN CERTIFICATE-----\nsite\n")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "ca.pem"))
    assert system_cas().startswith(b"-----BEGIN CERTIFICATE-----\nsite")  # type: ignore[union-attr]


def test_unreachable_coordinator_is_a_connection_error() -> None:
    with pytest.raises(ConnectionError, match="cannot be reached"):
        RemoteQueue("http://127.0.0.1:9", "gwk_x").claim("m/gpu", GPU)


def test_an_audit_entry_that_cannot_be_sent_is_not_an_error() -> None:
    RemoteAuditLog(RemoteQueue("http://127.0.0.1:9", "gwk_x")).record("worker/gpu", "x")


@pytest.mark.parametrize(
    "url",
    ["coordinator:443", "ftp://c", "https://", "http://coordinator.site:8080",
     "http://10.0.0.5", "https://c/path", "https://u@c", "https://c?x=1"],
)  # fmt: skip
def test_the_coordinators_address_is_checked(url: str) -> None:
    with pytest.raises(ValueError, match=r"https://|plain http"):
        RemoteQueue(url, "gwk_x")


@pytest.mark.parametrize("url", ["https://c.site", "https://[::1]:8443", "http://localhost:1",
                                 "http://[::1]:5"])  # fmt: skip
def test_good_addresses(url: str) -> None:
    RemoteQueue(url, "gwk_x").close()


def test_the_token_file(tmp_path: Path) -> None:
    (tmp_path / "t").write_text("gwk_secret\n# comment\n")
    assert read_token(tmp_path / "t") == "gwk_secret"
    (tmp_path / "e").write_text("\n")
    with pytest.raises(ValueError, match="no worker token"):
        read_token(tmp_path / "e")


def test_a_worker_keeps_working_while_the_coordinator_is_away(site: Site) -> None:
    remote = RemoteQueue("http://127.0.0.1:9", "gwk_x")
    worker = Worker(remote, "m/cpu", CPU, {}, poll_s=0.01)
    stop = threading.Event()
    t = threading.Thread(target=worker.run, args=(stop,))
    t.start()
    stop.wait(0.1)
    stop.set()
    t.join(5)
    assert not t.is_alive()


def test_administrators_issue_list_and_remove_worker_tokens() -> None:
    audit = MemoryAuditLog()
    app = api.create_app(MemoryOrchestrator(), audit=audit)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    made = client.post("/admin/worker-tokens", json={"machine": "vm-07"})
    assert made.status_code == 201
    body = made.json()
    assert body["token"].startswith("gwk_")
    assert body["machine"] == "vm-07"
    assert app.state.worker_tokens.check(body["token"]).machine == "vm-07"
    [listed] = client.get("/admin/worker-tokens").json()
    assert listed == {k: v for k, v in body.items() if k != "token"}
    assert client.post("/admin/worker-tokens", json={"machine": "a/b"}).status_code == 422
    assert client.delete(f"/admin/worker-tokens/{body['id']}").status_code == 204
    assert client.delete(f"/admin/worker-tokens/{body['id']}").status_code == 404
    assert client.get("/admin/worker-tokens").json() == []
    actions = [e.action for e in audit.entries()]
    assert "worker.token.issued" in actions
    assert "worker.token.removed" in actions


def test_the_command_line_serves_workers_and_runs_one_remotely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served: dict[str, object] = {}

    def serve(queue: MemoryOrchestrator, *a: object, **kw: object) -> None:
        served["queue"], served["tokens"] = queue, kw["worker_tokens"]
        secret, _ = kw["worker_tokens"].issue("vm-09", "root")  # type: ignore[attr-defined]
        (tmp_path / "token").write_text(secret)
        port = capture["port"]
        started: dict[str, object] = {}

        def start(queue: object, roots: object, resources: object, name: str,
                  audit: object, *, send: object) -> tuple[threading.Event,
                                                           list[threading.Thread]]:  # fmt: skip
            started.update(queue=queue, roots=roots, name=name, audit=audit, send=send)
            return threading.Event(), []

        monkeypatch.setattr(cli, "_start_workers", start)
        assert cli.main(["worker", "--coordinator", f"http://127.0.0.1:{port}",
                         "--token-file", str(tmp_path / "token"), "--name", "vm-09",
                         "--resource", "cpu"]) == 0  # fmt: skip
        remote = started["queue"]
        assert isinstance(remote, RemoteQueue)
        assert isinstance(started["audit"], RemoteAuditLog)
        queue.submit(JobSpec("dana", (ImageSpec("a", (StageSpec("x", CPU),)),)))
        assert remote.claim("vm-09/cpu", CPU) is not None  # through the served port
        # A machine that cannot see the share: the coordinator's files, through a cache.
        assert cli.main(["worker", "--coordinator", f"http://127.0.0.1:{port}",
                         "--token-file", str(tmp_path / "token"), "--name", "vm-09",
                         "--resource", "cpu", "--cache", str(tmp_path / "cache"),
                         "--cache-gb", "2"]) == 0  # fmt: skip
        fetched = started["roots"]
        assert isinstance(fetched, FetchedRoots)
        assert fetched.cache.limit == 2 * 2**30

    capture: dict[str, int] = {}
    real = remote_module.serve_workers

    def serve_workers(*a: Any, **kw: Any) -> tuple[Any, int]:
        server, capture["port"] = real(*a, **kw)
        return server, capture["port"]

    monkeypatch.setattr(api, "serve", serve)
    monkeypatch.setattr(remote_module, "serve_workers", serve_workers)
    assert cli.main(["serve", "--worker-port", "0"]) == 0
    assert served


@pytest.mark.parametrize(
    ("argv", "message"),
    [(["worker", "--coordinator", "https://c", "--dsn", "u@h:1/d"], "not both"),
     (["worker", "--coordinator", "https://c"], "--token-file"),
     (["worker", "--dsn", "u@h:1/d", "--cache", "c"], "--cache is for"),
     (["worker", "--coordinator", "https://c", "--root", f"a={Path(__file__).parent}",
       "--cache", "c"],
      "--cache is for"),
     (["worker", "--coordinator", "https://c", "--cache", "c"], "--cache-gb"),
     (["serve", "--worker-port", "0", "--worker-tls-cert", "c.pem"], "go together")],
)  # fmt: skip
def test_command_line_refusals(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    monkeypatch.setattr(api, "serve", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "_local_resources", lambda: [CPU])
    assert cli.main(argv) == 1
    assert message in capsys.readouterr().err


def test_a_cache_holds_some_bytes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["worker", "--cache-gb", "0"])
    assert "above 0" in capsys.readouterr().err


def test_a_worker_goes_on_to_the_next_coordinator_it_can_reach(site: Site) -> None:
    site.job()
    secret, _ = site.tokens.issue("vm-01", "root")
    gone = "http://127.0.0.1:1"  # nothing listens there
    remote = RemoteQueue([gone, site.url], secret)
    assert remote.claim("vm-01/gpu", GPU) is not None
    assert remote._at == 1  # and stays with the one it reached
    remote.close()
    with pytest.raises(ConnectionError, match="cannot be reached"):
        RemoteQueue([gone], secret).claim("vm-01/gpu", GPU)
    with pytest.raises(ValueError, match="at least one"):
        RemoteQueue([], secret)


def test_a_worker_reads_the_files_of_an_image_added_to_its_job(tmp_path: Path) -> None:
    for name in ("a.tif", "b/b.tif", "o.tif", "d.tif"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"x")

    def mission(path: str) -> Mission:
        return Mission.model_validate({
            "owner": "dana", "images": [{"path": path}], "ortho": "in:o.tif", "dem": ["in:d.tif"],
            "output": "in:out", "vendor_ce90_m": 5, "adjustment": "image",
            "route": "cpu"}).growing()  # fmt: skip

    queue = MemoryOrchestrator()
    job_id = queue.submit(mission("in:a.tif").job_spec())
    service = WorkerService(queue, lambda _: "m", MemoryAuditLog(),
                            roots=StorageRoots({"in": tmp_path}))  # fmt: skip

    def reads(path: str) -> bool:
        lease = queue.claim("m/cpu", CPU)
        assert lease is not None
        request = {"lease": remote_module._lease_out(lease), "path": path}
        return service.stat("m", request) is not None

    assert reads("in:a.tif")
    queue.extend(job_id, lambda now: Mission.model_validate_json(now)
                 .with_more(mission("in:b/b.tif").images).job_spec(only={"b"}))  # fmt: skip
    assert reads("in:b/b.tif")
