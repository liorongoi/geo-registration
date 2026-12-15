"""Leadership among a site's coordinators, without a database (the drill against
PostgreSQL is tests/contract/test_failover.py)."""

from __future__ import annotations

import argparse

import pytest
from fastapi.testclient import TestClient

from georeg import cli
from georeg.coordinator import api
from georeg.coordinator.leader import AlwaysLeads, Leadership
from georeg.jobs import MemoryOrchestrator, Resource
from georeg.jobs.remote import RemoteQueue


def test_a_coordinator_that_cannot_reach_the_database_does_not_lead() -> None:
    work: list[str] = []

    def connect() -> object:
        raise OSError("refused")

    leader = Leadership(connect, "s", lambda: work.append("lead"),  # type: ignore[arg-type]
                        lambda: work.append("follow"))  # fmt: skip
    assert not leader.step()
    leader.start()
    leader.stop()
    assert work == []


def test_a_coordinator_alone_leads() -> None:
    work: list[str] = []
    alone = AlwaysLeads(lambda: work.append("lead"), lambda: work.append("follow"))
    alone.start()
    assert alone.leading
    alone.stop()
    assert work == ["lead", "follow"]


@pytest.mark.parametrize(("leading", "role"), [(True, "leader"), (False, "standby")])
def test_health_says_whether_this_coordinator_leads(leading: bool, role: str) -> None:
    app = api.create_app(MemoryOrchestrator())
    app.state.leader = type("L", (), {"leading": leading})()
    assert TestClient(app, base_url="http://127.0.0.1:8000").get("/health").json() == {
        "status": "ok",
        "role": role,
    }


def test_a_coordinator_with_a_database_tries_for_the_lead() -> None:
    assert cli._lead(argparse.Namespace(dsn="")) is None
    args = argparse.Namespace(dsn="georeg@127.0.0.1:1/x", password_file=None, schema="s")
    make = cli._lead(args)
    assert make is not None
    leader = make(lambda: None, lambda: None)
    assert isinstance(leader, Leadership)
    assert not leader.step()  # nothing listens on port 1


def test_a_worker_goes_on_to_the_next_coordinator_it_can_reach() -> None:
    from georeg.audit import MemoryAuditLog  # noqa: PLC0415
    from georeg.coordinator.worker_tokens import MemoryWorkerTokenStore, WorkerTokens  # noqa: PLC0415
    from georeg.jobs import ImageSpec, JobSpec, StageSpec  # noqa: PLC0415
    from georeg.jobs.remote import WorkerService, serve_workers  # noqa: PLC0415

    queue, tokens = MemoryOrchestrator(), WorkerTokens(MemoryWorkerTokenStore())

    def machine(secret: str | None) -> str | None:
        token = tokens.check(secret)
        return None if token is None else token.machine

    server, port = serve_workers(WorkerService(queue, machine, MemoryAuditLog()), "127.0.0.1:0")
    try:
        queue.submit(JobSpec("lior", (ImageSpec("a", (StageSpec("k", Resource.CPU),)),)))
        secret, _ = tokens.issue("vm-01", "root")
        gone = "http://127.0.0.1:1"  # nothing listens there
        remote = RemoteQueue([gone, f"http://127.0.0.1:{port}"], secret)
        assert remote.claim("vm-01/cpu", Resource.CPU) is not None
        assert remote._at == 1  # and stays with the one it reached
        remote.close()
        with pytest.raises(ConnectionError, match="cannot be reached"):
            RemoteQueue([gone], secret).claim("vm-01/cpu", Resource.CPU)
    finally:
        server.stop(None)
    with pytest.raises(ValueError, match="at least one"):
        RemoteQueue([], "t")


def test_a_worker_whose_coordinator_goes_silent_moves_on_next_time() -> None:
    import grpc  # noqa: PLC0415

    from georeg.jobs import remote as remote_module  # noqa: PLC0415

    class Silent(grpc.RpcError):
        def code(self) -> grpc.StatusCode:
            return grpc.StatusCode.DEADLINE_EXCEEDED

        def details(self) -> str:
            return "deadline"

        def trailing_metadata(self) -> tuple[()]:
            return ()

    queue = RemoteQueue(["http://127.0.0.1:1", "http://127.0.0.1:2"], "t")
    calls: list[str] = []

    def silent(e: remote_module._Endpoint) -> None:
        calls.append(e.url)
        raise Silent

    with pytest.raises(ConnectionError):
        queue._on_any(silent)
    assert calls == ["http://127.0.0.1:1"]  # not sent again: it may have been carried out
    assert queue._at == 1  # but the next call goes to the other coordinator
    queue.close()
