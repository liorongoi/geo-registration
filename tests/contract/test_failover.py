"""The failover drill: a site's leading coordinator goes, a standby takes over, and the
jobs in the queue, running ones included, carry on (NFR-OPS-002, NFR-OPS-003; plan, Phase
5)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pg8000.native

from georeg.audit import MemoryAuditLog
from georeg.coordinator.leader import Leadership
from georeg.coordinator.worker_tokens import MemoryWorkerTokenStore, WorkerTokens
from georeg.jobs import ImageSpec, JobSpec, JobState, Resource, StageSpec, Worker
from georeg.jobs.postgres import PostgresOrchestrator
from georeg.jobs.remote import RemoteQueue, WorkerService, serve_workers

Connect = Callable[[], pg8000.native.Connection]
CPU = Resource.CPU


class _Coordinator:
    """One coordinator of the site: the workers' gRPC service and a try for the lead."""

    def __init__(self, connect: Connect, schema: str, tokens: WorkerTokens) -> None:
        self.queue = PostgresOrchestrator(connect, schema=schema, lease_s=30.0)

        def machine(secret: str | None) -> str | None:
            token = tokens.check(secret)
            return None if token is None else token.machine

        self.server, port = serve_workers(WorkerService(self.queue, machine, MemoryAuditLog()),
                                          "127.0.0.1:0", threads=4)  # fmt: skip
        self.url = f"http://127.0.0.1:{port}"
        self.work: list[str] = []
        self.leader = Leadership(connect, schema, lambda: self.work.append("lead"),
                                 lambda: self.work.append("follow"), every_s=0.05)  # fmt: skip

    def crash(self) -> None:
        """Gone with no goodbye: its service stops and its session is cut."""
        self.server.stop(None)
        conn = self.leader._conn
        assert conn is not None
        conn.close()  # the server ends the session, and the lock with it


def test_a_standby_takes_over_and_running_jobs_carry_on(
    pg_schema: tuple[Connect, str],
) -> None:
    connect, schema = pg_schema
    tokens = WorkerTokens(MemoryWorkerTokenStore())
    a, b = _Coordinator(connect, schema, tokens), _Coordinator(connect, schema, tokens)
    try:
        assert a.leader.step()
        assert not b.leader.step()  # one leads, the other stands by
        assert (a.work, b.work) == (["lead"], [])
        stages = (StageSpec("k", CPU),)
        job = a.queue.submit(JobSpec("lior", tuple(ImageSpec(i, stages) for i in "xyz")))
        secret, _ = tokens.issue("vm-01", "root")
        remote = RemoteQueue([a.url, b.url], secret)
        running = remote.claim("vm-01/cpu", CPU)  # through the leader
        assert running is not None

        a.crash()
        b.leader.start()  # the standby's own loop, trying every 0.05 s
        took = time.monotonic()
        while not b.leader.leading and time.monotonic() - took < 5:
            time.sleep(0.01)
        assert b.leader.leading, "the standby did not take over"
        assert b.work == ["lead"]

        # The task running on the worker keeps its lease through the standby, and ends.
        renewed = remote.renew(running, 0.5, "half way")
        remote.complete(renewed)
        done = threading.Event()
        Worker(remote, "vm-01/cpu", CPU, {"k": lambda ctx: None}).run_once()
        Worker(remote, "vm-01/cpu", CPU, {"k": lambda ctx: done.set()}).run_once()
        assert done.is_set()
        assert b.queue.status(job).state is JobState.DONE  # nothing lost
        remote.close()
    finally:
        b.leader.stop()
        b.server.stop(None)
        a.server.stop(None)
        for q in (a.queue, b.queue):
            q.close()


def test_a_leader_that_loses_its_lock_stops_leading(pg_schema: tuple[Connect, str]) -> None:
    connect, schema = pg_schema
    work: list[str] = []
    leader = Leadership(connect, schema, lambda: work.append("lead"),
                        lambda: work.append("follow"))  # fmt: skip
    assert leader.step()
    conn = leader._conn
    assert conn is not None
    admin = connect()
    [[pid]] = conn.run("SELECT pg_backend_pid()")
    admin.run("SELECT pg_terminate_backend(:p)", p=pid)  # cut by the server
    admin.close()
    assert not leader.step()  # it finds out at its next check
    assert work == ["lead", "follow"]
    assert leader.step()  # and leads again once it can
    leader.stop()
    assert work == ["lead", "follow", "lead", "follow"]


def test_the_lock_is_per_schema(pg_schema: tuple[Connect, str]) -> None:
    connect, schema = pg_schema
    one = Leadership(connect, schema, lambda: None, lambda: None)
    other = Leadership(connect, schema + "_b", lambda: None, lambda: None)
    try:
        assert one.step()
        assert other.step()  # another site's coordinators on the same server
    finally:
        one.stop()
        other.stop()
