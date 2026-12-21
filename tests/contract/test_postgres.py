"""What the PostgreSQL queue adds to the contract: it survives a restart (FR-JOB-007) and
several coordinators can share it."""

from __future__ import annotations

import threading
from collections.abc import Callable

import pg8000.native
import pytest

from georeg.jobs import ImageSpec, JobSpec, JobState, Resource, StageSpec
from georeg.jobs.postgres import PostgresOrchestrator, connect_from_dsn

Connect = Callable[[], pg8000.native.Connection]
GPU = Resource.GPU


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def spec(tiles: int = 2) -> JobSpec:
    return JobSpec("ana", (ImageSpec("a", (StageSpec("match", GPU, tiles),
                                           StageSpec("adjust", Resource.CPU))),))  # fmt: skip


def test_the_queue_survives_a_restart(pg_schema: tuple[Connect, str]) -> None:
    connect, prefix = pg_schema
    clock = Clock()
    first = PostgresOrchestrator(connect, schema=prefix, lease_s=10.0, clock=clock)
    jid = first.submit(spec())
    held = first.claim("g1", GPU)
    assert held is not None
    lost = first.claim("g2", GPU)  # its node goes down with the coordinator
    assert lost is not None
    first.renew(held, 0.5, "Matching tile 1 of 2")
    before = first.status(jid)
    first.close()

    # A new coordinator on the same database carries on.
    second = PostgresOrchestrator(connect, schema=prefix, lease_s=10.0, clock=clock)
    assert second.status(jid) == before
    second.complete(held)  # the surviving worker's lease still holds
    clock.now += 11.0
    assert second.expire() == [lost.task_id]  # the lost node's task is queued again
    again = second.claim("g3", GPU)
    assert again is not None
    assert (again.task_id, again.attempt) == (lost.task_id, 2)
    second.complete(again)
    adjust = second.claim("c1", Resource.CPU)
    assert adjust is not None
    second.complete(adjust)
    assert second.status(jid).state is JobState.DONE
    second.close()


def test_a_pc_that_stops_its_workers_loses_no_try(pg_schema: tuple[Connect, str]) -> None:
    connect, prefix = pg_schema
    q = PostgresOrchestrator(connect, schema=prefix, max_attempts=1)
    jid = q.submit(spec(tiles=1))
    for _ in range(3):  # as often as the user likes, on the task's only try
        held = q.claim("pc/gpu", GPU)
        assert held is not None
        assert held.attempt == 1
        assert q.release_all("georeg was stopped") == 1
        assert q.status(jid).state is JobState.RUNNING
    assert q.release_all("georeg was stopped") == 0
    assert any("queued again (georeg was stopped)" in e for e in q.status(jid).events)
    q.close()


def test_coordinators_share_one_queue(pg_schema: tuple[Connect, str]) -> None:
    connect, prefix = pg_schema
    a = PostgresOrchestrator(connect, schema=prefix)  # the database's clock
    b = PostgresOrchestrator(connect, schema=prefix)
    a.submit(spec(tiles=40))
    got: list[str] = []
    lock = threading.Lock()

    def worker(q: PostgresOrchestrator, name: str) -> None:
        while (lease := q.claim(name, GPU)) is not None:
            q.renew(lease, 1.0)
            with lock:
                got.append(lease.task_id)

    threads = [threading.Thread(target=worker, args=(q, f"g{i}"))
               for i, q in enumerate((a, b, a, b))]  # fmt: skip
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(got) == len(set(got)) == 40
    a.close()
    b.close()


def test_settings_are_checked(pg_schema: tuple[Connect, str]) -> None:
    connect, _ = pg_schema
    for bad in ("Jobs", "1jobs", "jobs; DROP TABLE x", ""):
        with pytest.raises(ValueError, match="schema"):
            PostgresOrchestrator(connect, schema=bad)


def test_a_database_not_in_utf8_is_refused(pg_schema: tuple[Connect, str]) -> None:
    connect, prefix = pg_schema

    class Ascii:
        def __init__(self) -> None:
            self.conn = connect()

        def run(self, sql: str, **params: object) -> object:
            return [["SQL_ASCII"]] if sql == "SHOW server_encoding" else self.conn.run(sql)

        def close(self) -> None:
            self.conn.close()

    opened: list[Ascii] = []

    def open_ascii() -> Ascii:
        opened.append(Ascii())
        return opened[-1]

    with pytest.raises(ValueError, match="UTF8 encoding, not SQL_ASCII"):
        PostgresOrchestrator(open_ascii, schema=prefix)  # type: ignore[arg-type]
    for c in opened:
        c.close()


class Flaky:
    """A connection that fails the next statement starting with one of ``fail``."""

    def __init__(self, conn: pg8000.native.Connection) -> None:
        self.conn, self.fail, self.closed = conn, set[str](), False

    def run(self, sql: str, **params: object) -> object:
        for prefix in list(self.fail):
            if sql.startswith(prefix):
                self.fail.discard(prefix)
                raise pg8000.native.InterfaceError("network error")
        return self.conn.run(sql, **params)

    def close(self) -> None:
        self.closed = True
        self.conn.close()


def test_a_broken_connection_is_replaced(pg_schema: tuple[Connect, str]) -> None:
    connect, prefix = pg_schema
    made: list[Flaky] = []

    def flaky() -> pg8000.native.Connection:
        made.append(Flaky(connect()))
        return made[-1]  # type: ignore[return-value]

    q = PostgresOrchestrator(flaky, schema=prefix)
    jid = q.submit(spec())
    # The database went away at the start, in the middle (the rollback fails too) and at
    # the commit of a transaction: each time the error is the original one, and the next
    # call works on a new connection.
    for fail in ({"START"}, {"SELECT", "ROLLBACK"}, {"COMMIT"}):
        made[-1].fail = set(fail)
        before = len(made)
        with pytest.raises(pg8000.native.InterfaceError, match="network error"):
            q.status(jid) if "COMMIT" not in fail else q.log(jid, "x")
        assert made[before - 1].closed
        assert q.status(jid).state is JobState.RUNNING
        assert len(made) == before + 1
    q.close()


def test_connections_of_ended_threads_are_closed(pg_schema: tuple[Connect, str]) -> None:
    connect, prefix = pg_schema
    q = PostgresOrchestrator(connect, schema=prefix)
    jid = q.submit(spec())
    for _ in range(5):  # short-lived threads, as a thread-per-request server has
        t = threading.Thread(target=q.status, args=(jid,))
        t.start()
        t.join()
    open_now = q._opened  # what the test is about
    assert len(open_now) <= 2  # this thread's and the last thread's
    q.close()


@pytest.mark.parametrize(
    "dsn", ["", "user@host/db", "user@host:x/db", "@host:1/db", "user@:1/db", "user@host:1/"]
)
def test_connect_from_dsn_refuses_a_malformed_dsn(dsn: str) -> None:
    with pytest.raises(ValueError, match="expected user@host:port/database"):
        connect_from_dsn(dsn)


def test_images_queued_before_the_kept_counts_get_theirs(pg_schema: tuple[Connect, str]) -> None:
    """A queue from before the images kept their task counts: the first coordinator of
    this version counts them once, and the status reads as it did."""
    connect, prefix = pg_schema
    first = PostgresOrchestrator(connect, schema=prefix)
    jid = first.submit(spec(tiles=3))
    for _ in range(2):  # two of the three match tiles done, one running
        lease = first.claim("g1", GPU)
        assert lease is not None
        first.complete(lease)
    running = first.claim("g1", GPU)
    assert running is not None
    first.renew(running, 0.5)
    before = first.status(jid)
    first.close()
    conn = connect()
    conn.run(f'UPDATE "{prefix}".images SET total_tasks = 0, done_tasks = 0, '  # noqa: S608
             "stage_tasks = 0, stage_kind = ''")  # fmt: skip
    conn.close()
    second = PostgresOrchestrator(connect, schema=prefix)
    assert second.status(jid) == before
    assert before.images[0].message == "match: 2 of 3 done"
    second.close()
