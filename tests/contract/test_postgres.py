"""What the PostgreSQL queue adds to the contract: it survives a restart (FR-JOB-007) and
several coordinators can share it."""

from __future__ import annotations

import threading
from collections.abc import Callable

import pg8000.native
import pytest

from georeg.jobs import ImageSpec, JobSpec, JobState, Resource, StageSpec
from georeg.jobs.postgres import PostgresOrchestrator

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
