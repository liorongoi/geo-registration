"""The worker machines' store, in memory and in PostgreSQL: the same behaviour."""

from __future__ import annotations

import time
from collections.abc import Iterator

import pytest

from georeg.jobs.nodes import (
    MemoryNodeStore,
    NodeReport,
    NodeStore,
    PostgresNodeStore,
    WorkerState,
)


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Iterator[NodeStore]:
    if request.param == "memory":
        yield MemoryNodeStore()
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresNodeStore(connect, schema)
    yield s
    s.close()


def report(machine: str, **kw: object) -> NodeReport:
    return NodeReport(machine, "1.0", "AMD EPYC", 16, **kw)  # type: ignore[arg-type]


def test_the_latest_report_of_each_machine_is_kept(store: NodeStore) -> None:
    store.report(report("vm-02"))
    store.report(report("vm-01", ram_total_mb=65536))
    full = report("vm-02", gpu="L40S", gpu_total_mb=46068, gpu_used_mb=12000,
                  disk_free_mb={"outputs": 900}, seconds_per_task={"register": 41.5},
                  workers=(WorkerState("vm-02/gpu", "gpu", "register", "j1", "a", 3.5),
                           WorkerState("vm-02/cpu", "cpu")))  # fmt: skip
    before = time.time()
    store.report(full)
    [one, two] = store.nodes()
    assert (one.report.machine, one.report.ram_total_mb) == ("vm-01", 65536)
    assert two.report == full
    assert one.seen_at <= two.seen_at
    assert abs(two.seen_at - before) < 60  # the coordinator's (or its database's) clock
    assert store.forget("vm-01")
    assert not store.forget("vm-01")
    assert [n.report.machine for n in store.nodes()] == ["vm-02"]
