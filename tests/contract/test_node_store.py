"""The worker machines' store, in memory and in PostgreSQL: the same behaviour."""

from __future__ import annotations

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
    store.report(report("vm-02"), 10.0)
    store.report(report("vm-01", ram_total_mb=65536), 11.0)
    full = report("vm-02", gpu="L40S", gpu_total_mb=46068, gpu_used_mb=12000,
                  disk_free_mb={"outputs": 900}, seconds_per_task={"register": 41.5},
                  workers=(WorkerState("vm-02/gpu", "gpu", "register", "j1", "a", 3.5),
                           WorkerState("vm-02/cpu", "cpu")))  # fmt: skip
    store.report(full, 12.0)
    [one, two] = store.nodes()
    assert (one.report.machine, one.seen_at, one.report.ram_total_mb) == ("vm-01", 11.0, 65536)
    assert (two.report, two.seen_at) == (full, 12.0)
    assert store.forget("vm-01")
    assert not store.forget("vm-01")
    assert [n.report.machine for n in store.nodes()] == ["vm-02"]
