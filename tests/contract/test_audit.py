"""The audit log's stores: in memory, in a JSON-lines file, in the queue's PostgreSQL."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pg8000.native
import pytest

from georeg.audit import AuditLog, FileAuditLog, MemoryAuditLog, PostgresAuditLog

Connect = Callable[[], pg8000.native.Connection]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


@pytest.fixture(params=["memory", "file", "postgres"])
def log(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[AuditLog]:
    clock = Clock()
    if request.param == "memory":
        yield MemoryAuditLog(clock)
    elif request.param == "file":
        yield FileAuditLog(tmp_path / "audit" / "audit.jsonl", clock)
    else:
        connect, schema = request.getfixturevalue("pg_schema")
        store = PostgresAuditLog(connect, schema, clock)
        yield store
        store.close()


def test_entries_come_back_newest_first_and_filtered(log: AuditLog) -> None:
    log.record("lior", "job.submit", subject={"job_id": "j1"}, detail={"images": ["a", "b"]})
    log.record("worker/gpu", "image.graded", subject={"job_id": "j1", "image": "a"},
               detail={"grade": "A", "ce90_m": 2.1})  # fmt: skip
    log.record("local", "request.refused", "refused", detail={"status": 400}, duration_ms=1.234)
    every = log.entries()
    assert [e.action for e in every] == ["request.refused", "image.graded", "job.submit"]
    assert every[0].outcome == "refused"
    assert every[0].duration_ms == 1.2
    assert every[1].detail == {"grade": "A", "ce90_m": 2.1}
    assert every[2].subject == {"job_id": "j1"}
    assert every[2].at == 1001.0
    assert [e.action for e in log.entries(action="job.")] == ["job.submit"]
    assert [e.action for e in log.entries(since=1002.0)] == ["request.refused", "image.graded"]
    assert len(log.entries(limit=1)) == 1
    assert every[2].as_json()["time"] == "1970-01-01T00:16:41.000+00:00"


def test_an_entry_is_scrubbed_whatever_store_keeps_it(log: AuditLog) -> None:
    detail = {"db_password": "hunter2", "lon": 35.2, "note": "from 10.1.2.3 via /srv/x/y.tif"}
    log.record("lior", "settings.change", detail=detail)
    [e] = log.entries()
    assert e.detail == {"db_password": "[redacted]", "note": "from [redacted] via y.tif"}


def test_a_store_that_fails_does_not_fail_the_action(caplog: pytest.LogCaptureFixture) -> None:
    class Broken(MemoryAuditLog):
        def _write(self, entry: object) -> None:
            raise OSError("disk full")

    Broken().record("lior", "job.submit")  # no exception
    assert "audit entry job.submit not kept" in caplog.text


def test_the_file_rolls_over(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = FileAuditLog(path, max_bytes=400, backups=2)
    for n in range(20):
        log.record("lior", f"job.n{n}")
    assert path.with_name("audit.jsonl.1").exists()
    assert path.with_name("audit.jsonl.2").exists()
    assert not path.with_name("audit.jsonl.3").exists()
    assert log.entries(limit=1)[0].action == "job.n19"


def test_a_line_cut_short_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = FileAuditLog(path)
    log.record("lior", "job.submit")
    with path.open("a") as f:
        f.write('{"at": 1734.5, "act')
    assert [e.action for e in log.entries()] == ["job.submit"]
    without = FileAuditLog(tmp_path / "b.jsonl", max_bytes=200, backups=0)
    for n in range(5):
        without.record("lior", f"job.n{n}")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["audit.jsonl", "b.jsonl"]


def test_actions_are_found_by_their_start_only(log: AuditLog) -> None:
    log.record("lior", "job_x")
    log.record("lior", "jobs")
    assert [e.action for e in log.entries(action="job_")] == ["job_x"]
    assert log.entries(action="%") == []


def test_postgres_entries_outlive_the_process(pg_schema: tuple[Connect, str]) -> None:
    connect, schema = pg_schema
    first = PostgresAuditLog(connect, schema)
    first.record("lior", "job.submit", subject={"job_id": "j1"})
    first.close()
    again = PostgresAuditLog(connect, schema)
    assert [e.subject for e in again.entries()] == [{"job_id": "j1"}]
    again.close()
