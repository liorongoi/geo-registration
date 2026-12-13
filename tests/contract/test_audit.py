"""The audit log's stores: in memory, in a JSON-lines file, in the queue's PostgreSQL."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pg8000.native
import pytest

from georeg.audit import (
    GENESIS,
    AuditLog,
    ChainCheck,
    FileAuditLog,
    MemoryAuditLog,
    PostgresAuditLog,
)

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


def test_full_files_are_numbered_and_kept(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = FileAuditLog(path, max_bytes=400)
    for n in range(20):
        log.record("lior", f"job.n{n}")
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names[0] == "audit.jsonl"
    assert len(names) > 3
    assert set(names[1:]) == {f"audit_{n}.jsonl" for n in range(1, len(names))}
    # every entry is still there, newest first, across the files
    assert [e.action for e in log.entries()] == [f"job.n{n}" for n in reversed(range(20))]
    assert [e.action for e in log.entries(action="job.n1")][-1] == "job.n1"
    # a coordinator started again goes on with the next number
    again = FileAuditLog(path, max_bytes=400)
    for n in range(20, 30):
        again.record("lior", f"job.n{n}")
    assert len(again.entries(limit=1000)) == 30
    numbers = sorted(int(p.stem.split("_")[1]) for p in tmp_path.glob("audit_*.jsonl"))
    assert numbers == list(range(1, len(numbers) + 1))


def test_since_stops_at_older_files(tmp_path: Path) -> None:
    clock = iter(range(100))
    log = FileAuditLog(tmp_path / "audit.jsonl", lambda: float(next(clock)), max_bytes=300)
    for n in range(12):
        log.record("lior", f"job.n{n}")
    assert [e.at for e in log.entries(since=9)] == [11.0, 10.0, 9.0]
    with pytest.raises(ValueError, match="quota"):
        FileAuditLog(tmp_path / "x.jsonl", max_bytes=0)


def test_a_line_cut_short_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = FileAuditLog(path)
    log.record("lior", "job.submit")
    with path.open("a") as f:
        f.write('{"at": 1734.5, "act')
    assert [e.action for e in log.entries()] == ["job.submit"]
    assert log.entries(limit=0) == []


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


def _fill(log: AuditLog, n: int = 6) -> None:
    for k in range(n):
        log.record("lior", f"job.n{k}", subject={"job_id": f"j{k}", "image": "שדה ב"},
                   detail={"ce90_m": 2.1 + k / 3, "n": k}, duration_ms=12.345)  # fmt: skip


def test_the_chain_is_whole_from_the_first_entry(log: AuditLog) -> None:
    assert log.verify() == ChainCheck(True, 0, GENESIS)
    _fill(log)
    every = list(reversed(log.entries()))
    assert every[0].prev == GENESIS
    assert all(b.prev == a.hash for a, b in itertools.pairwise(every))
    check = log.verify()
    assert (check.intact, check.entries, check.head) == (True, 6, every[-1].hash)


def test_an_entry_changed_in_the_database_breaks_the_chain(
    pg_schema: tuple[Connect, str],
) -> None:
    connect, schema = pg_schema
    log = PostgresAuditLog(connect, schema, Clock())
    _fill(log)
    conn = connect()
    try:
        t = f'"{schema}".audit_log'
        seqs = [r[0] for r in conn.run(f"SELECT seq FROM {t} ORDER BY seq")]  # noqa: S608
        conn.run(f"UPDATE {t} SET body = jsonb_set(body, '{{detail,n}}', '9') "  # noqa: S608
                 "WHERE seq = :s", s=seqs[2])  # fmt: skip
        check = log.verify()
        assert (check.intact, check.entries, check.broken_at) == (False, 2, f"row {seqs[2]}")
        assert check.reason == "the entry was changed"
        conn.run(f"DELETE FROM {t} WHERE seq = :s", s=seqs[2])  # noqa: S608
        check = log.verify()
        assert (check.broken_at, check.reason) == (
            f"row {seqs[3]}", "an entry before it was removed, changed or moved")  # fmt: skip
    finally:
        conn.close()
        log.close()


def test_writers_in_turn_keep_one_chain(pg_schema: tuple[Connect, str]) -> None:
    """The coordinator and the workers each have their own store over one table."""
    connect, schema = pg_schema
    stores = [PostgresAuditLog(connect, schema) for _ in range(3)]
    threads = [threading.Thread(target=_fill, args=(s, 10)) for s in stores]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert stores[0].verify().entries == 30
    assert stores[0].verify().intact
    for s in stores:
        s.close()


@pytest.mark.parametrize("tamper", ["edit", "remove a line", "swap", "remove a file", "cut"])
def test_tampering_with_the_files_breaks_the_chain(tmp_path: Path, tamper: str) -> None:
    path = tmp_path / "audit.jsonl"
    log = FileAuditLog(path, Clock(), max_bytes=1000)
    _fill(log, 12)
    assert log.verify().intact
    first = tmp_path / "audit_1.jsonl"
    lines = first.read_text(encoding="utf-8").splitlines(keepends=True)
    if tamper == "edit":
        lines[1] = lines[1].replace('"n":1', '"n":7')
        first.write_text("".join(lines), encoding="utf-8")
        where = "audit_1.jsonl line 2"
    elif tamper == "remove a line":
        first.write_text("".join(lines[:1] + lines[2:]), encoding="utf-8")
        where = "audit_1.jsonl line 2"
    elif tamper == "swap":
        first.write_text("".join([lines[1], lines[0], *lines[2:]]), encoding="utf-8")
        where = "audit_1.jsonl line 1"
    elif tamper == "remove a file":
        first.unlink()
        where = "audit_2.jsonl line 1"
    else:
        lines[1] = lines[1][:20] + "\n"
        first.write_text("".join(lines), encoding="utf-8")
        where = "audit_1.jsonl line 2"
    check = log.verify()
    assert not check.intact
    assert check.broken_at == where
    # A coordinator started again goes on from the newest entry.
    again = FileAuditLog(path, Clock(), max_bytes=1000)
    again.record("lior", "job.after")
    assert again.entries(limit=1)[0].prev == log.entries(limit=2)[1].hash


def test_anchors_show_a_log_cut_short_or_written_again(log: AuditLog) -> None:
    """The head noted outside the log must be in it: a rewritten log does not hold it."""
    assert log.head() == GENESIS
    _fill(log, 4)
    anchored = log.head()
    assert anchored == log.entries(limit=1)[0].hash
    _fill(log, 2)
    check = log.verify({anchored: "job j3", GENESIS: "job j0"})
    assert (check.intact, check.anchors) == (True, 1)  # GENESIS: noted before any entry
    forged = "f" * 64
    check = log.verify({anchored: "job j3", forged: "eo_qa.json"})
    assert (check.intact, check.entries, check.anchors) == (False, 6, 1)
    assert check.broken_at == "eo_qa.json (anchor ffffffffffff)"
    assert (
        check.reason == "1 anchored entries are not in the log: it was cut short or written again"
    )


def test_the_newest_entries_cut_from_the_file_are_found_by_their_anchor(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = FileAuditLog(path, Clock())
    _fill(log, 5)
    anchors = {log.head(): "job j4"}
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:3]))
    assert FileAuditLog(path).verify().intact  # whole, but shorter
    check = FileAuditLog(path).verify(anchors)
    assert (check.intact, check.entries, check.broken_at[:6]) == (False, 3, "job j4")


def test_the_store_keeps_its_anchors(log: AuditLog) -> None:
    """A store that keeps its entries for good also keeps the heads it noted; one in
    memory notes none (it dies with the process)."""
    assert log.anchor("job j0") is None  # no entries yet
    _fill(log, 3)
    head = log.anchor("job j2 eo")
    if not log.durable:
        assert (head, log.anchors()) == (None, {})
        return
    assert head == log.head() == log.entries(limit=1)[0].hash
    assert log.anchors() == {head: "job j2 eo"}
    assert log.verify().anchors == 1


def test_the_command_checks_the_anchors_in_the_database(
    pg_schema: tuple[Connect, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from georeg import cli  # noqa: PLC0415

    connect, schema = pg_schema
    monkeypatch.setattr(cli, "_connect", lambda args: connect)
    log = PostgresAuditLog(connect, schema)
    conn = connect()
    try:
        log.record("lior", "job.submit")
        log.anchor("job j1 eo")
        args = ["audit-verify", "--dsn", "u@h:1/d", "--schema", schema]
        assert cli.main(args) == 0
        assert "1 anchors found" in capsys.readouterr().out
        # The log written again from the start: its old head is not in it.
        conn.run(f'DELETE FROM "{schema}".audit_log')  # noqa: S608
        log.record("lior", "job.submit")
        assert cli.main(args) == 2
        assert "job j1 eo (anchor" in capsys.readouterr().out
    finally:
        conn.close()
        log.close()
