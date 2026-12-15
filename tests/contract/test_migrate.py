"""Moving a site between setups (georeg.migrate) on a real PostgreSQL: one schema exported,
imported into another, and back (the drill both ways, NFR-OPS-011)."""

# ruff: noqa: S608 (the SQL names the tests' own schemas)

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pg8000.native
import pytest

from georeg import migrate
from georeg.audit import PostgresAuditLog
from georeg.jobs import ImageSpec, JobSpec, Resource, StageSpec
from georeg.jobs.postgres import PostgresOrchestrator
from georeg.migrate import MigrateError

Connect = Callable[[], pg8000.native.Connection]
PAYLOAD = {"orthophoto": "inputs:ortho/site.tif", "images": ["inputs:day1/a.tif"],
           "output": "outputs:run-1", "note": "inputs: not a path"}  # fmt: skip


def spec() -> JobSpec:
    return JobSpec("ana", (ImageSpec("a", (StageSpec("match", Resource.GPU, 2),
                                           StageSpec("adjust", Resource.CPU))),))  # fmt: skip


def _site(connect: Connect, schema: str) -> str:
    """A site with a job (its paths on the inputs and outputs roots), audit entries and
    a task a worker took and finished."""
    migrate.make_tables(connect, schema)
    queue = PostgresOrchestrator(connect, schema=schema)
    job = queue.submit(spec())
    conn = connect()
    conn.run(f"UPDATE {schema}.jobs SET payload = :p", p=json.dumps(PAYLOAD))
    conn.close()
    audit = PostgresAuditLog(connect, schema)
    audit.record("ana", "job.submit", subject={"job": job}, detail={"output": "outputs:run-1"})
    audit.record("admin", "settings.change", detail={"why": "a test"})
    audit.close()
    queue.close()
    return job


def _value(connect: Connect, sql: str) -> object:
    conn = connect()
    try:
        return conn.run(sql)[0][0]
    finally:
        conn.close()


def test_a_site_moves_and_moves_back(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    connect, prefix = pg_schema
    old, new, back = f"{prefix}_old", f"{prefix}_new", f"{prefix}_back"
    job = _site(connect, old)
    key = tmp_path / "connections.key"
    key.write_text("00" * 32 + "\n")
    manifest = migrate.export(connect, old, tmp_path / "out", key_file=key)
    assert manifest["roots"] == ["inputs", "outputs"]
    assert manifest["tables"]["jobs"]["rows"] == 1
    assert manifest["tables"]["audit_log"]["rows"] == 2
    assert (tmp_path / "out" / "connections.key").read_text() == key.read_text()

    checked = migrate.import_(connect, new, tmp_path / "out")
    assert checked["audit_entries"] == 2
    assert checked["roots"] == ["inputs", "outputs"]
    assert _value(connect, f"SELECT id FROM {new}.jobs") == job
    # the queue goes on where it stood: a new job comes after the old one
    queue = PostgresOrchestrator(connect, schema=new)
    later = queue.submit(spec())
    queue.close()
    assert _value(connect, f"SELECT seq FROM {new}.jobs WHERE id = '{later}'") == 2
    # and back again (the drill both ways), the new job with it
    migrate.export(connect, new, tmp_path / "again")
    migrate.import_(connect, back, tmp_path / "again")
    assert _value(connect, f"SELECT count(*) FROM {back}.jobs") == 2
    migrate.verify(connect, back, tmp_path / "again")


def test_a_root_is_renamed(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    migrate.export(connect, f"{prefix}_old", tmp_path / "out")
    rename = migrate.parse_renames(["inputs=imagery"])
    checked = migrate.import_(connect, f"{prefix}_new", tmp_path / "out", rename=rename)
    assert checked["roots"] == ["imagery", "outputs"]
    payload = json.loads(str(_value(connect, f"SELECT payload FROM {prefix}_new.jobs")))
    assert payload == {**PAYLOAD, "orthophoto": "imagery:ortho/site.tif",
                       "images": ["imagery:day1/a.tif"]}  # fmt: skip
    # the audit log says what happened then: its entries, and its chain, are kept
    assert "outputs:run-1" in str(_value(connect, f"SELECT body::text FROM {prefix}_new.audit_log "
                                                  "ORDER BY seq LIMIT 1"))  # fmt: skip
    with pytest.raises(MigrateError, match="do not match"):  # not as it was exported
        migrate.verify(connect, f"{prefix}_new", tmp_path / "out")


@pytest.mark.parametrize(
    ("renames", "match"),
    [
        (["dem=height"], "no stored path names root dem"),
        (["inputs=outputs"], "would merge two roots"),
        (["inputs=share", "outputs=share"], "would merge two roots"),
    ],
)
def test_a_rename_that_cannot_be(
    pg_schema: tuple[Connect, str], tmp_path: Path, renames: list[str], match: str
) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    migrate.export(connect, f"{prefix}_old", tmp_path / "out")
    with pytest.raises(MigrateError, match=match):
        migrate.import_(connect, f"{prefix}_new", tmp_path / "out",
                        rename=migrate.parse_renames(renames))  # fmt: skip


def test_a_site_in_use_is_not_overwritten(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    _site(connect, f"{prefix}_busy")
    migrate.export(connect, f"{prefix}_old", tmp_path / "out")
    with pytest.raises(MigrateError, match="holds jobs already"):
        migrate.import_(connect, f"{prefix}_busy", tmp_path / "out")
    migrate.import_(connect, f"{prefix}_busy", tmp_path / "out", replace=True)
    assert _value(connect, f"SELECT count(*) FROM {prefix}_busy.jobs") == 1


def test_a_running_task_stops_the_export(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    conn = connect()
    conn.run(f"UPDATE {prefix}_old.tasks SET state = 'leased' WHERE idx = 0 AND stage = 0")
    conn.close()
    with pytest.raises(MigrateError, match="drain the workers"):
        migrate.export(connect, f"{prefix}_old", tmp_path / "out")
    assert not (tmp_path / "out").exists()  # drained, the same command runs again
    conn = connect()
    conn.run(f"UPDATE {prefix}_old.tasks SET state = 'done' WHERE state = 'leased'")
    conn.close()
    migrate.export(connect, f"{prefix}_old", tmp_path / "out")


def test_the_export_is_its_owners_alone(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    key = tmp_path / "connections.key"
    key.write_text("00" * 32 + "\n")
    with pytest.raises(MigrateError, match="no key file"):
        migrate.export(connect, f"{prefix}_old", tmp_path / "out", key_file=tmp_path / "nokey")
    migrate.export(connect, f"{prefix}_old", tmp_path / "out", key_file=key)
    assert (tmp_path / "out").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "out" / migrate.KEY_FILE).stat().st_mode & 0o777 == 0o600
    with pytest.raises(MigrateError, match="exists"):
        migrate.export(connect, f"{prefix}_old", tmp_path / "out")


def test_prose_is_not_renamed(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    conn = connect()
    conn.run(f"UPDATE {prefix}_old.images SET message = 'inputs:checked the tie points'")
    conn.run(f"UPDATE {prefix}_old.jobs SET payload = :p",
             p=json.dumps({**PAYLOAD, "reason": "inputs:day1 looks dark",
                           "thumb": "inputs:image/png;base64,AAAA"}))  # fmt: skip
    conn.close()
    migrate.export(connect, f"{prefix}_old", tmp_path / "out")
    migrate.import_(connect, f"{prefix}_new", tmp_path / "out",
                    rename=migrate.parse_renames(["inputs=imagery"]))  # fmt: skip
    assert _value(connect, f"SELECT DISTINCT message FROM {prefix}_new.images") == (
        "inputs:checked the tie points"
    )
    payload = json.loads(str(_value(connect, f"SELECT payload FROM {prefix}_new.jobs")))
    assert payload["reason"] == "inputs:day1 looks dark"
    assert payload["orthophoto"] == "imagery:ortho/site.tif"


def test_a_later_georeg_takes_the_export(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    """A column a later georeg adds holds its default: the import still verifies."""
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    migrate.export(connect, f"{prefix}_old", tmp_path / "out")
    migrate.make_tables(connect, f"{prefix}_new")
    conn = connect()
    conn.run(f"ALTER TABLE {prefix}_new.jobs ADD COLUMN later text NOT NULL DEFAULT 'x'")
    conn.close()
    migrate.import_(connect, f"{prefix}_new", tmp_path / "out")
    migrate.verify(connect, f"{prefix}_new", tmp_path / "out")


def test_a_failed_check_keeps_nothing(
    pg_schema: tuple[Connect, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    migrate.export(connect, f"{prefix}_old", tmp_path / "out")
    monkeypatch.setattr(migrate, "_differ", lambda *_a, **_k: ["jobs (0 rows here, 1 exported)"])
    with pytest.raises(MigrateError, match="nothing was kept"):
        migrate.import_(connect, f"{prefix}_new", tmp_path / "out")
    assert _value(connect, f"SELECT count(*) FROM {prefix}_new.jobs") == 0


def test_a_damaged_export_is_refused(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    out = tmp_path / "out"
    migrate.export(connect, f"{prefix}_old", out)
    lines = gzip.decompress((out / "jobs.jsonl.gz").read_bytes()).decode().splitlines()
    (out / "jobs.jsonl.gz").write_bytes(gzip.compress("\n".join(lines[:-1]).encode()))
    with pytest.raises(MigrateError, match="jobs's rows are not what was exported"):
        migrate.import_(connect, f"{prefix}_new", out)
    assert _value(connect, f"SELECT count(*) FROM information_schema.tables WHERE "
                           f"table_schema = '{prefix}_new'") == 0  # fmt: skip


def test_a_changed_audit_entry_fails_the_verify(
    pg_schema: tuple[Connect, str], tmp_path: Path
) -> None:
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    migrate.export(connect, f"{prefix}_old", tmp_path / "out")
    migrate.import_(connect, f"{prefix}_new", tmp_path / "out")
    conn = connect()
    conn.run(
        f"UPDATE {prefix}_new.audit_log SET body = jsonb_set(body, '{{actor}}', "
        "'\"mallory\"') WHERE body->>'actor' = 'ana'"
    )
    conn.close()
    with pytest.raises(MigrateError):
        migrate.verify(connect, f"{prefix}_new", tmp_path / "out")


def test_a_changed_manifest_reaches_no_sql(pg_schema: tuple[Connect, str], tmp_path: Path) -> None:
    """An export on a share may be changed: a table name in its manifest is a name, and
    one this database does not have is a difference, not a query."""
    connect, prefix = pg_schema
    _site(connect, f"{prefix}_old")
    out = tmp_path / "out"
    migrate.export(connect, f"{prefix}_old", out)
    manifest = json.loads((out / migrate.MANIFEST).read_text())
    evil = "x; DROP SCHEMA public CASCADE; --"
    manifest["tables"][evil] = {"rows": 0, "sha256": hashlib.sha256().hexdigest()}
    (out / migrate.MANIFEST).write_text(json.dumps(manifest))
    (out / f"{evil}.jsonl.gz").write_bytes(gzip.compress(b""))
    with pytest.raises(MigrateError, match="not a table or sequence name"):
        migrate.verify(connect, f"{prefix}_old", out)
    del manifest["tables"][evil]
    manifest["tables"]["nosuch"] = {"rows": 0, "sha256": hashlib.sha256().hexdigest()}
    (out / migrate.MANIFEST).write_text(json.dumps(manifest))
    (out / "nosuch.jsonl.gz").write_bytes(gzip.compress(b""))
    with pytest.raises(MigrateError, match=r"nosuch \(no such table here"):
        migrate.verify(connect, f"{prefix}_old", out)
