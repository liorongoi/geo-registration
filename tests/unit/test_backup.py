"""Backups without a database: the WAL archive, pruning and what a restore refuses (the
drill against PostgreSQL is tests/contract/test_backup.py)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from georeg import backup, cli

SEGMENT = "000000010000000000000003"


def _base(folder: Path, stamp: str, taken_at: float, start_wal: str) -> Path:
    d = folder / "base" / stamp
    d.mkdir(parents=True)
    (d / "done.json").write_text(json.dumps({"taken_at": taken_at, "start_wal": start_wal}))
    return d


def test_a_wal_file_is_kept_once_and_given_back(tmp_path: Path) -> None:
    wal = tmp_path / "pg_wal" / SEGMENT
    wal.parent.mkdir()
    wal.write_bytes(b"\x01" * 4096)
    folder = tmp_path / "backups"
    backup.archive_wal(wal, SEGMENT, folder)
    backup.archive_wal(wal, SEGMENT, folder)  # PostgreSQL may send one again: accepted
    assert [p.name for p in (folder / "wal").iterdir()] == [f"{SEGMENT}.gz"]
    out = tmp_path / "out"
    assert backup.fetch_wal(SEGMENT, out, folder)
    assert out.read_bytes() == b"\x01" * 4096
    assert not backup.fetch_wal("000000010000000000000004", out, folder)  # the archive's end
    wal.write_bytes(b"\x02" * 4096)
    with pytest.raises(backup.BackupError, match="another server"):
        backup.archive_wal(wal, SEGMENT, folder)


@pytest.mark.parametrize("name", ["../x", "000000010000000000000003/../../x", "", "a.history"])
def test_only_wal_names_are_taken(tmp_path: Path, name: str) -> None:
    with pytest.raises(backup.BackupError, match="not a WAL"):
        backup.archive_wal(tmp_path / "x", name, tmp_path)
    with pytest.raises(backup.BackupError, match="not a WAL"):
        backup.fetch_wal(name, tmp_path / "y", tmp_path)


def test_pruning_keeps_the_newest_and_the_wal_it_needs(tmp_path: Path) -> None:
    day = 86400.0
    old = _base(tmp_path, "20261201T000000Z", 0 * day, "000000010000000000000002")
    kept = _base(tmp_path, "20261214T000000Z", 13 * day, "000000010000000000000009")
    partial = tmp_path / "base" / ".20261215T000000Z.partial"
    partial.mkdir()  # cut short: not a backup, and gone a day on
    wal = tmp_path / "wal"
    wal.mkdir()
    for name in ("000000010000000000000002", "000000010000000000000009",
                 "00000002.history", "000000010000000000000009.00000028.backup"):  # fmt: skip
        (wal / f"{name}.gz").write_bytes(b"")
    os.utime(partial, (19 * day, 19 * day))
    removed = backup.prune(tmp_path, 14, clock=lambda: 21 * day)
    assert old in removed
    assert not old.exists()
    assert kept.exists()  # the newest stays however old
    assert partial in removed
    assert sorted(p.name for p in wal.iterdir()) == sorted([
        "00000002.history.gz", "000000010000000000000009.00000028.backup.gz",
        "000000010000000000000009.gz"])  # fmt: skip
    assert [b.folder for b in backup.bases(tmp_path)] == [kept]
    assert backup.prune(tmp_path / "none") == []


def test_a_restore_needs_a_backup_and_an_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(backup.BackupError, match="no finished base backup"):
        backup.restore(tmp_path, tmp_path / "data")
    _base(tmp_path, "20261214T000000Z", 100.0, SEGMENT)
    with pytest.raises(backup.BackupError, match="before that time"):
        backup.restore(tmp_path, tmp_path / "data", at=50.0)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x").touch()
    with pytest.raises(backup.BackupError, match="not empty"):
        backup.restore(tmp_path, tmp_path / "data")


def test_the_command_line_archives_and_gives_back(tmp_path: Path) -> None:
    wal = tmp_path / SEGMENT
    wal.write_bytes(b"w")
    assert cli.main(["backup", "wal", str(wal), SEGMENT, "--to", str(tmp_path / "b")]) == 0
    out = tmp_path / "out"
    get = ["backup", "wal-get", SEGMENT, str(out), "--from", str(tmp_path / "b")]
    assert cli.main(get) == 0
    assert out.read_bytes() == b"w"
    assert cli.main(["backup", "wal-get", "000000010000000000000009", str(out),
                     "--from", str(tmp_path / "b")]) == 1  # fmt: skip
    assert cli.main(["restore", "--from", str(tmp_path / "b"), "--data", str(tmp_path / "d")]) == 1


@pytest.mark.parametrize(("text", "ok"), [("2026-12-15T09:30+02:00", True),
                                         ("2026-12-15T09:30", False), ("soon", False)])  # fmt: skip
def test_a_restore_time_has_its_zone(text: str, ok: bool) -> None:
    if ok:
        assert cli._moment(text) == 1797319800.0
    else:
        with pytest.raises(Exception, match=r"zone|ISO"):
            cli._moment(text)


def test_the_programs_are_found_or_named(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("GEOREG_PG_BIN", str(tmp_path))
    program = tmp_path / ("pg_ctl.exe" if os.name == "nt" else "pg_ctl")
    program.write_text("")
    assert backup.pg_bin("pg_ctl") == str(program)
    with pytest.raises(backup.BackupError, match="GEOREG_PG_BIN"):
        backup.pg_bin("no_such_program")


def test_the_archive_is_configured_on_the_databases_own_machine(
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["backup", "configure", "--dsn", "georeg@db-host:5432/georeg", "--to", "/b"]
    assert cli.main(argv) == 1
    assert "own machine" in capsys.readouterr().err
