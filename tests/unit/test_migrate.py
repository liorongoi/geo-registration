"""The migration tool's parts that need no database (georeg.migrate): renamed roots,
the manifest's checks, and the command line."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from georeg import migrate
from georeg.cli import main
from georeg.migrate import MigrateError


def test_renames_are_root_names() -> None:
    assert migrate.parse_renames(["inputs=imagery", "dem=height"]) == {
        "inputs": "imagery", "dem": "height"}  # fmt: skip
    for bad in (["inputs"], ["Inputs=x"], ["a=b", "a=c"], ["a=B"]):
        with pytest.raises(MigrateError):
            migrate.parse_renames(bad)


def test_a_workflow_on_a_whole_root_follows_its_new_name() -> None:
    row = json.dumps({"id": "w", "body": {"folder": "data:", "name": "data:"}})
    assert migrate._roots("workflows", row) == {"data"}
    renamed = json.loads(migrate._rename_row(row, {"data": "share"}))
    assert renamed["body"] == {"folder": "share:", "name": "data:"}


def test_stored_paths_are_renamed_where_they_are() -> None:
    renames = {"inputs": "imagery"}
    payload = json.dumps({"images": ["inputs:a/1.tif", "outputs:b"], "note": "inputs: prose"})
    row = json.dumps({"id": "j1", "payload": payload, "path": "inputs:x.tif", "n": 3})
    renamed = json.loads(migrate._rename_row(row, renames, frozenset()))
    assert renamed["path"] == "imagery:x.tif"
    assert json.loads(renamed["payload"]) == {
        "images": ["imagery:a/1.tif", "outputs:b"], "note": "inputs: prose"}  # fmt: skip
    unchanged = json.dumps({"id": "j2", "payload": "not json {", "path": "outputs:y"})
    assert migrate._rename_row(unchanged, renames, frozenset()) == unchanged
    assert migrate._roots("jobs", row) == {"inputs", "outputs"}


def _export(folder: Path, rows: list[str], fmt: int = migrate.FORMAT) -> Path:
    folder.mkdir()
    text = "".join(r + "\n" for r in rows)
    (folder / "jobs.jsonl.gz").write_bytes(gzip.compress(text.encode()))
    digest, n = migrate._digest(rows)
    manifest = {"format": fmt, "tables": {"jobs": {"rows": n, "sha256": digest}},
                "roots": [], "sequences": {}}  # fmt: skip
    (folder / migrate.MANIFEST).write_text(json.dumps(manifest))
    return folder


def test_the_manifest_is_checked(tmp_path: Path) -> None:
    good = _export(tmp_path / "good", ['{"id":"a"}', '{"id":"b"}'])
    assert migrate.read_manifest(good)["tables"]["jobs"]["rows"] == 2
    with pytest.raises(MigrateError, match="holds no georeg export"):
        migrate.read_manifest(tmp_path)
    with pytest.raises(MigrateError, match="format 9"):
        migrate.read_manifest(_export(tmp_path / "later", [], fmt=9))
    (good / "jobs.jsonl.gz").unlink()
    with pytest.raises(MigrateError, match=r"no jobs\.jsonl\.gz"):
        migrate.read_manifest(good)


def test_the_command_says_why_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("georeg.cli._connect", lambda args: None)
    code = main(["migrate", "verify", "--dsn", "u@h:5432/d", "--from", str(tmp_path)])
    assert code == 2
    assert "migrate verify: " in capsys.readouterr().err
