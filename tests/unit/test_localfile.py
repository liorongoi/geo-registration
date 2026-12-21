"""A server without a database remembers its map services and settings (georeg.localfile)."""

from __future__ import annotations

import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from georeg import localfile
from georeg.cli import main
from georeg.coordinator import api
from georeg.jobs import MemoryOrchestrator
from georeg.localfile import LocalFile

SERVICE = {
    "name": "Site",
    "source": {
        "connection": {
            "url": "http://127.0.0.1:9/wmts",
            "auth": {"kind": "basic", "username": "dana", "password": "pass-word-1"},
            "add_ons": {"sitekey": "k-123456"},
        },
        "layer": {"kind": "wmts", "layer": "ortho", "tile_matrix_set": "web"},
    },
}


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What each ``georeg serve`` would have served with."""
    runs: list[dict[str, Any]] = []
    monkeypatch.setattr(api, "serve", lambda *_, **kw: runs.append(kw))
    return runs


def _client(run: dict[str, Any]) -> TestClient:
    app = api.create_app(MemoryOrchestrator(), settings=run["settings"],
                         connections=run["connections"])  # fmt: skip
    return TestClient(app, base_url="http://127.0.0.1:8000")


def test_map_services_outlast_a_restart(tmp_path: Path, served: list[dict[str, Any]]) -> None:
    state = tmp_path / "state"
    assert main(["serve", "--state", str(state)]) == 0
    client = _client(served[-1])
    assert client.get("/reference-folder").json()["lasting"]
    cid = client.post("/connections", json=SERVICE).json()["id"]
    client.post(f"/connections/{cid}/acknowledge-terms").raise_for_status()
    ortho = {"ortho_export": {"outside": "nodata"}}
    client.put("/settings", json={"settings": ortho}).raise_for_status()

    assert main(["serve", "--state", str(state)]) == 0  # the next start
    again = _client(served[-1])
    [found] = again.get("/connections").json()
    assert (found["id"], found["name"], found["terms_acknowledged"]) == (cid, "Site", True)
    assert again.get("/settings").json()["settings"]["ortho_export"]["outside"] == "nodata"
    store, vault = served[-1]["connections"]
    opened = api.References(store, vault, None, None).connection(cid)  # type: ignore[arg-type]
    assert opened.source.connection.add_ons == {"sitekey": "k-123456"}

    kept = (state / "state.sqlite3").read_bytes()
    assert b"pass-word-1" not in kept
    assert b"k-123456" not in kept
    if sys.platform != "win32":
        for f in state.iterdir():
            assert stat.S_IMODE(f.stat().st_mode) == 0o600, f.name


def test_without_a_folder_to_write_the_server_starts_and_says_so(
    tmp_path: Path, served: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    (tmp_path / "file").write_text("x")
    monkeypatch.setattr(localfile, "default_folder", lambda: tmp_path / "file" / "state")
    assert main(["serve"]) == 0
    assert "a restart empties them" in capsys.readouterr().err
    assert not _client(served[-1]).get("/reference-folder").json()["lasting"]
    assert main(["serve", "--state", str(tmp_path / "file" / "state")]) == 1  # asked for
    assert main(["serve", "--state", "x", "--dsn", "u@h:1/d"]) == 1
    assert "without --dsn" in capsys.readouterr().err

    def no_home() -> Path:
        raise RuntimeError("no home")

    monkeypatch.setattr(localfile, "default_folder", no_home)
    assert main(["serve", "--secret-key-file", str(tmp_path / "k")]) == 0


def test_a_file_that_is_something_else_is_left_alone(tmp_path: Path) -> None:
    other = tmp_path / "state.sqlite3"
    other.write_text("not a database, but long enough to be looked at as one" * 20)
    before = other.read_bytes()
    with pytest.raises(ValueError, match="not a database"):
        LocalFile(other)
    assert other.read_bytes() == before


def test_a_change_that_fails_keeps_the_old_document(tmp_path: Path) -> None:
    file = LocalFile(tmp_path / "s.sqlite3")
    with file.rows("a", write=True) as rows:
        rows.append({"n": 1})

    def fail() -> None:
        with file.rows("a", write=True) as rows:
            rows.clear()
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        fail()
    with LocalFile(tmp_path / "s.sqlite3").rows("a") as rows:
        assert rows == [{"n": 1}]


def test_the_default_folder_is_the_accounts_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", "/local")
    assert localfile.default_folder() == Path("/local/georeg-server")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", "/data")
    assert localfile.default_folder() == Path("/data/georeg-server")
