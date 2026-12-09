from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import httpx
import pytest

from georeg.connectors import stac
from georeg.data import cli
from georeg.data import fetch as fx
from georeg.data import manifest as mf

BODY = b"hello satellite" * 1000


def _write_manifest(path: Path) -> None:
    path.write_text(
        """# Keep this comment.

[dataset]
name = "tiny"
version = "0.1.0"

[[item]]
id = "a"
role = "image"
url = "https://h.test/A.NTF"
licence = "pd"
source = "test"
"""
    )


@pytest.fixture
def mock_http(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=BODY))
    monkeypatch.setattr(fx, "make_client", lambda: httpx.Client(transport=transport))


@pytest.mark.usefixtures("mock_http")
def test_validate_fetch_freeze(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    man = tmp_path / "tiny.toml"
    _write_manifest(man)
    root = tmp_path / "data"
    assert cli.main(["validate", str(man)]) == 0
    assert cli.main(["fetch", str(man), "--root", str(root)]) == 0
    assert "downloaded" in capsys.readouterr().out
    assert cli.main(["freeze", str(man), "--root", str(root), "--version", "1.0.0"]) == 0
    frozen = mf.load(man)
    assert frozen.frozen
    assert man.read_text().startswith("# Keep this comment.")
    assert cli.main(["fetch", str(man), "--root", str(root)]) == 0
    assert "cached" in capsys.readouterr().out  # freeze reused the draft's files
    assert frozen.items[0].sha256 == hashlib.sha256(BODY).hexdigest()
    assert cli.main(["freeze", str(man), "--root", str(root), "--version", "1.0.0"]) == 1


def test_validate_reports_bad_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[dataset]\nname='X'\nversion='1'\n")
    assert cli.main(["validate", str(bad), str(tmp_path / "missing.toml")]) == 1
    assert capsys.readouterr().err.count("FAIL") == 2


def test_errors_become_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[dataset]\nname='X'\nversion='1'\n")
    assert cli.main(["fetch", str(bad), "--root", str(tmp_path)]) == 1
    assert "error:" in capsys.readouterr().err


def test_progress_printer_prints_every_256_mib(capsys: pytest.CaptureFixture[str]) -> None:
    progress = cli._progress_printer()
    progress("a", 200 * 2**20)
    progress("a", 100 * 2**20)
    assert "300 MiB" in capsys.readouterr().err


def test_stac_search_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    feature: dict[str, Any] = {
        "type": "Feature",
        "id": "t1",
        "properties": {},
        "assets": {"data": {"href": "https://d.test/t1.tif"}},
    }
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"features": [feature], "links": []})
    )
    real = stac.StacClient

    def fake(root: str, **kw: Any) -> stac.StacClient:
        return real(root, client=httpx.Client(transport=transport))

    monkeypatch.setattr(cli, "StacClient", fake)
    assert (
        cli.main(
            [
                "stac-search",
                "https://stac.test/v1",
                "--collection",
                "c",
                "--bbox",
                "-1",
                "-1",
                "1",
                "1",
                "--max-items",
                "5",
            ]
        )
        == 0
    )
    assert '"t1"' in capsys.readouterr().out
