"""Log lines (ADR 0017): JSON for a log collector, each naming its task's job and image."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from georeg import logs
from georeg.cli import build_parser, main


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:], root.level = handlers, level
    logs._format[0] = "text"


def test_a_line_names_the_task_it_was_logged_in(
    restore_logging: None, capsys: pytest.CaptureFixture[str]
) -> None:
    logs.configure("json")
    log = logging.getLogger("georeg.test")
    with logs.in_task("job-1", "scene.ntf", "match"):
        log.warning("matching %d tiles", 4)
    log.info("between tasks")
    try:
        raise OSError("disk full")
    except OSError:
        log.exception("could not write")
    first, second, third = (json.loads(x) for x in capsys.readouterr().err.splitlines())
    assert first["message"] == "matching 4 tiles"
    assert (first["job_id"], first["image"], first["task"]) == ("job-1", "scene.ntf", "match")
    assert first["level"] == "warning"
    assert first["logger"] == "georeg.test"
    assert first["time"].endswith("+00:00")
    assert "job_id" not in second  # outside a task
    assert "OSError: disk full" in third["error"]
    assert logs.current() == "json"


def test_text_stays_text_and_an_unknown_format_is_refused(
    restore_logging: None, capsys: pytest.CaptureFixture[str]
) -> None:
    logs.configure("text")
    logging.getLogger("georeg.test").warning("plain")
    assert capsys.readouterr().err.rstrip().endswith("WARNING georeg.test: plain")
    with pytest.raises(ValueError, match="text, json"):
        logs.configure("xml")


def test_the_command_line_turns_json_on(
    restore_logging: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GEOREG_LOG_FORMAT", "json")
    assert build_parser().parse_args(["audit-verify"]).log_format == "json"
    audit = tmp_path / "audit.jsonl"
    audit.write_text("")
    main(["--log-format", "json", "audit-verify", "--audit-file", str(audit)])
    assert logs.current() == "json"
