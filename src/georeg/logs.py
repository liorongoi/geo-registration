"""Log lines: plain text, or one JSON object a line for a log collector (Grafana Alloy into
Loki), each naming the job and image its task was working on (plan, Phase 5, ADR 0017).

``georeg --log-format json`` (or ``GEOREG_LOG_FORMAT=json``) turns JSON on for the whole
process, the web server's lines included (it then keeps no log settings of its own). A
worker marks each task it runs with :func:`in_task`, so every line logged while the task
runs, in any module, carries its job, image and task kind.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Final

#: The formats ``--log-format`` takes.
FORMATS: Final = ("text", "json")

_format = ["text"]

#: The task the current thread runs, as :func:`in_task` set it.
_TASK: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "georeg_task", default=None
)


@contextmanager
def in_task(job_id: str, image: str, kind: str) -> Iterator[None]:
    """Mark the lines logged inside as the task's (``kind`` of ``image`` of ``job_id``)."""
    token = _TASK.set({"job_id": job_id, "image": image, "task": kind})
    try:
        yield
    finally:
        _TASK.reset(token)


class JsonFormatter(logging.Formatter):
    """One JSON object a line: ``time`` (UTC, ISO 8601), ``level``, ``logger``,
    ``message``, the task's ``job_id``, ``image`` and ``task`` when one runs, and the
    traceback under ``error``."""

    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        if (task := _TASK.get()) is not None:
            line |= task
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False)


def configure(fmt: str, level: int = logging.INFO) -> None:
    """Send the process's log lines to stderr in ``fmt`` (one of :data:`FORMATS`)."""
    if fmt not in FORMATS:
        raise ValueError(f"the log format is one of {', '.join(FORMATS)}, not {fmt!r}")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        JsonFormatter() if fmt == "json"
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )  # fmt: skip
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    _format[0] = fmt


def current() -> str:
    """The format :func:`configure` set last (``text`` before any)."""
    return _format[0]


__all__ = ["FORMATS", "JsonFormatter", "configure", "current", "in_task"]
