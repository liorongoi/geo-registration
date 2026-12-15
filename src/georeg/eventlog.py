"""Warnings and errors to the Windows Event Log (plan, Phase 6: Windows hardening).

A georeg service on Windows (the MSI's) sets ``GEOREG_EVENT_LOG=georeg``: besides its log
files, each warning and error then goes to the Application log under the source
``georeg``, where a site's monitoring (Event Viewer, SCOM, Windows Event Forwarding)
already looks. The MSI registers the source with .NET's ``EventLogMessages.dll``, whose
every message is the event's own text, so no message file of georeg's is needed.
"""

from __future__ import annotations

import ctypes
import logging
from typing import Any, Final

from georeg import logs

#: The Event Log's types for a record's level.
ERROR: Final = 0x0001
WARNING: Final = 0x0002
INFORMATION: Final = 0x0004
#: The event id every record is logged under (EventLogMessages.dll: any id is "%1").
EVENT_ID: Final = 1000
#: An event's text is cut to this many characters (the Event Log's limit is 31,839).
MAX_TEXT: Final = 30_000


def event_type(level: int) -> int:
    if level >= logging.ERROR:
        return ERROR
    return WARNING if level >= logging.WARNING else INFORMATION


class EventLogHandler(logging.Handler):
    """Each record to the Event Log under ``source``: the logger, the message, the task's
    job and image when one runs, and the traceback. ``api`` is advapi32 (a stand-in in
    tests)."""

    def __init__(self, source: str, level: int = logging.WARNING, api: Any = None) -> None:
        super().__init__(level)
        self.api = api if api is not None else _advapi32()
        self.event_source: int | None = self.api.RegisterEventSourceW(None, source)
        if not self.event_source:
            raise OSError(f"the Event Log source {source!r} cannot be opened")
        self.setFormatter(_TextFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record)[:MAX_TEXT]
            strings = (ctypes.c_wchar_p * 1)(text)
            self.api.ReportEventW(self.event_source, event_type(record.levelno), 0, EVENT_ID,
                                  None, 1, 0, strings, None)  # fmt: skip
        except Exception:  # logging must not stop the service
            self.handleError(record)

    def close(self) -> None:
        if self.event_source:
            self.api.DeregisterEventSource(self.event_source)
            self.event_source = None
        super().close()


class _TextFormatter(logging.Formatter):
    """``logger: message``, then ``job ..., image ..., task ...`` when a task runs, then
    the traceback: readable in Event Viewer."""

    def format(self, record: logging.LogRecord) -> str:
        text = f"{record.name}: {record.getMessage()}"
        if (task := logs.current_task()) is not None:
            text += "\n" + ", ".join(f"{k} {v}" for k, v in task.items())
        if record.exc_info:
            text += "\n" + self.formatException(record.exc_info)
        return text


def _advapi32() -> Any:  # pragma: no cover (Windows only; the MSI job installs it)
    api = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
    api.RegisterEventSourceW.restype = ctypes.c_void_p
    api.RegisterEventSourceW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
    api.ReportEventW.argtypes = [ctypes.c_void_p, ctypes.c_ushort, ctypes.c_ushort,
                                 ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ushort,
                                 ctypes.c_ulong, ctypes.POINTER(ctypes.c_wchar_p),
                                 ctypes.c_void_p]  # fmt: skip
    api.DeregisterEventSource.argtypes = [ctypes.c_void_p]
    return api


__all__ = ["EventLogHandler", "event_type"]
