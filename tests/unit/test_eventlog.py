"""Warnings and errors to the Windows Event Log (georeg.eventlog), with a stand-in for
advapi32."""

from __future__ import annotations

import ctypes
import logging
from typing import Any

import pytest

from georeg import eventlog, logs
from georeg.eventlog import EventLogHandler


class Advapi:
    """advapi32's Event Log calls, recorded."""

    def __init__(self, handle: int = 7, fail: bool = False) -> None:
        self.handle, self.fail = handle, fail
        self.events: list[tuple[int, int, str]] = []
        self.closed: list[int] = []

    def RegisterEventSourceW(self, server: None, source: str) -> int:  # noqa: N802
        assert server is None
        assert source == "georeg"
        return self.handle

    def ReportEventW(self, *args: Any) -> int:  # noqa: N802
        handle, kind, category, event, sid, count, size, strings, data = args
        if self.fail:
            raise OSError("the Event Log is full")
        assert (handle, category, sid, count, size, data) == (7, 0, None, 1, 0, None)
        text = ctypes.cast(strings, ctypes.POINTER(ctypes.c_wchar_p))[0]
        self.events.append((kind, event, text))
        return 1

    def DeregisterEventSource(self, handle: int) -> int:  # noqa: N802
        self.closed.append(handle)
        return 1


@pytest.fixture
def api() -> Any:
    return Advapi()


def _logger(handler: logging.Handler) -> logging.Logger:
    logger = logging.getLogger("georeg.test-eventlog")
    logger.handlers[:] = [handler]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    return logger


def test_warnings_and_errors_go_to_the_event_log(api: Advapi) -> None:
    handler = EventLogHandler("georeg", api=api)
    log = _logger(handler)
    log.info("not this one")
    log.warning("the share answered slowly")
    with logs.in_task("job-1", "img-7.tif", "register"):
        try:
            raise RuntimeError("no match")
        except RuntimeError:
            log.exception("the task failed")
    assert [(k, e) for k, e, _ in api.events] == [(eventlog.WARNING, 1000), (eventlog.ERROR, 1000)]
    assert api.events[0][2] == "georeg.test-eventlog: the share answered slowly"
    text = api.events[1][2]
    assert text.startswith("georeg.test-eventlog: the task failed\njob_id job-1, image img-7.tif")
    assert "RuntimeError: no match" in text
    handler.close()
    handler.close()  # once only
    assert api.closed == [7]


def test_a_long_event_is_cut(api: Advapi) -> None:
    _logger(EventLogHandler("georeg", api=api)).error("x" * 50_000)
    assert len(api.events[0][2]) == eventlog.MAX_TEXT


def test_a_failing_event_log_does_not_stop_the_service(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(logging, "raiseExceptions", True)
    _logger(EventLogHandler("georeg", api=Advapi(fail=True))).error("lost")
    assert "the Event Log is full" in capsys.readouterr().err  # logging's own report
    with pytest.raises(OSError, match="cannot be opened"):
        EventLogHandler("georeg", api=Advapi(handle=0))


@pytest.mark.parametrize(
    ("level", "kind"),
    [
        (logging.CRITICAL, eventlog.ERROR),
        (logging.ERROR, eventlog.ERROR),
        (logging.WARNING, eventlog.WARNING),
        (logging.INFO, eventlog.INFORMATION),
    ],
)
def test_event_types(level: int, kind: int) -> None:
    assert eventlog.event_type(level) == kind


def test_only_windows_services_use_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """GEOREG_EVENT_LOG is the MSI's: elsewhere it is ignored."""
    monkeypatch.setenv("GEOREG_EVENT_LOG", "georeg")
    monkeypatch.setattr("sys.platform", "linux")
    before = list(logging.getLogger().handlers)
    logs.configure("text")
    assert logging.getLogger().handlers == before
