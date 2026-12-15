"""Stopping a worker after its running tasks: Ctrl+C, SIGTERM, and ``georeg drain``
before an update or a reboot (plan, Phase 6: Windows hardening)."""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from georeg.cli import main, run_until_stopped


def _workers(stop: threading.Event, n: int = 2) -> tuple[list[threading.Thread], list[str]]:
    """Threads that each finish one 'task' after ``stop``, as the workers do."""
    finished: list[str] = []

    def work(i: int) -> None:
        stop.wait()
        time.sleep(0.05)  # the running task's last step
        finished.append(f"task {i}")

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    return threads, finished


def test_a_drain_file_stops_the_workers_after_their_tasks(tmp_path: Path) -> None:
    stop = threading.Event()
    threads, finished = _workers(stop)
    drain = tmp_path / "drain"
    threading.Timer(0.1, drain.touch).start()
    run_until_stopped(stop, threads, drain, poll_s=0.02)
    assert sorted(finished) == ["task 0", "task 1"]
    assert not drain.exists()
    assert (tmp_path / "drain.done").exists()  # georeg drain's sign that it is done


def test_a_drain_asked_while_the_worker_was_down_is_answered_at_once(tmp_path: Path) -> None:
    """Asked as the service restarts or the machine boots: the worker that starts stops,
    never leaving georeg drain to think a running worker drained."""
    stop = threading.Event()
    threads, finished = _workers(stop, 1)
    drain = tmp_path / "drain"
    drain.touch()
    run_until_stopped(stop, threads, drain, poll_s=0.02)
    assert finished == ["task 0"]
    assert (tmp_path / "drain.done").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is POSIX's")
def test_sigterm_stops_the_workers_after_their_tasks() -> None:
    """As systemd, Podman and Kubernetes stop a worker: it finishes its tasks first."""
    stop = threading.Event()
    threads, finished = _workers(stop)
    before = signal.getsignal(signal.SIGTERM)
    threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGTERM)).start()
    run_until_stopped(stop, threads, poll_s=0.02)
    assert sorted(finished) == ["task 0", "task 1"]
    assert signal.getsignal(signal.SIGTERM) is before  # put back


def test_ctrl_c_stops_the_workers_after_their_tasks() -> None:
    stop = threading.Event()
    threads, finished = _workers(stop, 1)

    class Interrupted(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            if not stop.is_set():
                raise KeyboardInterrupt
            super().join(timeout)

    first = Interrupted(target=threads[0].join, daemon=True)
    first.start()
    run_until_stopped(stop, [first, *threads], poll_s=0.02)
    assert finished == ["task 0"]


def test_georeg_drain_waits_for_the_worker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    drain = tmp_path / "drain"

    def worker() -> None:  # sees the file, finishes, answers
        while not drain.exists():
            time.sleep(0.01)
        time.sleep(0.05)
        drain.replace(tmp_path / "drain.done")

    (tmp_path / "drain.done").touch()  # the last drain's answer is not this one's
    threading.Thread(target=worker, daemon=True).start()
    assert main(["drain", str(drain), "--timeout", "5"]) == 0
    assert "drained" in capsys.readouterr().err
    # no worker answering (one that just started deleted nothing): it says so, and the
    # request stays for the worker to find
    assert main(["drain", str(drain), "--timeout", "0.05"]) == 2
    assert "still draining" in capsys.readouterr().err
    assert drain.exists()
