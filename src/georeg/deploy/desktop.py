"""georeg on one person's Windows PC, with no administrator's help (ADR 0020).

The per-user installer (``packaging/windows/georeg.nsi``) puts georeg under the user's own
``%LOCALAPPDATA%\\Programs\\georeg`` and its Start menu entry runs this module. There are
no Windows services, which only an administrator may register. Instead, one window starts
everything as the user, and stops it when it is closed:

* **PostgreSQL**, on this PC's own address, with its data under ``%LOCALAPPDATA%\\georeg``;
* the **coordinator** with this PC's workers (``georeg serve --workers auto``), on this
  PC's own address too, so that nothing is asked of the firewall;
* the user's browser, on georeg's page, once it answers.

The installer runs ``--setup``, which makes the database and keeps the work folder the user
chose. Only one window runs per user: starting georeg again shows the first one, and
``--quit`` (an upgrade, an uninstall) asks it to stop and waits until it has. A job that is
running when georeg stops goes on at the next start, as after a service's restart.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import locale
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from queue import Empty, Queue
from typing import IO, Any, Final

from georeg import own_folders
from georeg.connectors.vault import load_or_create_key
from georeg.deploy.windows import (
    DEFAULT_PG_PORT,
    PG_HOST,
    Layout,
    initdb_argv,
    local_dsn,
    new_password,
    program_env,
    serve_argv,
)
from georeg.jobs.model import JOB_ACTIVE
from georeg.jobs.postgres import PostgresOrchestrator, connect_from_dsn, read_password
from georeg.own_folders import root_name
from georeg.qa.report import atomic_write

#: Not 8000, which many other programs that open in the browser use too (Lior, 22 Dec 2026).
DEFAULT_PORT: Final = 8420
#: The ports a user may choose. Below are many programs' own, and browsers refuse to open 10080.
PORTS: Final = range(7000, 65536)
#: The other is the database's own.
_REFUSED_PORTS: Final = (10080, DEFAULT_PG_PORT)
#: The storage root of the folder chosen in the installer.
WORK: Final = "work"
#: How long georeg's page may take to answer, in seconds: the first start compiles the
#: kernels, and an antivirus reads every file of a new install.
START_TIMEOUT_S: Final = 600.0
#: How long ``--quit`` waits for the running window to stop, in seconds.
QUIT_TIMEOUT_S: Final = 90.0
#: A log above this size starts anew at the next start (the last one is kept).
_LOG_MAX: Final = 10 * 2**20
#: Windows' CREATE_NO_WINDOW: a console program started from a window shows no console.
_NO_WINDOW: Final = 0x08000000 if sys.platform == "win32" else 0

Run = Callable[[Sequence[str]], None]


class DesktopError(Exception):
    """georeg cannot start (or stop) here: what happened, and what the user can do."""


# ------------------------------------------------------------------------- settings


def settings_file(layout: Layout) -> Path:
    return layout.data / "desktop.json"


def load_roots(layout: Layout) -> dict[str, str]:
    """The folders georeg may use, by storage root name; none before the set-up."""
    try:
        return own_folders.load_roots(settings_file(layout))
    except ValueError as exc:
        raise DesktopError(str(exc)) from exc


def check_port(port: int) -> int:
    if port not in PORTS or port in _REFUSED_PORTS:
        raise DesktopError(f"port {port}: choose one from {PORTS[0]} to {PORTS[-1]}, but not "
                           "10080, which browsers do not open, or "
                           f"{DEFAULT_PG_PORT}, the database's own")  # fmt: skip
    return port


def load_port(layout: Layout) -> int:
    """The port the user chose for georeg's page, or the usual one."""
    try:
        kept = json.loads(settings_file(layout).read_text(encoding="utf-8"))
        return check_port(int(kept.get("port", DEFAULT_PORT)))
    except (OSError, ValueError, TypeError, AttributeError, DesktopError):
        return DEFAULT_PORT  # nothing kept, or not to be read: load_roots says so


def save_port(layout: Layout, port: int) -> None:
    own_folders.save_setting(settings_file(layout), "port", check_port(port))


def save_roots(layout: Layout, roots: dict[str, str]) -> None:
    own_folders.save_roots(settings_file(layout), roots)


# -------------------------------------------------------------------------- set-up


def tool_path(path: Path) -> str:
    """``path`` as PostgreSQL's programs can take it. They read paths in the system's old
    8-bit code page, so a user folder in another script (a Hebrew name on an English
    Windows) is given by its short 8.3 name."""
    if sys.platform == "win32":  # pragma: no cover (Windows only; CI installs it)
        return _short_path(path)
    else:
        return str(path)


def run_program(argv: Sequence[str]) -> None:
    """Runs a PostgreSQL program with no console; what it said is in the error. Its output
    goes through a file: the server ``pg_ctl`` starts would keep a pipe open."""
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryFile() as out:
        done = subprocess.run(list(argv), stdin=subprocess.DEVNULL, stdout=out,  # noqa: S603
                              stderr=subprocess.STDOUT, check=False,
                              creationflags=_NO_WINDOW)  # fmt: skip
        if done.returncode:
            out.seek(0)
            said = out.read().decode(errors="replace").strip()
            raise DesktopError(f"{Path(argv[0]).name} failed ({done.returncode}): {said}")


def prepare(
    layout: Layout, work: Path | None = None, run: Run = run_program, port: int | None = None
) -> None:
    """Makes what georeg needs under ``layout.data``: the folders, the database with a
    random password, the key that seals map-service passwords, and the ``work`` folder as
    the first storage root. Done again (an upgrade), it keeps what is there."""
    for d in (layout.data, layout.logs, layout.numba, layout.password_file.parent,
              _control(layout)):  # fmt: skip
        d.mkdir(parents=True, exist_ok=True)
    if not layout.password_file.exists():
        new_password(layout.password_file)
    load_or_create_key(layout.secret_key_file)
    if not (layout.pgdata / "PG_VERSION").exists():
        # Made beside its place and moved in whole: one cut off half way is made again.
        new = layout.pgdata.with_name("pgdata.new")
        if new.exists():
            shutil.rmtree(new)
        run(initdb_argv(tool_path(_pg(layout, "initdb")),
                        str(Path(tool_path(layout.data)) / new.name),
                        tool_path(layout.password_file)))  # fmt: skip
        _move(new, layout.pgdata)
    if work is not None:
        work.mkdir(parents=True, exist_ok=True)
        save_roots(layout, load_roots(layout) | {WORK: str(work)})
    if port is not None:
        save_port(layout, port)


def _move(source: Path, to: Path, tries: int = 20) -> None:
    """Renames a folder, trying for a few seconds: an antivirus may still be reading it."""
    while True:
        try:
            source.rename(to)
        except PermissionError:
            tries -= 1
            if not tries:
                raise
            time.sleep(0.5)
        else:
            return


def _pg(layout: Layout, program: str) -> Path:
    return layout.home / "pgsql" / "bin" / f"{program}.exe"


# -------------------------------------------------------------------- one at a time


def _control(layout: Layout) -> Path:
    return layout.data / "control"


def ask(layout: Layout, what: str) -> None:
    """Asks the running window to ``show`` itself or to ``quit``."""
    _control(layout).mkdir(parents=True, exist_ok=True)
    (_control(layout) / what).touch()


def asked(layout: Layout, what: str) -> bool:
    """Whether another start asked for ``what`` since the last call."""
    try:
        (_control(layout) / what).unlink()
    except OSError:
        return False
    return True


@contextlib.contextmanager
def only_one(layout: Layout) -> Iterator[bool]:
    """Whether this is the user's only georeg window; it stays so until the block ends
    (or the process, however it ends: Windows then frees the lock)."""
    layout.data.mkdir(parents=True, exist_ok=True)
    with (layout.data / "desktop.lock").open("a+b") as f:
        if _lock(f):
            for what in ("show", "quit"):  # asked of a window that has gone
                asked(layout, what)
            yield True
        else:
            yield False


def _lock(f: IO[bytes]) -> bool:
    try:
        if sys.platform == "win32":  # pragma: no cover (Windows only)
            import msvcrt  # noqa: PLC0415

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def quit_running(layout: Layout, timeout: float = QUIT_TIMEOUT_S, run: Run = run_program) -> bool:
    """Asks the running window to stop georeg and waits until it has; True when none runs
    (any more). A database left by a window that was ended by force is stopped too."""
    if not layout.data.exists():
        return True
    deadline = time.monotonic() + timeout
    while True:
        with only_one(layout) as alone:
            if alone:
                stop_database(layout, run)
                return True
        if time.monotonic() >= deadline:
            return False
        ask(layout, "quit")
        time.sleep(0.5)


# --------------------------------------------------------------------- the programs


def _pg_ctl(layout: Layout, run: Run, action: str, *more: str) -> None:
    run([tool_path(_pg(layout, "pg_ctl")), action, "-D", tool_path(layout.pgdata), "-w",
         *more])  # fmt: skip


def database_runs(layout: Layout, run: Run) -> bool:
    if not (layout.pgdata / "postmaster.pid").exists():
        return False
    try:
        _pg_ctl(layout, run, "status")
    except DesktopError:  # the file was left by a PC that was switched off
        return False
    return True


def stop_database(layout: Layout, run: Run) -> None:
    """Stops the database, if it runs, once it has written everything out."""
    if database_runs(layout, run):
        _pg_ctl(layout, run, "stop", "-m", "fast")


def free_port(preferred: int, avoid: Iterable[int] = ()) -> int:
    """``preferred`` when nothing on this PC uses it (another user's georeg, the MSI's
    services), else a free port near it, else any: Windows can keep a whole range of ports
    for Hyper-V, WSL or Docker."""
    skip = set(avoid)
    for port in [*range(preferred, min(preferred + 100, 65536)), *[0] * 10]:  # 0: one Windows picks
        found = _bound(port)
        # Windows lets 127.0.0.1 be bound beside a program that listens on every address.
        if found is not None and found not in skip and not answers(found):
            return found
    raise DesktopError("no free port on this PC")


def _bound(port: int) -> int | None:
    """The port a program of ours could listen on, asked for ``port``; None if it is not
    to be had."""
    with socket.socket() as probe:
        if sys.platform == "win32":  # pragma: no cover (Windows shares ports otherwise)
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((PG_HOST, port))
        except OSError:
            return None
        return int(probe.getsockname()[1])


def answers(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((PG_HOST, port)) == 0


def rotate(path: Path) -> None:
    """Starts a log anew when it has grown past :data:`_LOG_MAX`; the last one is kept."""
    if path.exists() and path.stat().st_size > _LOG_MAX:
        path.replace(path.with_name(path.name + ".1"))


class Site:
    """georeg's programs on this PC: :meth:`start` them, :meth:`stop` them. After a start,
    ``url`` is georeg's page."""

    def __init__(self, layout: Layout, *, port: int | None = None,
                 pg_port: int = DEFAULT_PG_PORT, run: Run = run_program) -> None:  # fmt: skip
        self.layout, self.run = layout, run
        self.fixed_port = port  # None: the user's, read at each start
        self.wanted = port or load_port(layout)
        self.port, self.pg_port = self.wanted, pg_port
        self.process: subprocess.Popen[bytes] | None = None
        self._job: object = None  # Windows' job object: open as long as this process

    @property
    def url(self) -> str:
        return f"http://{PG_HOST}:{self.port}/"

    @property
    def log(self) -> Path:
        return self.layout.logs / "georeg.log"

    @property
    def running_file(self) -> Path:
        """Where the running georeg is found, for scripts: its url and process."""
        return self.layout.data / "running.json"

    def start(self, stop: threading.Event | None = None,
              timeout: float = START_TIMEOUT_S) -> None:  # fmt: skip
        """Starts the database and the coordinator and waits until its page answers, or
        ``stop`` is set."""
        prepare(self.layout, run=self.run)
        self._start_database()
        self._start_coordinator()
        self._wait(stop or threading.Event(), timeout)

    def _start_database(self) -> None:
        if database_runs(self.layout, self.run):
            # Left from a window that was ended by force, or up during a restart.
            lines = (self.layout.pgdata / "postmaster.pid").read_text().splitlines()
            self.pg_port = int(lines[3])
            return
        self.pg_port = free_port(self.pg_port)
        log = self.layout.logs / "postgres.log"
        rotate(log)
        _pg_ctl(self.layout, self.run, "start",
                "-l", str(Path(tool_path(log.parent)) / log.name), "-o",
                     f"-p {self.pg_port} -c listen_addresses={PG_HOST} "
                     "-c unix_socket_directories=")  # fmt: skip

    def argv(self) -> list[str]:
        """The coordinator's command line, with this PC's workers in its process."""
        layout = self.layout
        # UTF-8 mode: a folder name in any script may be printed to the log.
        argv = [str(layout.python), "-I", "-X", "utf8", "-m", "georeg.cli",
                *serve_argv(layout, PG_HOST, self.port, local_dsn(self.pg_port))]  # fmt: skip
        for name, folder in load_roots(layout).items():
            argv += ["--root", f"{name}={folder}"]
        # The web app adds folders to the same file, by the system's own window.
        return [*argv, "--own-folders", str(settings_file(layout))]

    def _start_coordinator(self) -> None:
        wanted = self.fixed_port or load_port(self.layout)
        if wanted != self.wanted:  # else the one it had: the page that is open is there
            self.wanted = self.port = wanted
        self.port = free_port(self.port, avoid=(self.pg_port, *_REFUSED_PORTS))
        rotate(self.log)
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(  # noqa: S603 (our own python)
                self.argv(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                cwd=self.layout.data, env=os.environ | program_env(self.layout),
                creationflags=_NO_WINDOW)  # fmt: skip
        if sys.platform == "win32":  # pragma: no cover (Windows only)
            self._job = _ends_with_us(self.process)

    def _wait(self, stop: threading.Event, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while not self.healthy():
            if stop.is_set():
                return
            if not self.alive():
                raise DesktopError(f"georeg stopped while it was starting:\n{self.tail()}")
            if time.monotonic() >= deadline:
                raise DesktopError(f"georeg did not answer in {timeout / 60:.0f} minutes; "
                                   f"see {self.log}")  # fmt: skip
            stop.wait(0.5)
        assert self.process is not None  # noqa: S101 (healthy: it was started)
        text = json.dumps({"url": self.url, "pid": self.process.pid, "pg_port": self.pg_port})
        atomic_write(self.running_file, lambda p: p.write_text(text, encoding="utf-8"))

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def healthy(self) -> bool:
        health = self._get("health")
        return self.alive() and isinstance(health, dict) and health.get("status") == "ok"

    def active_jobs(self) -> int:
        """How many jobs have work left (0 when georeg does not answer)."""
        jobs = self._get("jobs")
        if not isinstance(jobs, list):
            return 0
        return sum(isinstance(j, dict) and j.get("state") in JOB_ACTIVE for j in jobs)

    def _get(self, path: str) -> Any:
        # Straight to this PC, whatever proxy Windows is set to use.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(self.url + path, timeout=3) as r:
                return json.load(r)
        except (OSError, ValueError):
            return None

    def tail(self, lines: int = 12) -> str:
        """The end of georeg's log."""
        try:
            with self.log.open("rb") as f:
                f.seek(max(0, self.log.stat().st_size - 2**16))
                text = f.read().decode(errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def stop_coordinator(self) -> None:
        """Ends the coordinator. Its running tasks go back to the queue at once, the try not
        counted: a user may stop georeg as often as they like."""
        self.running_file.unlink(missing_ok=True)
        if self.process is None:
            return
        ours = self.alive()  # one that ended by itself keeps its count
        self.process.terminate()
        self.process.wait(timeout=30)
        self.process = None
        if ours:
            try:
                connect = connect_from_dsn(local_dsn(self.pg_port),
                                           read_password(self.layout.password_file),
                                           timeout=30)  # fmt: skip
                with contextlib.closing(PostgresOrchestrator(connect)) as queue:
                    queue.release_all("georeg was stopped")
            except Exception as exc:  # then they go back when their leases run out
                _note(self.layout, exc)

    def stop(self) -> None:
        """Stops the coordinator, then the database (which writes everything out)."""
        self.stop_coordinator()
        stop_database(self.layout, self.run)

    def restart(self, stop: threading.Event | None = None) -> None:
        """Starts again whatever is not running, with the folders as they are now."""
        self.stop_coordinator()
        self.start(stop)


if sys.platform == "win32":  # pragma: no cover (Windows only; CI installs it)
    import ctypes
    from ctypes import wintypes

    def _short_path(path: Path) -> str:
        try:
            str(path).encode("mbcs", "strict")
        except UnicodeEncodeError:
            pass
        else:
            return str(path)
        get = ctypes.windll.kernel32.GetShortPathNameW
        buffer = ctypes.create_unicode_buffer(32768)
        if get(str(path), buffer, len(buffer)):
            with contextlib.suppress(UnicodeEncodeError):
                buffer.value.encode("mbcs", "strict")
                return buffer.value
        raise DesktopError(
            f"the database cannot use the folder {path}: its name is in letters outside "
            f"this Windows' code page ({locale.getpreferredencoding(False)}), and the disk "
            "keeps no short names. Install georeg from a Windows account with an English "
            "name, or ask IT for the MSI.")  # fmt: skip

    class _BasicLimits(ctypes.Structure):
        _fields_ = (("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD))  # fmt: skip

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = (("Basic", _BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t))  # fmt: skip

    def _ends_with_us(process: subprocess.Popen[bytes]) -> object:
        """Puts ``process`` in a job object that ends it when this process ends, however
        that happens; the caller keeps the handle. Without it (refused), nothing more than
        a coordinator left running after a crash of the window."""
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                                     ctypes.c_void_p, wintypes.DWORD)  # fmt: skip
        kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        job = kernel32.CreateJobObjectW(None, None)
        limits = _ExtendedLimits()
        limits.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        extended = 9  # JobObjectExtendedLimitInformation
        kernel32.SetInformationJobObject(job, extended, ctypes.byref(limits),
                                         ctypes.sizeof(limits))  # fmt: skip
        kernel32.AssignProcessToJobObject(job, int(process._handle))  # type: ignore[attr-defined]
        return job


# ----------------------------------------------------------------------- the window


class Window:  # pragma: no cover (a screen is needed: the Windows CI runs it)
    """The window: what georeg is doing, and its few buttons. The slow work runs on a
    thread, and :meth:`_tick` brings its result back to the window."""

    def __init__(self, layout: Layout, *, minimized: bool = False) -> None:
        import tkinter as tk  # noqa: PLC0415
        from tkinter import ttk  # noqa: PLC0415

        self.site = Site(layout)
        self.stop = threading.Event()
        self.done: Queue[Exception | None] = Queue()
        self.after: Callable[[Exception | None], None] | None = None  # the thread's end
        self.up = False
        self.browse = not minimized
        self.root = root = tk.Tk()
        root.title("georeg")
        icon = layout.home / "georeg.ico"
        if icon.exists():
            root.iconbitmap(default=str(icon))  # type: ignore[no-untyped-call]
        root.resizable(width=False, height=False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        frame = ttk.Frame(root, padding=20)
        frame.grid()
        self.title = ttk.Label(frame, font=("Segoe UI", 14, "bold"))
        self.title.grid(row=0, column=0, columnspan=5, sticky="w")
        self.text = ttk.Label(frame, font=("Segoe UI", 10), wraplength=460, justify="left")
        self.text.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 14))
        self.bar = ttk.Progressbar(frame, mode="indeterminate", length=460)
        self.bar.grid(row=2, column=0, columnspan=5, pady=(0, 14))
        self.open_button = ttk.Button(frame, text="Open georeg", command=self.open)
        self.folders_button = ttk.Button(frame, text="Folders...", command=self.folders)
        self.port_button = ttk.Button(frame, text="Port...", command=self.change_port)
        logs = ttk.Button(frame, text="Logs", command=lambda: _open_folder(layout.logs))
        self.stop_button = ttk.Button(frame, text="Stop and close", command=self.close)
        for i, b in enumerate(
            (self.open_button, self.folders_button, self.port_button, logs, self.stop_button)
        ):
            b.grid(row=3, column=i, sticky="ew", padx=(0, 6))
        if minimized:
            root.iconify()
        self.start()
        root.after(250, self._tick)

    def _say(self, title: str, text: str, *, busy: bool) -> None:
        self.title.configure(text=title)
        self.text.configure(text=text)
        if busy:
            self.bar.grid()
            self.bar.start(15)
        else:
            self.bar.stop()
            self.bar.grid_remove()
        self.open_button.configure(state="normal" if self.up else "disabled")
        for b in (self.folders_button, self.port_button):
            b.configure(state="disabled" if busy else "normal")

    def _background(self, work: Callable[[], None],
                    after: Callable[[Exception | None], None]) -> None:  # fmt: skip
        def run() -> None:
            try:
                work()
            except Exception as exc:  # shown in the window, whatever it is
                _note(self.site.layout, exc)
                self.done.put(exc)
            else:
                self.done.put(None)

        self.after = after
        threading.Thread(target=run, daemon=True).start()

    def start(self) -> None:
        self.up = False
        self._say("Starting georeg...", "The first start can take a few minutes. Your "
                  "browser opens when georeg is ready.", busy=True)  # fmt: skip
        self._background(lambda: self.site.restart(self.stop), self._started)

    def _started(self, failed: Exception | None) -> None:
        if failed is not None:
            self._say("georeg did not start", str(failed), busy=False)
            self.root.deiconify()
            return
        self.up = True
        moved = "" if self.site.port == self.site.wanted else (
            f"Port {self.site.wanted} is used by another program, so georeg took "
            f"{self.site.port} this time. ")  # fmt: skip
        self._say("georeg is running", f"It is at {self.site.url} on this PC. {moved}Keep this "
                  "window open (you can minimise it) while georeg works; closing it stops "
                  "georeg.", busy=False)  # fmt: skip
        if self.browse:
            self.open()
        self.browse = False

    def open(self) -> None:
        webbrowser.open(self.site.url)

    def _tick(self) -> None:
        with contextlib.suppress(Empty):
            result = self.done.get_nowait()
            after, self.after = self.after, None
            if after is not None:
                after(result)
        layout = self.site.layout
        if asked(layout, "quit"):
            self.close(ask_first=False)
        if asked(layout, "show"):
            self.root.deiconify()
            self.root.lift()
            if self.up:
                self.open()
            else:
                self.browse = True
        if self.up and self.after is None and not self.site.alive():
            self.up = False
            self._say("georeg stopped", "It ended unexpectedly. Close this window and start "
                      f"georeg again.\n\n{self.site.tail()}", busy=False)  # fmt: skip
            self.root.deiconify()
        self.root.after(500, self._tick)

    def _may_stop(self, question: str, parent: Any) -> bool:
        """Whether no job is running, or the user agrees to interrupt those that are."""
        from tkinter import messagebox  # noqa: PLC0415

        jobs = self.site.active_jobs() if self.up else 0
        return not jobs or bool(messagebox.askyesno(
            "georeg", f"{jobs} job(s) are not finished. {question}", parent=parent))  # fmt: skip

    def close(self, *, ask_first: bool = True) -> None:
        if self.stop.is_set():  # closing already
            return
        if ask_first and not self._may_stop("Stop georeg now? They go on when you start it "
                                            "again.", self.root):  # fmt: skip
            return
        self.stop.set()
        busy, self.up = self.after is not None, False
        self._say("Stopping georeg...", "Saving the database.", busy=True)
        self.stop_button.configure(state="disabled")

        def finish(_: Exception | None = None) -> None:
            self._background(self.site.stop, lambda _: self.root.destroy())

        if busy:  # a start is under way: it sees self.stop, then this follows it
            self.after = finish
        else:
            finish()

    def change_port(self) -> None:
        """Another port for georeg's page; a change restarts it."""
        from tkinter import messagebox, simpledialog  # noqa: PLC0415

        layout = self.site.layout
        port = simpledialog.askinteger(
            "georeg's port", "Two programs cannot use one port at the same time. If another "
            f"program needs georeg's, give georeg another, from {PORTS[0]} to {PORTS[-1]}:",
            parent=self.root, initialvalue=load_port(layout))  # fmt: skip
        if self.stop.is_set() or port is None or port == load_port(layout):
            return
        try:
            check_port(port)
            if port != self.site.port and free_port(port) != port:
                raise DesktopError(f"another program on this PC uses port {port}: "
                                   "choose another")  # fmt: skip
            ask = "georeg restarts on the new port, and they go on after it. Restart now?"
            if not self._may_stop(ask, self.root) or self.stop.is_set():
                return  # an installer may be stopping georeg meanwhile
            save_port(layout, port)
        except (DesktopError, OSError, ValueError) as exc:
            messagebox.showerror("georeg", str(exc), parent=self.root)
            return
        self.browse = True  # the page that is open is at the old address
        self.start()

    def folders(self) -> None:
        """The folders georeg may use: add one, take one away; a change restarts it."""
        import tkinter as tk  # noqa: PLC0415
        from tkinter import filedialog, messagebox, ttk  # noqa: PLC0415

        layout = self.site.layout
        try:
            before = load_roots(layout)
        except DesktopError as exc:
            messagebox.showerror("georeg", str(exc), parent=self.root)
            return
        roots = dict(before)
        top = tk.Toplevel(self.root)
        top.title("Folders georeg can use")
        top.transient(self.root)
        top.grab_set()
        frame = ttk.Frame(top, padding=16)
        frame.grid()
        ttk.Label(frame, wraplength=480, justify="left",
                  text="georeg reads images, orthophotos and heights from these folders, and "
                       "writes its results there. Network folders work too.").grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))  # fmt: skip
        listed = tk.Listbox(frame, width=80, height=8)
        listed.grid(row=1, column=0, columnspan=4)

        def show() -> None:
            listed.delete(0, "end")
            for name, folder in roots.items():
                listed.insert("end", f"{name}:  {folder}")

        def add() -> None:
            chosen = filedialog.askdirectory(parent=top, mustexist=True)
            if chosen and Path(chosen) not in {Path(f) for f in roots.values()}:
                roots[root_name(Path(chosen), roots)] = str(Path(chosen))
                show()

        def remove() -> None:
            chosen: tuple[int, ...] = listed.curselection()  # type: ignore[no-untyped-call]
            for i in chosen:
                del roots[list(roots)[i]]
            show()

        def save() -> None:
            if roots != before and not self._may_stop(
                    "georeg restarts to use the new folders, and they go on after it. Restart "
                    "now?", top):  # fmt: skip
                return
            top.destroy()
            if roots != before:
                # The web app may have added a folder while this list was open: it stays.
                merged = {n: f for n, f in load_roots(layout).items() if n not in before}
                for n, f in roots.items():
                    merged[n if n not in merged else root_name(Path(f), {*merged, *roots})] = f
                save_roots(layout, merged)
                self.start()

        show()
        for i, (text, command) in enumerate((("Add...", add), ("Remove", remove),
                                             ("Save", save), ("Cancel", top.destroy))):  # fmt: skip
            ttk.Button(frame, text=text, command=command).grid(row=2, column=i, sticky="ew",
                                                               pady=(10, 0))  # fmt: skip


def _open_folder(folder: Path) -> None:  # pragma: no cover (Windows only)
    if sys.platform == "win32":
        os.startfile(folder)  # noqa: S606 (Explorer, on our own folder)


def _note(layout: Layout, exc: BaseException) -> None:
    """An error, with its traceback, in ``logs\\desktop.log``."""
    layout.logs.mkdir(parents=True, exist_ok=True)
    path = layout.logs / "desktop.log"
    rotate(path)
    with path.open("a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "".join(traceback.format_exception(exc)))


# -------------------------------------------------------------------------- command


def default_layout() -> Layout:
    """The install this Python is in, and the user's own data folder."""
    return Layout(Path(sys.executable).parent.parent, _local_app_data() / "georeg")


def _local_app_data() -> Path:
    """The user's ``%LOCALAPPDATA%``, asked of Windows as the installer does: a program run
    as another user ("Run as different user") can hold the first user's variables."""
    if sys.platform == "win32":  # pragma: no cover (Windows only; CI installs it)
        buffer, csidl_local_appdata = ctypes.create_unicode_buffer(260), 0x1C
        if ctypes.windll.shell32.SHGetFolderPathW(None, csidl_local_appdata, None, 0, buffer):
            raise DesktopError("Windows names no local folder for this user")
        return Path(buffer.value)
    else:
        return Path.home() / ".local" / "share"


def show_window(layout: Layout, *, minimized: bool) -> int:
    """The window until it is closed, or the one that is open already brought up."""
    with only_one(layout) as alone:
        if not alone:
            ask(layout, "show")
            return 0
        try:
            Window(layout, minimized=minimized).root.mainloop()
        except Exception as exc:  # no console to print it on
            _note(layout, exc)
            raise
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="georeg-desktop", description=__doc__.partition("\n")[0])
    p.add_argument("--home", type=Path, help="the install folder (default: this Python's)")
    p.add_argument("--data", type=Path, help="the data folder (default: the user's own)")
    p.add_argument("--minimized", action="store_true", help="start minimised, with no browser")
    p.add_argument("--setup", action="store_true",
                   help="the installer's step: make the database, once")  # fmt: skip
    p.add_argument("--work", type=Path, metavar="FOLDER",
                   help="with --setup: the folder georeg works in (an upgrade gives none and "
                        "keeps it)")  # fmt: skip
    p.add_argument("--port", type=int, help="with --setup: the port of georeg's page (default: "
                   "the one kept)")  # fmt: skip
    p.add_argument("--quit", action="store_true",
                   help="stop the running georeg and wait until it has")  # fmt: skip
    args = p.parse_args(argv)
    usual = default_layout()
    layout = Layout(args.home or usual.home, args.data or usual.data)
    if args.quit:
        try:
            if quit_running(layout):
                return 0
            print("georeg is still running: close its window first", file=sys.stderr)
        except (DesktopError, OSError) as exc:
            _note(layout, exc)
            print(f"error: the database is still running: {exc}", file=sys.stderr)
        return 2
    if not args.setup:
        return show_window(layout, minimized=args.minimized)
    try:
        if args.port is not None:
            check_port(args.port)  # before the database is made
        prepare(layout, args.work, port=args.port)
    except (DesktopError, OSError, ValueError) as exc:
        _note(layout, exc)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"georeg's data is in {layout.data}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
