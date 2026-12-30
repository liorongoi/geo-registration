"""georeg on one person's Windows PC (georeg.deploy.desktop), on any system: PostgreSQL's
programs are recorded, not run, and the coordinator is a small stand-in server.
tests/contract/test_desktop.py runs the real ones."""

from __future__ import annotations

import json
import socket
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from georeg.cli import build_parser
from georeg.deploy import desktop
from georeg.deploy.desktop import DesktopError, Site, prepare
from georeg.deploy.windows import Layout
from georeg.jobs.postgres import read_password

#: A coordinator that answers /health and /jobs as georeg's does.
STAND_IN = """
import http.server, json, os, socketserver, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = {"/health": {"status": "ok"}, "/jobs": [
            {"state": "running"}, {"state": "paused"}, {"state": "done"}]}[self.path]
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def log_message(self, *a): pass
print("up", flush=True)
# Not HTTPServer: it looks its own name up, which takes a Mac without DNS half a minute.
# Like the real one, it takes a port whose last connections are still closing.
socketserver.TCPServer.allow_reuse_address = os.name == "posix"
socketserver.TCPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    return Layout(tmp_path / "Programs" / "georeg", tmp_path / "Local" / "georeg")


class Postgres:
    """Records PostgreSQL's programs, and leaves the files they would."""

    def __init__(self, layout: Layout) -> None:
        self.layout, self.calls, self.up = layout, list[list[str]](), False

    def __call__(self, argv: Sequence[str]) -> None:
        self.calls.append(list(argv))
        pid = self.layout.pgdata / "postmaster.pid"
        if Path(argv[0]).stem == "initdb":
            new = Path(argv[argv.index("-D") + 1])
            new.mkdir()
            (new / "PG_VERSION").write_text("16\n")
        elif argv[1] == "status":
            if not self.up:
                raise DesktopError("pg_ctl.exe failed (3): no server running")
        else:
            self.up = argv[1] == "start"
            if self.up:
                port = argv[-1].split()[1]
                pid.write_text(f"1\n{self.layout.pgdata}\n0\n{port}\n\n127.0.0.1\n")
            else:
                pid.unlink()

    @property
    def actions(self) -> list[str]:
        return [Path(c[0]).stem if "initdb" in c[0] else c[1] for c in self.calls]


@pytest.fixture
def site(layout: Layout, monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    site = Site(layout, port=_free(), pg_port=_free(), run=Postgres(layout))
    monkeypatch.setattr(Site, "argv", lambda self: [sys.executable, "-c", STAND_IN, str(self.port)])
    yield site
    site.stop()  # a failed test leaves no program behind


def _free() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_the_set_up_makes_the_database_once_and_keeps_the_work_folder(
    layout: Layout, tmp_path: Path
) -> None:
    run, work = Postgres(layout), tmp_path / "תמונות"
    prepare(layout, work, run)
    assert work.is_dir()
    assert desktop.load_roots(layout) == {"work": str(work)}
    password, key = read_password(layout.password_file), layout.secret_key_file.read_text()
    assert len(password) >= 40
    (initdb,) = run.calls
    assert "--auth=scram-sha-256" in initdb
    assert f"--pwfile={layout.password_file}" in initdb
    assert password not in " ".join(initdb)

    desktop.save_roots(layout, {"work": str(work), "dem": str(tmp_path)})
    prepare(layout, tmp_path / "elsewhere", run)  # an upgrade
    assert run.actions == ["initdb"]
    assert read_password(layout.password_file) == password
    assert layout.secret_key_file.read_text() == key
    assert desktop.load_roots(layout) == {
        "work": str(tmp_path / "elsewhere"), "dem": str(tmp_path)}  # fmt: skip


@pytest.mark.parametrize("text", ["", "[]", '{"roots": {"Work": "/a"}}',
                                  '{"roots": {"work": "a"}}', '{"roots": 3}'])  # fmt: skip
def test_a_broken_settings_file_says_what_to_do(layout: Layout, text: str) -> None:
    layout.data.mkdir(parents=True)
    desktop.settings_file(layout).write_text(text)
    with pytest.raises(DesktopError, match="delete it and choose your folders again"):
        desktop.load_roots(layout)


@pytest.mark.parametrize(("folder", "name"), [
    ("Orthophotos 2026", "orthophotos-2026"), ("תמונות", "folder"), ("2026 Images", "images"),
    ("work", "work-2"), ("", "folder"), ("x" * 90, "x" * 28)])  # fmt: skip
def test_a_folder_gets_a_storage_name(folder: str, name: str, tmp_path: Path) -> None:
    path = tmp_path / folder if folder else Path(tmp_path.anchor)
    assert desktop.root_name(path, ["work"]) == name


def test_the_coordinators_command_is_one_the_cli_takes(layout: Layout, tmp_path: Path) -> None:
    prepare(layout, tmp_path / "work", Postgres(layout))
    argv = Site(layout, port=8123, pg_port=5599).argv()
    assert argv[0] == str(layout.python)
    args = build_parser().parse_args(argv[argv.index("georeg.cli") + 1 :])
    assert (args.host, args.port, args.workers) == ("127.0.0.1", 8123, [])  # auto
    assert args.dsn == "georeg@127.0.0.1:5599/postgres"
    assert args.password_file == layout.password_file
    assert args.root == [f"work={tmp_path / 'work'}"]


def test_it_starts_and_stops_everything(site: Site) -> None:
    pg = site.run
    assert isinstance(pg, Postgres)
    site.start(timeout=30)
    try:
        assert site.healthy()
        assert site.active_jobs() == 2
        running = json.loads(site.running_file.read_text())
        assert running["url"] == site.url
        assert "listen_addresses=127.0.0.1" in pg.calls[-1][-1]
        site.restart()  # new folders: the database stays up
        assert site.healthy()
    finally:
        site.stop()
    assert pg.actions == ["initdb", "start", "status", "status", "stop"]
    assert not site.alive()
    assert site.active_jobs() == 0
    assert not site.running_file.exists()
    site.stop()  # nothing left to stop
    assert pg.actions[-1:] == ["stop"]
    assert len(pg.calls) == 5


def test_a_database_left_running_is_used_again(site: Site) -> None:
    prepare(site.layout, run=site.run)
    site.run([str(site.layout.home / "pg_ctl.exe"), "start", "-o", "-p 5777 -c x=y"])
    site.start(timeout=30)
    site.stop()
    assert site.pg_port == 5777


def test_a_database_a_pc_switched_off_left_is_started_again(site: Site) -> None:
    prepare(site.layout, run=site.run)
    (site.layout.pgdata / "postmaster.pid").write_text("1\n")
    site.start(timeout=30)
    site.stop()
    assert isinstance(site.run, Postgres)
    assert site.run.actions == ["initdb", "status", "start", "status", "stop"]


def test_a_database_cut_off_half_way_is_made_again(layout: Layout) -> None:
    new = layout.data / "pgdata.new"
    new.mkdir(parents=True)
    (new / "PG_VERSION").write_text("16\n")
    (new / "half").touch()
    run = Postgres(layout)
    prepare(layout, run=run)
    assert run.actions == ["initdb"]
    assert [p.name for p in layout.pgdata.iterdir()] == ["PG_VERSION"]
    assert not new.exists()


def test_moving_the_database_waits_for_an_antivirus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, real, busy = tmp_path / "a", Path.rename, iter([True, False])
    source.mkdir()

    def rename(self: Path, to: Path) -> Path:
        if next(busy, True):
            raise PermissionError("in use")
        return real(self, to)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(desktop.time, "sleep", lambda s: None)
    desktop._move(source, tmp_path / "b")
    assert (tmp_path / "b").is_dir()
    with pytest.raises(PermissionError):
        desktop._move(tmp_path / "b", source)


def test_quit_stops_a_database_left_running(layout: Layout) -> None:
    run = Postgres(layout)
    prepare(layout, run=run)
    run(["pg_ctl", "start", "-p 5777 -c x=y"])
    assert desktop.quit_running(layout, run=run)
    assert run.actions[-2:] == ["status", "stop"]
    assert desktop.quit_running(layout, run=run)  # nothing left
    assert run.actions[-1] == "stop"


def test_quit_says_when_the_database_stays(
    layout: Layout, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stays(layout: Layout) -> bool:
        raise DesktopError("pg_ctl.exe failed (1)")

    monkeypatch.setattr(desktop, "quit_running", stays)
    assert desktop.main(["--quit", *_folders(layout)]) == 2
    assert "database is still running" in capsys.readouterr().err


def test_a_coordinator_that_ends_says_why(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        Site, "argv", lambda self: [sys.executable, "-c", "raise SystemExit('no such root')"]
    )
    with pytest.raises(DesktopError, match="no such root"):
        site.start(timeout=30)
    site.stop()


def test_a_start_that_takes_too_long_or_is_stopped_ends(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        Site, "argv", lambda self: [sys.executable, "-c", "import time; time.sleep(60)"]
    )
    with pytest.raises(DesktopError, match="did not answer"):
        site.start(timeout=0.1)
    site.stop()
    stop = threading.Event()
    stop.set()
    site.start(stop, timeout=30)  # returns at once, not up
    assert not site.running_file.exists()
    site.stop()


def test_a_port_in_use_is_passed_over() -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert desktop.free_port(port) != port
    free = _free()
    assert desktop.free_port(free, avoid=[free]) != free


def test_a_range_windows_keeps_is_left_for_any_free_port(monkeypatch: pytest.MonkeyPatch) -> None:
    real = desktop._bound
    monkeypatch.setattr(desktop, "_bound", lambda port: None if port else real(port))
    assert not 8000 <= desktop.free_port(8000) < 8100
    monkeypatch.setattr(desktop, "_bound", lambda port: None)
    with pytest.raises(DesktopError, match="no free port"):
        desktop.free_port(8000)


def test_a_program_that_fails_says_what_it_said() -> None:
    with pytest.raises(DesktopError, match=r"failed \(4\): no space"):
        desktop.run_program([sys.executable, "-c", "print('no space'); raise SystemExit(4)"])


def test_a_second_start_shows_the_first_window(layout: Layout) -> None:
    with desktop.only_one(layout) as alone:
        assert alone
        assert desktop.show_window(layout, minimized=False) == 0  # opens none
        assert desktop.asked(layout, "show")
        assert not desktop.asked(layout, "show")
        assert not desktop.quit_running(layout, timeout=0)


def test_quit_waits_until_the_window_has_gone(layout: Layout) -> None:
    assert desktop.main(["--quit", *_folders(layout)]) == 0  # never started
    ready = threading.Event()

    def window() -> None:
        with desktop.only_one(layout):
            ready.set()
            while not desktop.asked(layout, "quit"):
                ready.wait(0.01)

    thread = threading.Thread(target=window)
    thread.start()
    ready.wait()
    assert desktop.main(["--quit", *_folders(layout)]) == 0
    thread.join(timeout=10)
    assert not thread.is_alive()


def test_quit_says_when_it_did_not(layout: Layout, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    never: Callable[[Layout], bool] = lambda layout: False  # noqa: E731
    monkeypatch.setattr(desktop, "quit_running", never)
    assert desktop.main(["--quit", *_folders(layout)]) == 2
    assert "still running" in capsys.readouterr().err


def test_a_set_up_that_fails_is_logged(layout: Layout, tmp_path: Path,
                                       capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    # No PostgreSQL in the install folder.
    assert desktop.main(["--setup", "--work", str(tmp_path / "work"), *_folders(layout)]) == 1
    assert "error:" in capsys.readouterr().err
    assert "Traceback" in (layout.logs / "desktop.log").read_text()
    (layout.pgdata).mkdir()
    (layout.pgdata / "PG_VERSION").write_text("16\n")
    assert desktop.main(["--setup", "--work", str(tmp_path / "work"), *_folders(layout)]) == 0


def test_big_logs_start_anew(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(desktop, "_LOG_MAX", 3)
    log = tmp_path / "a.log"
    log.write_text("long")
    desktop.rotate(log)
    assert not log.exists()
    assert (tmp_path / "a.log.1").read_text() == "long"


def _folders(layout: Layout) -> list[str]:
    return ["--home", str(layout.home), "--data", str(layout.data)]


def test_the_port_is_kept_beside_the_folders(layout: Layout, tmp_path: Path) -> None:
    run = Postgres(layout)
    assert desktop.load_port(layout) == desktop.DEFAULT_PORT != 8000
    prepare(layout, tmp_path / "work", run, port=8620)
    prepare(layout, None, run)  # an upgrade that names none
    desktop.save_roots(layout, {"work": str(tmp_path)})
    assert desktop.load_port(layout) == 8620
    assert desktop.load_roots(layout) == {"work": str(tmp_path)}
    assert Site(layout).port == 8620


@pytest.mark.parametrize("port", [80, 6999, 10080, 55433, 65536])
def test_a_port_a_browser_or_windows_refuses_is_not_kept(layout: Layout, port: int) -> None:
    with pytest.raises(DesktopError, match="choose one from 7000 to 65535"):
        desktop.save_port(layout, port)
    layout.data.mkdir(parents=True)
    desktop.settings_file(layout).write_text(json.dumps({"port": port}))
    assert desktop.load_port(layout) == desktop.DEFAULT_PORT


def test_the_installer_sets_the_port(layout: Layout, capsys: pytest.CaptureFixture[str]) -> None:
    where = ["--home", str(layout.home), "--data", str(layout.data)]
    assert desktop.main([*where, "--setup", "--port", "80"]) == 1
    assert "choose one from" in capsys.readouterr().err
    assert not layout.pgdata.exists()
    layout.data.mkdir(parents=True, exist_ok=True)
    desktop.save_port(layout, 9420)
    desktop.save_roots(layout, {"work": str(layout.data)})
    # The installer reads it from this very line (georeg.nsi, KeptPort).
    assert ' "port": 9420' in desktop.settings_file(layout).read_text()[:40]


def test_a_port_never_costs_the_folders(layout: Layout) -> None:
    layout.data.mkdir(parents=True)
    desktop.save_port(layout, 9420)
    assert desktop.load_roots(layout) == {}  # a port alone is no broken file
    broken = '{"roots": {"work": "C:/a"},}'
    desktop.settings_file(layout).write_text(broken)
    with pytest.raises(ValueError, match="cannot be read"):
        desktop.save_port(layout, 8620)
    assert desktop.settings_file(layout).read_text() == broken


def test_the_search_for_a_port_ends_at_the_last(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[int] = []
    monkeypatch.setattr(desktop, "_bound", lambda port: tried.append(port) or (port or 9999))
    monkeypatch.setattr(desktop, "answers", lambda port: port > 65000)
    assert desktop.free_port(65530) == 9999
    assert max(tried) == 65535


def test_a_taken_port_is_left_until_the_next_start(
    layout: Layout, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Site, "argv", lambda self: [sys.executable, "-c", STAND_IN, str(self.port)])
    prepare(layout, tmp_path / "work", Postgres(layout))
    wanted = _free()
    while wanted not in desktop.PORTS or wanted in {10080, 55433}:
        wanted = _free()
    desktop.save_port(layout, wanted)
    site = Site(layout, pg_port=_free(), run=Postgres(layout))
    try:
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", wanted))
            taken.listen()
            site.start(timeout=60)
            assert site.port != site.wanted == wanted
            took = site.port
        site.restart()  # folders added: the page that is open stays where it is
        assert site.port == took
        site.stop()
        site = Site(layout, pg_port=_free(), run=Postgres(layout))
        site.start(timeout=60)
        assert site.port == wanted
    finally:
        site.stop()
