"""georeg on one Linux machine (georeg.deploy.linux_native) and its package's scripts:
PostgreSQL's programs are recorded, not run. CI installs the real package
(.github/workflows/linux-package.yml)."""

from __future__ import annotations

import http.server
import io
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from georeg.cli import build_parser
from georeg.coordinator.auth import LOCAL_ADMIN, LocalAdmin, set_admin_password
from georeg.data import manifest
from georeg.deploy import linux_native as native
from georeg.deploy.certificate import check_certificate, fingerprint, own_certificate
from georeg.deploy.desktop import DesktopError
from georeg.deploy.linux_native import prepare
from georeg.deploy.windows import Layout
from georeg.jobs import postgres
from georeg.jobs.postgres import read_password
from georeg.own_folders import load_roots, save_setting

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux machines only")

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "packaging" / "linux"


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    layout = Layout(tmp_path / "home", tmp_path / "data")
    (layout.home / "pgsql").mkdir(parents=True)
    (layout.home / "pgsql" / "PG_MAJOR").write_text("16\n")
    return layout


def initdb(argv: Sequence[str]) -> None:
    folder = Path(argv[argv.index("-D") + 1])
    folder.mkdir()
    (folder / "PG_VERSION").write_text("16\n")


def test_prepare_makes_the_data_folder_and_keeps_it(layout: Layout, tmp_path: Path) -> None:
    prepare(layout, folders={"images": str(tmp_path)}, run=initdb)
    assert layout.data.stat().st_mode & 0o777 == 0o700
    assert native.page_port(layout.data) == 8420
    password, key = read_password(layout.password_file), layout.secret_key_file.read_bytes()

    def never(argv: Sequence[str]) -> None:
        raise AssertionError(argv)

    prepare(layout, port=9000, folders={"more": "/srv/more"}, run=never)
    assert native.page_port(layout.data) == 9000
    assert load_roots(native.settings_file(layout.data)) == {
        "images": str(tmp_path), "more": "/srv/more"}  # fmt: skip
    assert read_password(layout.password_file) == password
    assert layout.secret_key_file.read_bytes() == key


def test_a_database_cut_off_half_way_is_made_again(layout: Layout) -> None:
    (layout.data / "pgdata.new").mkdir(parents=True)
    prepare(layout, run=initdb)
    assert (layout.pgdata / "PG_VERSION").exists()
    assert not (layout.data / "pgdata.new").exists()


def test_another_postgresql_s_data_is_refused(layout: Layout) -> None:
    prepare(layout, run=initdb)
    (layout.home / "pgsql" / "PG_MAJOR").write_text("17\n")
    with pytest.raises(DesktopError, match=r"PostgreSQL 16's, but .* 17"):
        prepare(layout, run=initdb)


@pytest.mark.parametrize("port", [80, 6000, 10080, 70000])
def test_ports_that_cannot_be_are_refused(layout: Layout, port: int) -> None:
    with pytest.raises(DesktopError, match="port"):
        prepare(layout, port=port, run=initdb)
    assert not native.settings_file(layout.data).exists()


def test_a_data_folder_too_long_for_a_socket_is_refused(layout: Layout, tmp_path: Path) -> None:
    with pytest.raises(DesktopError, match="too long"):
        prepare(Layout(layout.home, tmp_path / ("d" * 90)), run=initdb)


def test_settings_that_cannot_be_read_are_not_lost(layout: Layout) -> None:
    layout.data.mkdir()
    file = native.settings_file(layout.data)
    file.write_text("{broken")
    with pytest.raises(DesktopError, match="correct it by hand"):
        prepare(layout, run=initdb)
    assert file.read_text() == "{broken"


def test_the_programs_the_services_become(layout: Layout, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare(layout, port=9000, folders={"images": "/srv/images"}, run=initdb)
    monkeypatch.setattr(native, "database_answers", lambda _: True)
    monkeypatch.setenv("DISPLAY", ":0")
    ran: list[tuple[list[str], Mapping[str, str]]] = []

    def run(program: str, argv: Sequence[str], env: Mapping[str, str]) -> None:
        assert program == argv[0]
        ran.append((list(argv), env))

    native.start("database", layout, own=False, run=run)
    native.start("serve", layout, own=False, run=run)
    native.start("serve", layout, own=True, run=run)
    (database, _), (serve, env), (own, _) = ran
    assert "listen_addresses=" in database  # on no port
    assert f"unix_socket_directories={layout.data}/run" in database
    assert env["GEOREG_WEIGHTS"] == str(layout.home / "weights")
    args = build_parser().parse_args(serve[serve.index("georeg.cli") + 1 :])
    assert (args.host, args.port, args.root) == ("127.0.0.1", 9000, ["images=/srv/images"])
    assert postgres.parse_dsn(args.dsn) == ("georeg", f"{layout.data}/run", 5432, "postgres")
    assert args.own_folders is None  # a machine's service has no screen to ask on
    assert own == [*serve, "--own-folders", str(native.settings_file(layout.data))]


@pytest.fixture
def shared(layout: Layout, monkeypatch: pytest.MonkeyPatch) -> Layout:
    monkeypatch.setattr(native, "_addresses", lambda: ["192.0.2.7"])
    monkeypatch.setattr(native.socket, "getfqdn", lambda *_: "GPU1.example.test")
    monkeypatch.setattr(native.socket, "gethostname", lambda: "gpu1")
    prepare(layout, port=9000, shared=True, hosts=["Maps.example.test"], run=initdb)
    return layout


NAMES = ["maps.example.test", "gpu1.example.test", "gpu1", "192.0.2.7"]


def test_a_shared_page_has_tls_and_sign_in(shared: Layout) -> None:
    with pytest.raises(DesktopError, match="no password yet"):  # never open without one
        native.server_argv(shared, screen=True)
    set_admin_password(shared.admin_hash, "correct horse battery")
    argv = native.server_argv(shared, screen=True)
    args = build_parser().parse_args(argv[argv.index("georeg.cli") + 1 :])
    assert (args.host, args.port, args.own_folders) == ("0.0.0.0", 9000, None)  # noqa: S104
    assert args.public_host == NAMES
    assert args.admin_password_file == shared.admin_hash
    assert args.accounts_file == shared.data / "secrets" / "users.json"
    check_certificate(args.tls_cert)
    *links, mark = native.address(shared.data)
    assert links == [f"https://{n}:9000/" for n in NAMES]
    assert mark == f"fingerprint {fingerprint(args.tls_cert)}"
    # Kept by an upgrade, and given up only when asked.
    prepare(shared, run=initdb)
    assert native.page(shared.data) == native.Page(9000, True, ("maps.example.test",))
    prepare(shared, hosts=["gpu_2"], run=initdb)  # beside the first
    assert native.page(shared.data).hosts == ("maps.example.test", "gpu_2")
    prepare(shared, shared=False, run=initdb)
    argv = native.server_argv(shared, screen=False)
    assert "--tls-cert" not in argv
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert native.address(shared.data) == ["http://127.0.0.1:9000/"]


def test_the_sites_own_certificate(shared: Layout, tmp_path: Path,
                                   monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    ours, other = tmp_path / "a.pem", tmp_path / "b.pem"
    for file in (ours, other):
        own_certificate(file, ["maps.example.test"])
    mark = "-----BEGIN PRIVATE"
    cert, key = ours.read_text().split(mark)
    where = ["--home", str(shared.home), "--data", str(shared.data)]

    def give(text: str, *more: str) -> int:
        monkeypatch.setattr("sys.stdin", io.StringIO(text))
        return native.main(["certificate", *where, *more])

    assert give(cert + mark + key, "--check-only") == 0
    assert native.certificate(shared.data)[1]
    assert give(mark + key + "\n" + cert) == 0
    kept, own = native.certificate(shared.data)
    assert (kept.name, own) == ("site.pem", False)
    assert kept.stat().st_mode & 0o077 == 0
    assert not native.address(shared.data)[-1].startswith("fingerprint")
    was = kept.read_text()
    for bad in (cert, cert + mark + other.read_text().split(mark)[1], "nonsense"):
        assert give(bad) == give(bad, "--check-only") == 2
    assert kept.read_text() == was
    assert give("") == 0  # back to georeg's own
    assert native.certificate(shared.data)[1]
    monkeypatch.setattr("sys.stdin", io.StringIO("correct horse battery\n"))
    assert native.main(["password", *where]) == 0
    assert LocalAdmin(shared.admin_hash).authenticate(LOCAL_ADMIN, "correct horse battery")
    monkeypatch.setattr("sys.stdin", io.StringIO("short\n"))
    assert native.main(["password", *where]) == 2


def test_only_a_name_is_taken_as_a_name(layout: Layout) -> None:
    for bad in ("https://a", "a:8420", "a/b", "", "-a", "a b"):
        with pytest.raises(ValueError, match="not a server name"):
            native.host_name(bad)
    assert all(re.fullmatch(r"[\d.]+", a) for a in native._addresses())
    where = ["--home", str(layout.home), "--data", str(layout.data)]
    assert native.main(["prepare", *where, "--shared", "--host-name", "a b"]) == 2


def test_wait_reaches_a_shared_page_over_tls(shared: Layout) -> None:
    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def log_message(self, *args: object) -> None: ...

    cert, _ = native.certificate(shared.data)
    own_certificate(cert, ["elsewhere.example.test"])
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health) as server:
        server.socket = context.wrap_socket(server.socket, server_side=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        save_setting(native.settings_file(shared.data), "port", server.server_address[1])
        assert native.healthy(shared.data)
        cert.unlink()
        own_certificate(cert, ["elsewhere.example.test"])  # not the server's any more
        assert not native.healthy(shared.data)
        server.shutdown()


def test_the_units(layout: Layout, tmp_path: Path) -> None:
    system = native.units(Path("/opt/georeg"), Path("/var/lib/georeg"), "georeg")
    assert set(system) == {"georeg.service", "georeg-postgres.service"}
    assert "User=georeg\n" in system["georeg.service"]
    assert "WantedBy=multi-user.target" in system["georeg.service"]
    assert " serve --home /opt/georeg --data /var/lib/georeg\n" in system["georeg.service"]
    assert "KillSignal=SIGINT" in system["georeg-postgres.service"]
    assert native.main(["units", "--home", "/h", "--data", "/d", "--out", str(tmp_path)]) == 0
    own = (tmp_path / "georeg.service").read_text()
    assert "User=" not in own
    assert " serve --own " in own
    assert "WantedBy=default.target" in own


@pytest.mark.parametrize("path", ["/opt/geo reg", "/opt/%h", "opt/georeg", "/opt/$X"])
def test_a_folder_a_unit_cannot_hold_is_refused(path: str) -> None:
    with pytest.raises(DesktopError, match="full path with no spaces"):
        native.units(Path(path), Path("/d"), None)


def test_whether_the_database_answers(layout: Layout) -> None:
    folder = native.socket_folder(layout.data)
    folder.mkdir(parents=True)
    assert not native.database_answers(layout)
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(f"{folder}/.s.PGSQL.5432")
        server.listen()
        assert native.database_answers(layout)


def test_the_command_line(layout: Layout, monkeypatch: pytest.MonkeyPatch,
                          capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    where = ["--home", str(layout.home), "--data", str(layout.data)]
    monkeypatch.setattr(native, "_database", lambda *_: None)
    assert native.main(["prepare", *where, "--port", "9001", "--folder", "a=/srv/a"]) == 0
    assert capsys.readouterr().out == "9001\n"
    assert native.main(["prepare", *where, "--folder", "Not A Name=/srv"]) == 2
    started: list[tuple[str, bool]] = []
    monkeypatch.setattr(native, "start", lambda c, _, own: started.append((c, own)))
    assert native.main(["serve", *where, "--own"]) == native.main(["database", *where]) == 0
    assert started == [("serve", True), ("database", False)]


def test_wait_until_the_page_answers(layout: Layout, monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode())

        def log_message(self, *args: object) -> None: ...

    layout.data.mkdir()
    monkeypatch.setattr(native, "START_TIMEOUT_S", 0)
    where = ["wait", "--home", str(layout.home), "--data", str(layout.data)]
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Health) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        native.settings_file(layout.data).write_text(json.dumps({"port": port}))
        assert native.main(where) == 0
        server.shutdown()
    assert native.main(where) == 2
    assert "did not answer" in capsys.readouterr().err


# ------------------------------------------------------------------------- the scripts


def script(name: str, *args: str, home: Path) -> subprocess.CompletedProcess[str]:
    if os.geteuid() == 0:
        pytest.skip("as root the scripts would look at the machine's own install")
    env = {"HOME": str(home), "PATH": os.environ["PATH"]}
    bash = shutil.which("bash")
    assert bash
    return subprocess.run([bash, str(SCRIPTS / name), *args], env=env, text=True,  # noqa: S603
                          capture_output=True, check=False, stdin=subprocess.DEVNULL)  # fmt: skip


@pytest.mark.parametrize(("args", "why"), [
    (["--port", "80"], "from 7000"), (["--port", "10080"], "browsers"),
    (["--folder", "images"], "NAME=/FOLDER"), (["--home", "/opt/a b"], "plain letters"),
    (["--data", "/x/d", "--home", "/x"], "inside"),
    (["--cert", "/a"], "for --shared"), (["--shared", "--cert", "/a"], "go together"),
    (["--shared", "--host-name", "https://a"], "without https"), (["--host-name", "a"], "--shared"),
    (["--account", "me"], "as root"), (["--port"], "needs a value"), (["--no"], "unknown"),
])  # fmt: skip
def test_the_installer_refuses_a_bad_choice(tmp_path: Path, args: list[str], why: str) -> None:
    done = script("install.sh", *args, home=tmp_path)
    assert done.returncode == 2
    assert why in done.stderr
    assert not list(tmp_path.iterdir())


def ask_port(answers: str, *, taken: str = "", kept: str = "8420") -> tuple[str, str]:
    """What ``ask_port`` chooses and says, with these ports taken by other programs."""
    bash = shutil.which("bash")
    if not bash or os.name == "nt":
        pytest.skip("the Linux scripts need bash")
    code = f'''. "{SCRIPTS / "common.sh"}"
        free_port() {{ [[ " {taken} " != *" $1 "* ]]; }}
        PORT={kept}; ask_port >&2; echo "$PORT"'''
    done = subprocess.run([bash, "-euo", "pipefail", "-c", code], input=answers, text=True,  # noqa: S603
                          capture_output=True, check=False)  # fmt: skip
    return done.stdout.strip(), done.stderr


@pytest.mark.parametrize(("answers", "taken", "kept", "port"), [
    ("\n", "", "8420", "8420"),  # Enter: the usual one
    ("\n", "8420", "8420", "8520"),  # taken: the first free one
    ("2\n", "8520", "8420", "8620"),  # by its place in the list
    ("9000\n", "", "8420", "9000"),  # typed
    ("\n", "", "8421", "8421"),  # the one kept, not of the list
    ("2\n", "", "8421", "8420"),
    ("80\n10080\n9\nx\n8520\n8620\n", "8520", "8420", "8620"),  # refused until good and free
])  # fmt: skip
def test_the_installer_asks_for_a_free_port(answers: str, taken: str, kept: str,
                                            port: str) -> None:  # fmt: skip
    chosen, said = ask_port(answers, taken=taken, kept=kept)
    assert chosen == port
    for busy in taken.split():
        assert f") {busy}\n" not in said


def test_no_port_is_offered_when_all_are_taken_and_none_is_made_up() -> None:
    offered = "8420 8520 8620 8720 8820 9420 9520 9620"
    assert ask_port("\n8421\n", taken=offered)[0] == "8421"
    chosen, said = ask_port("", taken=offered)
    assert not chosen
    assert "no port was chosen" in said


def test_linux_and_windows_offer_the_same_ports() -> None:
    windows = (SCRIPTS.parent / "windows" / "georeg.nsi").read_text(encoding="utf-8")
    ports = " ".join(re.findall(r"!insertmacro OfferPort (\d+)", windows))
    assert f"OFFERED_PORTS=({ports})" in (SCRIPTS / "common.sh").read_text(encoding="utf-8")


def asked(code: str, answers: str) -> tuple[str, str]:
    """What a question of common.sh leaves in $OUT, and what it says."""
    bash = shutil.which("bash")
    if not bash or os.name == "nt":
        pytest.skip("the Linux scripts need bash")
    done = subprocess.run([bash, "-euo", "pipefail", "-c",  # noqa: S603
                           f'. "{SCRIPTS / "common.sh"}"; {code}; echo "$OUT"'],
                          input=answers, text=True, capture_output=True, check=False)  # fmt: skip
    *said, out = done.stdout.splitlines() or [""]
    return out, "\n".join(said) + done.stderr


@pytest.mark.parametrize(("kept", "answers", "shared"), [
    (0, "\n", "0"), (1, "\n", "1"), (0, "maybe\nYes\n", "1"), (1, "n\n", "0"),
])  # fmt: skip
def test_the_installer_asks_who_opens_it(kept: int, answers: str, shared: str) -> None:
    assert asked(f"SHARED={kept}; ask_shared; OUT=$SHARED", answers)[0] == shared


def test_the_installer_asks_for_the_password_twice() -> None:
    out, said = asked("ask_password; OUT=$PASSWORD",
                      "short\na good  \\password\nanother one here\n"
                      "a good  \\password\na good  \\password\n")  # fmt: skip
    assert out == "a good  \\password"
    assert "shorter than 12" in said
    assert "not the same" in said


def test_the_firewall_is_closed_only_where_the_installer_opened_it(tmp_path: Path) -> None:
    fake = tmp_path / "firewall-cmd"
    fake.write_text(f'#!/bin/sh\necho "$*" >> {tmp_path}/ran\n')
    fake.chmod(0o755)
    asked(f'PATH="{tmp_path}:$PATH"; MODE=system; firewall_open 8420; firewall_close ""; '
          "firewall_close 8420; OUT=", "")  # fmt: skip
    ran = [r for r in (tmp_path / "ran").read_text().splitlines() if "--state" not in r]
    assert ran == ["--quiet --permanent --add-port=8420/tcp", "--quiet --add-port=8420/tcp",
                   "--quiet --permanent --remove-port=8420/tcp",
                   "--quiet --remove-port=8420/tcp"]  # fmt: skip


def test_the_check_names_a_missing_folder_and_a_foreign_one(tmp_path: Path) -> None:
    data = tmp_path / "theirs"
    data.mkdir()
    (data / "file").touch()
    done = script("check.sh", "--data", str(data), "--folder", "images=/no/such", home=tmp_path)
    assert done.returncode == 2
    assert "FAIL  folder images: /no/such is not there" in done.stdout
    assert f"FAIL  {data} holds files that are not georeg's" in done.stdout


def test_the_uninstaller_removes_only_an_install(tmp_path: Path) -> None:
    precious = tmp_path / "precious"
    precious.mkdir()
    done = script("uninstall.sh", "--yes", "--purge", "--home", str(precious), home=tmp_path)
    assert done.returncode == 2
    assert "no georeg in" in done.stderr
    assert precious.exists()


@pytest.mark.parametrize("name", ["install", "check", "uninstall", "build", "check-package"])
def test_the_scripts_are_bash_and_may_run(name: str) -> None:
    path = SCRIPTS / f"{name}.sh"
    assert os.access(path, os.X_OK)
    if bash := shutil.which("bash"):
        subprocess.run([bash, "-n", str(path)], check=True)  # noqa: S603


def test_the_package_and_windows_carry_the_same_postgresql() -> None:
    def major(folder: str) -> str:
        items = manifest.load(REPO / "packaging" / folder / "downloads.toml").items
        name = next(i.filename for i in items if i.id == "postgresql")
        return name.removeprefix("embedded-postgres-binaries-linux-amd64-").split("-")[
            0 if folder == "linux" else 1].split(".")[0]  # fmt: skip

    assert major("linux") == major("windows")
