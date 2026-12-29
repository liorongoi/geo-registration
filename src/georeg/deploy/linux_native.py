"""georeg on one Linux machine, with nothing else installed (ADR 0021).

The offline package's ``install.sh`` (``packaging/linux``) unpacks georeg's own Python, its
packages, the matcher weights and PostgreSQL into one folder (``home``), and runs this
module from there:

* ``prepare`` makes the data folder: the database with a random password, the key that
  seals map-service passwords, and ``server.json`` (the ports and the storage folders).
  Done again (an upgrade, another folder), it keeps what is there;
* ``units`` writes the two systemd units, which run ``database`` and ``serve`` below;
* ``database`` and ``serve`` become PostgreSQL and the coordinator with this machine's
  workers. They read ``server.json`` at each start, so a unit never changes with a setting;
* ``wait`` waits until georeg's page answers.

Everything listens on this machine only (127.0.0.1), with no sign-in, as the per-user
Windows install does. A site that needs sign-in, or worker machines, installs the containers
(``georeg.deploy.linux``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

from georeg.connectors.vault import load_or_create_key
from georeg.deploy.desktop import DEFAULT_PORT, DesktopError, check_port
from georeg.deploy.windows import (
    DEFAULT_PG_PORT,
    PG_HOST,
    Layout,
    initdb_argv,
    new_password,
    program_env,
    serve_argv,
)
from georeg.jobs.storage import ROOT_NAME, StorageError
from georeg.own_folders import load_roots, save_roots, save_setting

#: The services, as systemd knows them.
DATABASE: Final = "georeg-postgres"
SERVER: Final = "georeg"
#: How long the coordinator waits for the database at a start, in seconds: after a power cut
#: PostgreSQL first replays its log.
DATABASE_TIMEOUT_S: Final = 300.0
#: How long georeg's page may take to answer, in seconds: the first start compiles the kernels.
START_TIMEOUT_S: Final = 600.0

Run = Callable[[Sequence[str]], None]
Exec = Callable[[str, Sequence[str], Mapping[str, str]], None]


class NativeError(Exception):
    """The set-up or a start cannot go on: what happened, and what to do."""


def settings_file(data: Path) -> Path:
    return data / "server.json"


def python(home: Path) -> Path:
    return home / "python" / "bin" / "python3.12"


def _pg(home: Path, program: str) -> Path:
    return home / "pgsql" / "bin" / program


def ports(data: Path) -> tuple[int, int]:
    """The page's port and the database's, as kept, or the usual ones."""
    file = settings_file(data)
    if not file.exists():
        return DEFAULT_PORT, DEFAULT_PG_PORT
    try:
        kept = json.loads(file.read_text(encoding="utf-8"))
        return int(kept.get("port", DEFAULT_PORT)), int(kept.get("db_port", DEFAULT_PG_PORT))
    except (ValueError, TypeError, AttributeError) as exc:
        raise NativeError(f"{file} cannot be read ({exc}): correct it by hand") from None


# -------------------------------------------------------------------------- the set-up


def _run(argv: Sequence[str]) -> None:
    done = subprocess.run(list(argv), check=False, stdin=subprocess.DEVNULL,  # noqa: S603
                          capture_output=True, text=True, errors="replace")  # fmt: skip
    if done.returncode:
        said = (done.stderr or done.stdout).strip()
        raise NativeError(f"{Path(argv[0]).name} failed ({done.returncode}): {said}")


def prepare(layout: Layout, *, port: int | None = None, db_port: int | None = None,
            folders: Mapping[str, str] | None = None, run: Run = _run) -> None:  # fmt: skip
    """Makes (or completes) the data folder, as the account the services run as."""
    data = layout.data
    data.mkdir(parents=True, exist_ok=True)
    data.chmod(0o700)
    for d in (layout.numba, layout.password_file.parent):
        d.mkdir(exist_ok=True)
    _settings(data, port, db_port, folders or {})
    if not layout.password_file.exists():
        new_password(layout.password_file)
    load_or_create_key(layout.secret_key_file)
    _database(layout, run)


def _settings(data: Path, port: int | None, db_port: int | None,
              folders: Mapping[str, str]) -> None:  # fmt: skip
    kept_port, kept_db = ports(data)
    port, db_port = port or kept_port, db_port or kept_db
    try:
        check_port(port)
    except DesktopError as exc:
        raise NativeError(str(exc)) from None
    if not 1024 <= db_port < 65536 or port == db_port:
        raise NativeError("the database's port is from 1024 to 65535 and not the page's, "
                          f"got {db_port}")  # fmt: skip
    file = settings_file(data)
    try:
        save_roots(file, load_roots(file) | dict(folders))
    except (ValueError, StorageError) as exc:
        raise NativeError(str(exc)) from None
    save_setting(file, "port", port)
    save_setting(file, "db_port", db_port)


def _database(layout: Layout, run: Run) -> None:
    version = layout.pgdata / "PG_VERSION"
    if version.exists():
        # The package's PostgreSQL opens only its own major version's folder.
        share = (layout.home / "pgsql" / "PG_MAJOR").read_text().strip()
        if (have := version.read_text().strip()) != share:
            raise NativeError(f"{layout.pgdata} is PostgreSQL {have}'s, but this package "
                              f"carries PostgreSQL {share}: move the data with "
                              f"{layout.home}/bin/georeg migrate (docs/migration.md)")  # fmt: skip
        return
    # Made beside its place and moved in whole: one cut off half way is made again.
    new = layout.pgdata.with_name("pgdata.new")
    if new.exists():
        shutil.rmtree(new)
    run(initdb_argv(str(_pg(layout.home, "initdb")), str(new), str(layout.password_file)))
    new.rename(layout.pgdata)


def folder(text: str) -> tuple[str, str]:
    """``NAME=/FOLDER`` as a storage folder."""
    name, sep, path = text.partition("=")
    if not (sep and ROOT_NAME.fullmatch(name) and path.startswith("/")):
        raise argparse.ArgumentTypeError(
            f"a folder is NAME=/FOLDER, with a lower-case name and a full path, got {text!r}"
        )
    return name, path


# ----------------------------------------------------------------------------- the units


def _plain(path: Path) -> str:
    """``path`` when a unit can hold it as it is (systemd reads quotes, ``%`` and ``$``)."""
    if not path.is_absolute() or re.search(r"[\s\"'\\%$;\x00-\x1f\x7f]", str(path)):
        raise NativeError(f"georeg's own folders need a full path with no spaces, quotes, "
                          f"%, $, ; or backslashes, got {str(path)!r}")  # fmt: skip
    return str(path)


def units(home: Path, data: Path, account: str | None) -> dict[str, str]:
    """The systemd units by file name: system services run as ``account``, or (None) the
    user's own services."""

    def unit(command: str, title: str, after: str, *service: str) -> str:
        run_as = [] if account is None else [f"User={account}", "ProtectSystem=full",
                                             "PrivateTmp=yes"]  # fmt: skip
        return "\n".join([
            "# Written by georeg's install.sh; an upgrade writes it again.",
            "[Unit]",
            f"Description={title}",
            *after.splitlines(),
            "",
            "[Service]",
            *run_as,
            "NoNewPrivileges=yes",
            f"Environment=HOME={_plain(data)}",
            f"WorkingDirectory={_plain(data)}",
            f"ExecStart={_plain(python(home))} -I -X utf8 -m georeg.deploy.linux_native "
            f"{command} --home {_plain(home)} --data {_plain(data)}",
            *service,
            "Restart=on-failure",
            "RestartSec=10",
            "",
            "[Install]",
            f"WantedBy={'default' if account is None else 'multi-user'}.target",
            "",
        ])  # fmt: skip

    return {
        # SIGINT is PostgreSQL's fast shutdown: it ends the sessions and writes all out.
        f"{DATABASE}.service": unit("database", "georeg's database", "After=network.target",
                                    "KillSignal=SIGINT", "KillMode=mixed",
                                    "TimeoutStopSec=120"),
        f"{SERVER}.service": unit(
            "serve" if account else "serve --own", "georeg (web app, queue and processing)",
            f"Wants={DATABASE}.service network-online.target\n"
            f"After={DATABASE}.service network-online.target remote-fs.target",
            "TimeoutStopSec=60"),
    }  # fmt: skip


# -------------------------------------------------------------------------- the programs


def database_argv(layout: Layout) -> list[str]:
    _, db_port = ports(layout.data)
    return [str(_pg(layout.home, "postgres")), "-D", str(layout.pgdata), "-p", str(db_port),
            "-c", f"listen_addresses={PG_HOST}", "-c", "unix_socket_directories="]  # fmt: skip


def server_argv(layout: Layout, *, screen: bool) -> list[str]:
    """The coordinator with this machine's workers. With a ``screen`` (the user's own
    service, on a desktop) the web app can add folders through the file window."""
    port, db_port = ports(layout.data)
    argv = [str(python(layout.home)), "-I", "-X", "utf8", "-m", "georeg.cli",
            *serve_argv(layout, PG_HOST, port, db_port)]  # fmt: skip
    file = settings_file(layout.data)
    for name, path in load_roots(file).items():
        argv += ["--root", f"{name}={path}"]
    return [*argv, "--own-folders", str(file)] if screen else argv


def answers(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex((PG_HOST, port)) == 0


def _until(test: Callable[[], bool], timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not test():
        if time.monotonic() >= deadline:
            raise NativeError(f"{what} did not answer in {timeout:g} s")
        time.sleep(0.5)


def healthy(port: int) -> bool:
    # Straight to this machine, whatever proxy the environment names.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://{PG_HOST}:{port}/health", timeout=3) as r:
            answer = json.load(r)
    except (OSError, ValueError):
        return False
    return isinstance(answer, dict) and answer.get("status") == "ok"


def _exec(program: str, argv: Sequence[str], env: Mapping[str, str]) -> None:
    os.execve(program, list(argv), dict(env))  # noqa: S606 (our own programs, no shell)


def start(command: str, layout: Layout, *, own: bool, run: Exec = _exec) -> None:
    """Becomes the ``database`` or the ``serve`` program, so systemd watches that itself."""
    env = os.environ | program_env(layout)
    if command == "database":
        argv = database_argv(layout)
    else:
        _until(lambda: answers(ports(layout.data)[1]), DATABASE_TIMEOUT_S, "georeg's database")
        screen = own and bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))
        argv = server_argv(layout, screen=screen)
    run(argv[0], argv, env)


# ------------------------------------------------------------------------------- the CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="georeg.deploy.linux_native",
                                     description=(__doc__ or "").split("\n\n")[0])  # fmt: skip
    sub = parser.add_subparsers(dest="command", required=True)
    where = argparse.ArgumentParser(add_help=False)
    where.add_argument("--home", type=Path, required=True, help="where georeg is installed")
    where.add_argument("--data", type=Path, required=True, help="its data folder")
    sp = sub.add_parser("prepare", parents=[where], help="make the data folder")
    sp.add_argument("--port", type=int)
    sp.add_argument("--db-port", type=int)
    sp.add_argument("--folder", type=folder, action="append", default=[], metavar="NAME=/FOLDER")
    sp = sub.add_parser("units", parents=[where], help="write the systemd units")
    sp.add_argument("--account", help="the system services' account (none: the user's own)")
    sp.add_argument("--out", type=Path, required=True)
    sub.add_parser("database", parents=[where], help="run PostgreSQL")
    sp = sub.add_parser("serve", parents=[where], help="run the coordinator and its workers")
    sp.add_argument("--own", action="store_true", help="the user's own service, not a system's")
    sp = sub.add_parser("wait", parents=[where], help="wait until georeg's page answers")
    sp.add_argument("--port", type=int, required=True)
    sp.add_argument("--timeout", type=float, default=START_TIMEOUT_S)
    args = parser.parse_args(argv)
    layout = Layout(args.home, args.data)
    try:
        if args.command == "prepare":
            prepare(layout, port=args.port, db_port=args.db_port, folders=dict(args.folder))
            print(ports(args.data)[0])
        elif args.command == "units":
            for name, text in units(args.home, args.data, args.account).items():
                (args.out / name).write_text(text, encoding="utf-8")
        elif args.command == "wait":
            _until(lambda: healthy(args.port), args.timeout, "georeg")
        else:
            start(args.command, layout, own=getattr(args, "own", False))
    except (NativeError, ValueError, OSError) as exc:
        print(f"georeg: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
