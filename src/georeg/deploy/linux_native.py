"""georeg on one Linux machine, with nothing else installed (ADR 0021).

The offline package's ``install.sh`` (``packaging/linux``) unpacks georeg's own Python, its
packages, the matcher weights and PostgreSQL into one folder (``home``), and runs this
module from there:

* ``prepare`` makes the data folder: the database with a random password, the key that
  seals map-service passwords, and ``server.json`` (the page's port and the storage folders).
  Done again (an upgrade, another folder), it keeps what is there;
* ``units`` writes the two systemd units, which run ``database`` and ``serve`` below;
* ``database`` and ``serve`` become PostgreSQL and the coordinator with this machine's
  workers. They read ``server.json`` at each start, so a unit never changes with a setting;
* ``wait`` waits until georeg's page answers.

georeg's page is on this machine only (127.0.0.1), with no sign-in, as the per-user Windows
install's is. PostgreSQL listens on no port at all, only on a Unix socket in the data folder,
which no other account may enter: on a port, any local account could take its place while it
is stopped and be sent the password. A site that needs sign-in, or worker machines, installs
the containers (``georeg.deploy.linux``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

from georeg.connectors.vault import load_or_create_key
from georeg.deploy.desktop import DEFAULT_PORT, DesktopError, check_port, run_program
from georeg.deploy.windows import (
    DB_NAME,
    DB_USER,
    PG_HOST,
    Layout,
    initdb_argv,
    new_password,
    program_env,
    serve_argv,
)
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.own_folders import load_roots, save_roots, save_setting

#: The services, as systemd knows them.
DATABASE: Final = "georeg-postgres"
SERVER: Final = "georeg"
#: The database's port: only a part of its socket's name.
DB_PORT: Final = 5432
#: The longest folder a Unix socket's name (107 characters at most) can be in.
_SOCKET_FOLDER_MAX: Final = 90
#: How long the coordinator waits for the database at a start, in seconds: after a power cut
#: PostgreSQL first replays its log.
DATABASE_TIMEOUT_S: Final = 300.0
#: How long georeg's page may take to answer, in seconds: the first start compiles the kernels.
START_TIMEOUT_S: Final = 600.0

Run = Callable[[Sequence[str]], None]
Exec = Callable[[str, Sequence[str], Mapping[str, str]], None]


def settings_file(data: Path) -> Path:
    return data / "server.json"


def python(home: Path) -> Path:
    return home / "python" / "bin" / "python3.12"


def _pg(home: Path, program: str) -> Path:
    return home / "pgsql" / "bin" / program


def socket_folder(data: Path) -> Path:
    return data / "run"


def page_port(data: Path) -> int:
    """The page's port, as kept, or the usual one."""
    file = settings_file(data)
    if not file.exists():
        return DEFAULT_PORT
    try:
        return int(json.loads(file.read_text(encoding="utf-8")).get("port", DEFAULT_PORT))
    except (ValueError, TypeError, AttributeError) as exc:
        raise DesktopError(f"{file} cannot be read ({exc}): correct it by hand") from None


# -------------------------------------------------------------------------- the set-up


def prepare(layout: Layout, *, port: int | None = None,
            folders: Mapping[str, str] | None = None, run: Run = run_program) -> None:  # fmt: skip
    """Makes (or completes) the data folder, as the account the services run as."""
    data = layout.data
    if len(str(socket_folder(data))) > _SOCKET_FOLDER_MAX:
        raise DesktopError(f"{data} is too long a path for the data folder: "
                           "give a shorter one")  # fmt: skip
    data.mkdir(parents=True, exist_ok=True)
    data.chmod(0o700)
    for d in (layout.numba, layout.password_file.parent, socket_folder(data)):
        d.mkdir(exist_ok=True)
    _settings(data, port, folders or {})
    if not layout.password_file.exists():
        new_password(layout.password_file)
    load_or_create_key(layout.secret_key_file)
    _database(layout, run)


def _settings(data: Path, port: int | None, folders: Mapping[str, str]) -> None:
    port = check_port(port or page_port(data))
    file = settings_file(data)
    try:
        save_roots(file, load_roots(file) | dict(folders))
    except (ValueError, StorageError) as exc:
        raise DesktopError(str(exc)) from None
    save_setting(file, "port", port)


def _folders(items: Sequence[str]) -> dict[str, str]:
    """``--folder``'s ``NAME=/FOLDER`` items, by the rules of the services' ``--root``."""
    try:
        roots = StorageRoots.parse(items)
    except StorageError as exc:
        raise DesktopError(str(exc)) from None
    return {name: str(roots.folder(name)) for name in roots.names}


def _database(layout: Layout, run: Run) -> None:
    version = layout.pgdata / "PG_VERSION"
    if version.exists():
        # The package's PostgreSQL opens only its own major version's folder.
        share = (layout.home / "pgsql" / "PG_MAJOR").read_text().strip()
        if (have := version.read_text().strip()) != share:
            raise DesktopError(f"{layout.pgdata} is PostgreSQL {have}'s, but this package "
                              f"carries PostgreSQL {share}: move the data with "
                              f"{layout.home}/bin/georeg migrate (docs/migration.md)")  # fmt: skip
        return
    # Made beside its place and moved in whole: one cut off half way is made again.
    new = layout.pgdata.with_name("pgdata.new")
    if new.exists():
        shutil.rmtree(new)
    run(initdb_argv(str(_pg(layout.home, "initdb")), str(new), str(layout.password_file)))
    new.rename(layout.pgdata)


# ----------------------------------------------------------------------------- the units


def _plain(path: Path) -> str:
    """``path`` when a unit can hold it as it is (systemd reads quotes, ``%`` and ``$``)."""
    if not path.is_absolute() or re.search(r"[\s\"'\\%$;\x00-\x1f\x7f]", str(path)):
        raise DesktopError(f"georeg's own folders need a full path with no spaces, quotes, "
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
            f"X-Georeg-Home={_plain(home)}",  # for the scripts: where this install is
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
    return [str(_pg(layout.home, "postgres")), "-D", str(layout.pgdata), "-p", str(DB_PORT),
            "-c", "listen_addresses=",
            "-c", f"unix_socket_directories={socket_folder(layout.data)}"]  # fmt: skip


def dsn(layout: Layout) -> str:
    return f"{DB_USER}@{socket_folder(layout.data)}:{DB_PORT}/{DB_NAME}"


def server_argv(layout: Layout, *, screen: bool) -> list[str]:
    """The coordinator with this machine's workers. With a ``screen`` (the user's own
    service, on a desktop) the web app can add folders through the file window."""
    argv = [str(python(layout.home)), "-I", "-X", "utf8", "-m", "georeg.cli",
            *serve_argv(layout, PG_HOST, page_port(layout.data), dsn(layout))]  # fmt: skip
    file = settings_file(layout.data)
    for name, path in load_roots(file).items():
        argv += ["--root", f"{name}={path}"]
    return [*argv, "--own-folders", str(file)] if screen else argv


def database_answers(layout: Layout) -> bool:
    with socket.socket(socket.AF_UNIX) as probe:
        return probe.connect_ex(f"{socket_folder(layout.data)}/.s.PGSQL.{DB_PORT}") == 0


def _until(test: Callable[[], bool], timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not test():
        if time.monotonic() >= deadline:
            raise DesktopError(f"{what} did not answer in {timeout:g} s")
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
        _until(lambda: database_answers(layout), DATABASE_TIMEOUT_S, "georeg's database")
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
    sp.add_argument("--folder", action="append", default=[], metavar="NAME=/FOLDER")
    sp = sub.add_parser("units", parents=[where], help="write the systemd units")
    sp.add_argument("--account", help="the system services' account (none: the user's own)")
    sp.add_argument("--out", type=Path, required=True)
    sub.add_parser("database", parents=[where], help="run PostgreSQL")
    sp = sub.add_parser("serve", parents=[where], help="run the coordinator and its workers")
    sp.add_argument("--own", action="store_true", help="the user's own service, not a system's")
    sub.add_parser("wait", parents=[where], help="wait until georeg's page answers")
    args = parser.parse_args(argv)
    layout = Layout(args.home, args.data)
    try:
        if args.command == "prepare":
            prepare(layout, port=args.port, folders=_folders(args.folder))
            print(page_port(args.data))
        elif args.command == "units":
            for name, text in units(args.home, args.data, args.account).items():
                (args.out / name).write_text(text, encoding="utf-8")
        elif args.command == "wait":
            _until(lambda: healthy(page_port(args.data)), START_TIMEOUT_S, "georeg")
        else:
            start(args.command, layout, own=getattr(args, "own", False))
    except (DesktopError, ValueError, OSError) as exc:
        print(f"georeg: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
