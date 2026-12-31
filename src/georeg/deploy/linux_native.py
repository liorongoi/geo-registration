"""georeg on one Linux machine, with nothing else installed (ADR 0021).

The offline package's ``install.sh`` (``packaging/linux``) unpacks georeg's own Python, its
packages, the matcher weights and PostgreSQL into one folder (``home``), and runs this
module from there:

* ``prepare`` makes the data folder: the database with a random password, the key that
  seals map-service passwords, and ``server.json`` (the page's port, the storage folders and
  who may open it). Done again (an upgrade, another folder), it keeps what is there;
* ``password`` and ``certificate`` keep, from what they read on their input, the
  administrator's password (as a hash) and the site's own TLS certificate with its key;
* ``units`` writes the two systemd units, which run ``database`` and ``serve`` below;
* ``database`` and ``serve`` become PostgreSQL and the coordinator with this machine's
  workers. They read ``server.json`` at each start, so a unit never changes with a setting;
* ``wait`` waits until georeg's page answers, and ``address`` says where people open it.

georeg's page is either on this machine only (127.0.0.1), with no sign-in, as the per-user
Windows install's is; or **shared** (ADR 0022): open to other computers, over TLS only and
with a sign-in to georeg's own accounts. PostgreSQL listens on no port at all, only on a Unix
socket in the data folder, which no other account may enter: on a port, any local account
could take its place while it is stopped and be sent the password. A site with several
machines installs the containers (``georeg.deploy.linux``).
"""

from __future__ import annotations

import argparse
import array
import json
import os
import re
import shutil
import socket
import ssl
import struct
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from georeg.connectors.vault import load_or_create_key
from georeg.coordinator.auth import set_admin_password, write_private
from georeg.deploy.certificate import check_certificate, fingerprint, own_certificate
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
#: The site's certificate chain and key, when it gave them.
SITE_CERTIFICATE: Final = "site.pem"
#: Linux's list of the machine's addresses (netdevice(7)), and the size of each entry.
_SIOCGIFCONF: Final = 0x8912
_IFREQ: Final = 40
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


@dataclass(frozen=True, slots=True)
class Page:
    """How georeg's page is served, as kept: ``shared``, open to other computers (with TLS
    and sign-in), by this machine's own names and addresses and by ``hosts``."""

    port: int = DEFAULT_PORT
    shared: bool = False
    hosts: tuple[str, ...] = ()


def page(data: Path) -> Page:
    file = settings_file(data)
    if not file.exists():
        return Page()
    try:
        kept = json.loads(file.read_text(encoding="utf-8"))
        return Page(int(kept.get("port", DEFAULT_PORT)), kept.get("shared", False) is True,
                    tuple(host_name(h) for h in kept.get("hosts", [])))  # fmt: skip
    except (ValueError, TypeError, AttributeError) as exc:
        raise DesktopError(f"{file} cannot be read ({exc}): correct it by hand") from None


def page_port(data: Path) -> int:
    """The page's port, as kept, or the usual one."""
    return page(data).port


def host_name(text: str) -> str:
    """``text`` as a host name or an IPv4 address people may open the page by."""
    if len(text) > 253 or not re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?", text):
        raise ValueError(f"not a server name: {text!r}")
    return text.lower()


def _addresses() -> list[str]:
    """This machine's IPv4 addresses, but the loopback's and the link-local ones."""
    import fcntl  # noqa: PLC0415 (not on Windows, where the tests import this module)

    room = array.array("B", bytes(_IFREQ * 256))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        answer = fcntl.ioctl(probe, _SIOCGIFCONF,
                             struct.pack("iL", len(room), room.buffer_info()[0]))  # fmt: skip
    size = struct.unpack("iL", answer)[0]
    found = [socket.inet_ntoa(room[at + 20 : at + 24]) for at in range(0, size, _IFREQ)]
    return [a for a in found if not a.startswith(("127.", "169.254."))]


def names(hosts: Iterable[str]) -> list[str]:
    """What the shared page is opened by: ``hosts``, then this machine's names and addresses."""
    own = [n.lower() for n in (socket.getfqdn(), socket.gethostname())]
    good = [n for n in own if not n.startswith("localhost") and re.fullmatch(r"[a-z0-9._-]+", n)]
    return list(dict.fromkeys([*hosts, *good, *_addresses()])) or ["localhost"]


# -------------------------------------------------------------------------- the set-up


def certificate(data: Path) -> tuple[Path, bool]:
    """The file with the page's certificate and key, and whether it is georeg's own rather
    than the site's."""
    site = data / "secrets" / SITE_CERTIFICATE
    return (site, False) if site.exists() else (data / "secrets" / "georeg.pem", True)


def keep_certificate(data: Path, pem: str, *, check_only: bool = False) -> None:
    """Keep the site's certificate chain and its key, both in ``pem``; with nothing in it,
    go back to georeg's own certificate. ``check_only`` refuses what cannot serve, and
    keeps nothing."""
    kept = data / "secrets" / SITE_CERTIFICATE
    if not pem.strip():
        if not check_only:
            kept.unlink(missing_ok=True)
        return
    blocks = [(m[1], m[0]) for m in re.finditer(
        r"-----BEGIN ([A-Z0-9 ]+)-----.*?-----END \1-----", pem, re.DOTALL)]  # fmt: skip
    chain = [text for kind, text in blocks if kind == "CERTIFICATE"]
    keys = [text for kind, text in blocks if kind.endswith("PRIVATE KEY")]
    if not chain or len(keys) != 1:
        raise DesktopError("give a certificate and its one key, as PEM files")
    text = "\n".join([*chain, *keys, ""])
    with tempfile.TemporaryDirectory() as scratch:  # closed to others
        write_private(Path(scratch) / kept.name, text)
        check_certificate(Path(scratch) / kept.name)
    if not check_only:
        write_private(kept, text)


def prepare(layout: Layout, *, port: int | None = None,
            folders: Mapping[str, str] | None = None, shared: bool | None = None,
            hosts: Sequence[str] = (), run: Run = run_program) -> None:  # fmt: skip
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
    if hosts:  # beside those given before
        both = dict.fromkeys([*page(data).hosts, *(host_name(h) for h in hosts)])
        save_setting(settings_file(data), "hosts", list(both))
    if shared is not None:
        save_setting(settings_file(data), "shared", shared)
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
    how = page(layout.data)
    argv = [str(python(layout.home)), "-I", "-X", "utf8", "-m", "georeg.cli",
            *serve_argv(layout, "0.0.0.0" if how.shared else PG_HOST,  # noqa: S104 (TLS, sign-in)
                        how.port, dsn(layout))]  # fmt: skip
    file = settings_file(layout.data)
    for name, path in load_roots(file).items():
        argv += ["--root", f"{name}={path}"]
    if how.shared:
        return argv + _shared_argv(layout, how)
    return [*argv, "--own-folders", str(file)] if screen else argv


def _shared_argv(layout: Layout, how: Page) -> list[str]:
    """TLS and sign-in, without which georeg refuses to listen beyond this machine."""
    if not layout.admin_hash.is_file():
        raise DesktopError("the administrator has no password yet: run install.sh again")
    cert, own = certificate(layout.data)
    opened_by = names(how.hosts)
    if own:
        own_certificate(cert, [*opened_by, "localhost", "127.0.0.1"])
    argv = ["--tls-cert", str(cert),
            "--admin-password-file", str(layout.admin_hash),
            "--accounts-file", str(layout.data / "secrets" / "users.json")]  # fmt: skip
    for name in opened_by:
        argv += ["--public-host", name]
    return argv


def database_answers(layout: Layout) -> bool:
    with socket.socket(socket.AF_UNIX) as probe:
        return probe.connect_ex(f"{socket_folder(layout.data)}/.s.PGSQL.{DB_PORT}") == 0


def _until(test: Callable[[], bool], timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not test():
        if time.monotonic() >= deadline:
            raise DesktopError(f"{what} did not answer in {timeout:g} s")
        time.sleep(0.5)


def healthy(data: Path) -> bool:
    how = page(data)
    # Straight to this machine, whatever proxy the environment names.
    handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
    try:
        if how.shared:  # exactly this certificate, which need not name 127.0.0.1
            context = ssl.create_default_context(cafile=str(certificate(data)[0]))
            context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
            context.check_hostname = False
            handlers.append(urllib.request.HTTPSHandler(context=context))
        opener = urllib.request.build_opener(*handlers)
        scheme = "https" if how.shared else "http"
        with opener.open(f"{scheme}://{PG_HOST}:{how.port}/health", timeout=3) as r:
            answer = json.load(r)
    except (OSError, ValueError):
        return False
    return isinstance(answer, dict) and answer.get("status") == "ok"


def address(data: Path) -> list[str]:
    """Where people open the page, best first, and what tells its certificate is ours."""
    how = page(data)
    if not how.shared:
        return [f"http://{PG_HOST}:{how.port}/"]
    lines = [f"https://{name}:{how.port}/" for name in names(how.hosts)]
    cert, own = certificate(data)
    if own:
        lines.append(f"fingerprint {fingerprint(cert)}")
    return lines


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
    sp.add_argument("--shared", action=argparse.BooleanOptionalAction,
                    help="open to other computers, with TLS and sign-in")  # fmt: skip
    sp.add_argument("--host-name", action="append", default=[], metavar="NAME",
                    help="a name people open the shared page by, besides its own")  # fmt: skip
    sub.add_parser("password", parents=[where],
                   help="keep the administrator's password, read from the input")  # fmt: skip
    sp = sub.add_parser("certificate", parents=[where],
                   help="keep the site's certificate and key (PEM), read from the input; "
                        "nothing there: use georeg's own")  # fmt: skip
    sp.add_argument("--check-only", action="store_true", help="keep nothing")
    sub.add_parser("address", parents=[where], help="where people open the page")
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
            prepare(layout, port=args.port, folders=_folders(args.folder), shared=args.shared,
                    hosts=args.host_name)  # fmt: skip
            print(page_port(args.data))
        elif args.command == "password":
            layout.admin_hash.parent.mkdir(parents=True, exist_ok=True)
            set_admin_password(layout.admin_hash, sys.stdin.readline().rstrip("\n"))
        elif args.command == "certificate":
            keep_certificate(args.data, sys.stdin.read(), check_only=args.check_only)
        elif args.command == "address":
            print("\n".join(address(args.data)))
        elif args.command == "units":
            for name, text in units(args.home, args.data, args.account).items():
                (args.out / name).write_text(text, encoding="utf-8")
        elif args.command == "wait":
            _until(lambda: healthy(args.data), START_TIMEOUT_S, "georeg")
        else:
            start(args.command, layout, own=getattr(args, "own", False))
    except (DesktopError, ValueError, OSError) as exc:
        print(f"georeg: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
