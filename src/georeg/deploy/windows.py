"""The Windows MSI's set-up step: ``georeg setup-windows`` (ADR 0007).

The MSI copies the files and registers the services itself, under the account the
installer was given (an AD service account, else Network Service), so that account's
password goes only to Windows. This step does what the MSI cannot:

* **coordinator**: makes the database's password (a random one, kept in
  ``<data>\\secrets\\db.txt``, readable by SYSTEM, Administrators and the service account
  only), initialises PostgreSQL's data folder for it if there is none yet, and writes the
  coordinator service's configuration (``georeg serve`` with its workers in the process);
  With sign-in (``ADCONFIG``, or a local administrator's password already set: see
  :data:`ADMIN_HASH`) the coordinator can sit behind the site's NGINX on another server:
  ``TRUSTEDPROXY`` names that server, the coordinator then listens on the network, and a
  firewall rule lets that server alone reach its port;
* **worker**: writes the worker service's configuration (``georeg worker``), either
  through the site's NGINX (``COORDINATOR``, with the worker token an administrator issued
  for this machine, and no database login: the way into an OpenShift site, ADR 0018), or
  against the coordinator's database, with the password file copied from the coordinator.

Each service is a WinSW wrapper the MSI puts at ``<data>\\services\\<id>.exe``, reading the
``<id>.xml`` written here beside it. An AD account is also given the right to log on as a
service (Network Service has it already). Run again, the step keeps the data folder and
the password and rewrites the configuration, so an upgrade or a change of storage roots
is the same command.
"""

from __future__ import annotations

import contextlib
import functools
import ipaddress
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape  # XML-safe: & < > " ' (writing only; nothing is parsed)
from pathlib import Path, PureWindowsPath
from typing import Any, Final, Literal

from georeg.connectors.vault import load_or_create_key
from georeg.install_check import powershell
from georeg.jobs.postgres import connect_from_dsn, read_password
from georeg.jobs.storage import ROOT_NAME
from georeg.qa.report import atomic_write

#: The services the MSI registers; their WinSW configurations are written here.
COORDINATOR: Final = "georeg-coordinator"
WORKER: Final = "georeg-worker"
POSTGRES: Final = "georeg-postgres"
#: The database role and the database the queue, settings, libraries and audit log live in.
DB_USER: Final = "georeg"
DB_NAME: Final = "postgres"
#: The coordinator's PostgreSQL listens on this machine only.
PG_HOST: Final = "127.0.0.1"
DEFAULT_PG_PORT: Final = 55433
DEFAULT_ACCOUNT: Final = r"NT AUTHORITY\NetworkService"
#: What a PEM certificate file holds.
_PEM_CERT: Final = b"-----BEGIN CERTIFICATE-----"

#: The Windows firewall rule that lets the named NGINX servers reach the coordinator.
FIREWALL_RULE: Final = "georeg coordinator (from the site's NGINX)"
#: A host name users reach the site by.
_HOST_NAME: Final = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?")

SYSTEM: Final = "S-1-5-18"
ADMINS: Final = "S-1-5-32-544"
#: Accounts Windows gives the right to log on as a service already.
_BUILT_IN: Final = ("NT AUTHORITY\\", "NT SERVICE\\", "LOCALSYSTEM")


def local_account(account: str) -> str:
    """``account`` with a local ``.\\user`` named by this computer, as Windows' account
    lookups want it."""
    if account.startswith(".\\"):
        return f"{socket.gethostname()}\\{account[2:]}"
    return account


#: Well-known accounts by SID, for icacls.
_WELL_KNOWN: Final = {"LOCALSYSTEM": "*S-1-5-18", "NT AUTHORITY\\SYSTEM": "*S-1-5-18",
                      "NT AUTHORITY\\NETWORKSERVICE": "*S-1-5-20",
                      "NT AUTHORITY\\NETWORK SERVICE": "*S-1-5-20",
                      "NT AUTHORITY\\LOCALSERVICE": "*S-1-5-19",
                      "NT AUTHORITY\\LOCAL SERVICE": "*S-1-5-19"}  # fmt: skip

Run = Callable[[Sequence[str]], None]


@dataclass(frozen=True, slots=True)
class Layout:
    """Where things are: ``home`` is the install folder (read-only to the services:
    ``python``, ``pgsql``, ``weights``); ``data`` is the site's data folder
    (``pgdata``, ``secrets``, ``services``, ``logs``), usually under ProgramData."""

    home: Path
    data: Path

    @property
    def python(self) -> Path:
        return self.home / "python" / "python.exe"

    @property
    def pgdata(self) -> Path:
        return self.data / "pgdata"

    @property
    def password_file(self) -> Path:
        return self.data / "secrets" / "db.txt"

    @property
    def secret_key_file(self) -> Path:
        """The key that seals map-service passwords in the database (made at set-up: the
        services may only read this folder)."""
        return self.data / "secrets" / "connections.key"

    @property
    def ad_config(self) -> Path:
        """The Active Directory settings the coordinator signs users in with."""
        return self.data / "secrets" / "ad.json"

    @property
    def admin_hash(self) -> Path:
        """The local administrator's password hash: ``georeg admin-password`` writes it."""
        return self.data / "secrets" / "admin.hash"

    @property
    def worker_token(self) -> Path:
        """A remote worker's token, issued for this machine by an administrator."""
        return self.data / "secrets" / "worker-token.txt"

    @property
    def ca_file(self) -> Path:
        """The site's CA certificate, for a remote worker whose trust store lacks it."""
        return self.data / "secrets" / "ca.pem"

    @property
    def cache(self) -> Path:
        """A remote worker's copies of the inputs, where it cannot see the share."""
        return self.data / "cache"

    @property
    def services(self) -> Path:
        return self.data / "services"

    @property
    def logs(self) -> Path:
        return self.data / "logs"

    @property
    def numba(self) -> Path:
        return self.data / "numba"

    @property
    def drain_file(self) -> Path:
        """The worker's ``--drain-file``: ``georeg drain`` writes it before an update, and
        the worker renames it to ``drain.done`` once its running tasks are done."""
        return self.data / "control" / "drain"


@dataclass(frozen=True, slots=True)
class Options:
    """The installer's choices. ``roots`` are ``NAME=FOLDER`` storage roots. A worker
    gives either ``coordinators`` (``https://`` addresses through the site's NGINX, with
    ``token_source``, an optional ``ca_source`` and, with no roots, ``cache_gb``) or
    ``dsn``, the coordinator's database as ``user@host:port/database``.
    Coordinator only: ``ad_config``, the Active Directory settings to copy in (sign-in);
    ``public_hosts``, the names users reach the site by; ``proxies``, the addresses or
    networks of the NGINX servers in front of it."""

    role: str = "coordinator"
    account: str = DEFAULT_ACCOUNT
    port: int = 8000
    pg_port: int = DEFAULT_PG_PORT
    roots: tuple[str, ...] = ()
    dsn: str = ""
    basemap: bool = True
    #: Worker only: where the coordinator's password file was copied (an admin-only place);
    #: it is copied into the closed secrets folder. None: it is there already.
    password_source: Path | None = None
    ad_config: Path | None = None
    public_hosts: tuple[str, ...] = ()
    proxies: tuple[str, ...] = ()
    coordinators: tuple[str, ...] = ()
    #: Remote worker only: where the token file and the site's CA were copied (an
    #: admin-only place); copied into the closed secrets folder. None: already there.
    token_source: Path | None = None
    #: FORGET (CAFILE=none): drop the CA copied before, for the machine's trust store.
    ca_source: Path | Literal["none"] | None = None
    cache_gb: float | None = None
    #: AVEXCLUSIONS: add (True) or remove (False) the Defender exclusions; None: leave them.
    defender: bool | None = None

    def __post_init__(self) -> None:
        if self.role not in {"coordinator", "worker"}:
            raise ValueError(f"role must be coordinator or worker, got {self.role!r}")
        self._check_worker()
        names = [r.partition("=")[0] for r in self.roots]
        for r in self.roots:  # the service's own rules (StorageRoots), for Windows folders
            name, sep, folder = r.partition("=")
            if not (sep and ROOT_NAME.fullmatch(name) and PureWindowsPath(folder).is_absolute()):
                raise ValueError(f"a storage root is name=folder, with a lower-case name and "
                                 f"an absolute folder, got {r!r}")  # fmt: skip
            if names.count(name) > 1:
                raise ValueError(f"root {name} given twice")
        if not (0 < self.port < 65536 and 0 < self.pg_port < 65536):
            raise ValueError("ports must be between 1 and 65535")
        for host in self.public_hosts:
            if not _HOST_NAME.fullmatch(host):
                raise ValueError(f"a public host is a host name, got {host!r}")
        for proxy in self.proxies:
            try:
                ipaddress.ip_network(proxy, strict=False)
            except ValueError:
                raise ValueError(f"a trusted proxy is an address or a network such as "
                                 f"10.0.0.0/24, got {proxy!r}") from None  # fmt: skip

    def _check_worker(self) -> None:
        """A worker's way to the queue: the coordinator's database or its address."""
        if self.role != "worker":
            if self.coordinators:
                raise ValueError("COORDINATOR is for a worker")
        elif bool(self.dsn) == bool(self.coordinators):
            raise ValueError("a worker needs COORDINATOR (through the site's NGINX) or "
                             "DSN (the coordinator's database), one of them")  # fmt: skip
        elif self.dsn:
            connect_from_dsn(self.dsn)  # checks its form; connects to nothing
        else:
            from georeg.jobs.remote import coordinator_target  # noqa: PLC0415 (gRPC)

            for url in self.coordinators:
                coordinator_target(url)
        if (self.cache_gb is not None) != bool(self.coordinators and not self.roots):
            raise ValueError("CACHEGB is for a worker that reaches a COORDINATOR and sees no "
                             "share (no ROOTS), and such a worker needs it")  # fmt: skip
        if self.cache_gb is not None and not 2**-10 <= self.cache_gb < 1e6:
            raise ValueError(f"CACHEGB is a size in GB, 1 MB at least, got {self.cache_gb}")


#: The installer's word for "clear the choice the last install made".
FORGET: Final = "none"


def one(text: str) -> str:
    """One installer value, "" for ``none`` (see :func:`listed`)."""
    value = text.strip()
    return "" if value.lower() == FORGET else value


def listed(text: str) -> tuple[str, ...]:
    """The installer's ``;``-separated items; ``none`` clears a choice the last install
    made (the MSI keeps a property's last value when it is given none)."""
    if text.strip(" ;").lower() == FORGET:
        return ()
    return tuple(r.strip() for r in text.split(";") if r.strip())


Foreign = Callable[[list[Path], str], list[Path]]


def setup(layout: Layout, options: Options, run: Run | None = None,
          grant: Callable[[str], None] | None = None,
          foreign: Foreign | None = None) -> list[Path]:  # fmt: skip
    """Prepares this machine for the services the MSI registers; returns the files
    written. ``run`` runs a command (``subprocess.run(check=True)`` by default); ``grant``
    gives an account the right to log on as a service (the Windows LSA by default);
    ``foreign`` picks, from the paths given, those owned by anyone but SYSTEM,
    Administrators and the account (read from Windows by default)."""
    run = run or _run
    account = local_account(options.account)
    # Any user may create folders in ProgramData, so a data folder this step has not
    # closed before could hold a planted database, password, cache or configuration:
    # every file in it is checked, and every right below it reset. Once closed (the
    # marker, in a folder only administrators may write to), only the top is checked.
    marker = layout.data / ".closed"
    deep = not marker.exists()
    if layout.data.exists():
        paths = _walk(layout.data) if deep else [layout.data, marker]
        if odd := (foreign or foreign_owned)(paths, account):
            shown = ", ".join(str(p) for p in odd[:5])
            raise ValueError(f"{layout.data} holds files owned by other users ({shown}); "
                             "check and remove them, then install again")  # fmt: skip
    if not account.upper().startswith(_BUILT_IN):
        (grant or grant_service_logon)(account)
    layout.data.mkdir(parents=True, exist_ok=True)
    if deep:
        run(["icacls", str(layout.data), "/setowner", f"*{ADMINS}", "/T", "/C", "/Q"])
        run(["icacls", str(layout.data), "/reset", "/T", "/C", "/Q"])
    _restrict(layout.data, account, run, write=False)
    marker.touch()
    for d in (layout.logs, layout.numba):
        d.mkdir(exist_ok=True)
        _restrict(d, account, run, write=True)
    layout.password_file.parent.mkdir(exist_ok=True)
    _restrict(layout.password_file.parent, account, run, write=False)
    if options.role == "coordinator":
        if not layout.password_file.exists():
            new_password(layout.password_file)
        layout.pgdata.mkdir(exist_ok=True)
        _restrict(layout.pgdata, account, run, write=True)
        if not (layout.pgdata / "PG_VERSION").exists():
            run(initdb_argv(str(layout.home / "pgsql" / "bin" / "initdb.exe"),
                            str(layout.pgdata), str(layout.password_file)))  # fmt: skip
        load_or_create_key(layout.secret_key_file)
        sign_in = _sign_in(layout, options)
        host = "0.0.0.0" if options.proxies else "127.0.0.1"  # noqa: S104 (behind NGINX)
        argv = serve_argv(layout, host, options.port, options.pg_port)
        argv += [*([] if options.basemap else ["--no-basemap"]), *sign_in]
        _firewall(options, run)
        service, depends = COORDINATOR, POSTGRES
    else:
        argv = (_remote_worker(layout, options, account, run) if options.coordinators
                else _database_worker(layout, options))  # fmt: skip
        layout.drain_file.parent.mkdir(exist_ok=True)  # the account answers drains there
        _restrict(layout.drain_file.parent, account, run, write=True)
        argv += ["--drain-file", str(layout.drain_file)]
        service, depends = WORKER, None
    for r in options.roots:
        argv += ["--root", r]
    layout.services.mkdir(exist_ok=True)  # the MSI's, with its WinSW copies
    xml = layout.services / f"{service}.xml"
    text = service_xml(layout, service, argv, depends)
    atomic_write(xml, lambda p: p.write_text(text, encoding="utf-8"))
    if options.defender is not None:
        defender_or_warn(layout, options.role, add=options.defender, run=run)
    return [xml]


def check_argv(layout: Layout, options: Options) -> list[str]:
    """The service's command line as the install checks (``georeg check``) test it before
    :func:`setup` copies anything in: the token, the CA and the AD settings read from where
    they were given, or else from the last install's copies."""

    # A kept copy counts only in a data folder an install closed: before that, any user
    # could have planted one (setup checks the folder's owners after the checks).
    closed = (layout.data / ".closed").exists()

    def given_or_kept(given: Path | None, kept: Path, flag: str) -> list[str]:
        path = given or (kept if closed and kept.exists() else None)
        return [] if path is None else [flag, str(path)]

    if options.role == "coordinator":
        argv = ["serve", "--workers", "auto",
                *given_or_kept(options.ad_config, layout.ad_config, "--ad-config")]  # fmt: skip
    elif options.dsn:
        argv = ["worker", "--dsn", options.dsn]
    else:
        argv = ["worker"]
        for url in options.coordinators:
            argv += ["--coordinator", url]
        argv += ["--token-file", str(options.token_source or layout.worker_token)]
        if options.ca_source != FORGET:
            argv += given_or_kept(options.ca_source, layout.ca_file, "--ca-file")
    for r in options.roots:
        argv += ["--root", r]
    return argv


def _database_worker(layout: Layout, options: Options) -> list[str]:
    """A worker against the coordinator's database, with its password file copied into
    the closed secrets folder and checked."""
    if options.password_source:
        shutil.copyfile(options.password_source, layout.password_file)
    if not layout.password_file.exists():
        raise ValueError(f"give the coordinator's {layout.password_file.name} "
                         "(DBPASSWORDFILE)")  # fmt: skip
    read_password(layout.password_file)
    return ["worker", "--dsn", options.dsn, "--password-file", str(layout.password_file)]


def _remote_worker(layout: Layout, options: Options, account: str, run: Run) -> list[str]:
    """A worker through the site's NGINX: its token (and the site's CA) copied into the
    closed secrets folder and checked, and with no share, a cache of its own."""
    from georeg.jobs.remote import read_token  # noqa: PLC0415 (gRPC)

    if options.token_source:  # checked, and written again as plain UTF-8
        token = read_token(options.token_source)
        atomic_write(layout.worker_token, lambda p: p.write_text(token + "\n", encoding="utf-8"))
    elif layout.worker_token.exists():  # an earlier install's
        read_token(layout.worker_token)
    else:
        raise ValueError("give the worker token an administrator issued for this machine "
                         "(WORKERTOKENFILE)")  # fmt: skip
    if options.ca_source == FORGET:
        layout.ca_file.unlink(missing_ok=True)
    elif options.ca_source:
        pem = options.ca_source.read_bytes()
        if _PEM_CERT not in pem:
            raise ValueError(f"{options.ca_source} holds no PEM certificate "
                             f"({_PEM_CERT.decode()}): give the site's CA as a PEM file "
                             "(CAFILE)")  # fmt: skip
        atomic_write(layout.ca_file, lambda p: p.write_bytes(pem))
    argv = ["worker"]
    for url in options.coordinators:
        argv += ["--coordinator", url]
    argv += ["--token-file", str(layout.worker_token)]
    if layout.ca_file.exists():
        argv += ["--ca-file", str(layout.ca_file)]
    if options.cache_gb is not None:
        layout.cache.mkdir(exist_ok=True)
        _restrict(layout.cache, account, run, write=True)
        argv += ["--cache", str(layout.cache), "--cache-gb", str(options.cache_gb)]
    return argv


def _sign_in(layout: Layout, options: Options) -> list[str]:
    """The coordinator's sign-in arguments: the AD settings copied into the secrets folder
    (and checked), the local administrator's hash where it may be set, the public names
    and the trusted proxies. None without AD settings or an administrator's password."""
    if options.ad_config is not None:
        from georeg.coordinator.ldap import LdapSettings  # noqa: PLC0415 (sign-in only)

        LdapSettings.read(options.ad_config)  # its form, before it replaces a good copy
        given = options.ad_config
        atomic_write(layout.ad_config, lambda p: shutil.copyfile(given, p))
    ad = layout.ad_config.exists()
    if not (ad or layout.admin_hash.exists()):
        if options.proxies or options.public_hosts:
            raise ValueError("TRUSTEDPROXY and PUBLICHOST need sign-in: give ADCONFIG, or "
                             f"set the local administrator's password first "
                             f"(georeg admin-password \"{layout.admin_hash}\")")  # fmt: skip
        return []
    argv = ["--admin-password-file", str(layout.admin_hash)]
    if ad:
        argv += ["--ad-config", str(layout.ad_config)]
    for host in options.public_hosts:
        argv += ["--public-host", host]
    for proxy in options.proxies:
        argv += ["--trusted-proxy", proxy]
    return argv


def _firewall(options: Options, run: Run) -> None:
    """Let the named NGINX servers alone reach the coordinator's port; with none, no rule
    (the coordinator then listens on this machine only)."""
    with contextlib.suppress(subprocess.CalledProcessError):  # none yet
        run(["netsh", "advfirewall", "firewall", "delete", "rule", f"name={FIREWALL_RULE}"])
    if options.proxies:
        run(["netsh", "advfirewall", "firewall", "add", "rule", f"name={FIREWALL_RULE}",
             "dir=in", "action=allow", "protocol=TCP", f"localport={options.port}",
             f"remoteip={','.join(options.proxies)}"])  # fmt: skip


def defender_exclusions(layout: Layout, role: str | None) -> tuple[list[Path], list[Path]]:
    """The folders and processes the Windows operations guide recommends excluding from
    on-access scanning for ``role`` (None: both, to remove whatever was added): the data
    folders and, on a coordinator, the database process. The shares are the site's to
    decide (inputs arrive from outside: keep scanning them)."""
    folders, processes = [layout.numba], []
    if role != "worker":
        folders.append(layout.pgdata)
        processes.append(layout.home / "pgsql" / "bin" / "postgres.exe")
    if role != "coordinator":
        folders.append(layout.cache)
    return folders, processes


def defender(layout: Layout, role: str | None, *, add: bool, run: Run | None = None) -> None:
    """Adds (or removes) :func:`defender_exclusions` to Microsoft Defender's own settings
    on this machine, through PowerShell's Add-MpPreference (Remove-MpPreference). The
    site's policy (Group Policy, Intune) still wins; with no Defender the command fails."""
    folders, processes = defender_exclusions(layout, role)
    verb = "Add-MpPreference" if add else "Remove-MpPreference"
    command = f"{verb} -ExclusionPath {_ps_list(folders)}"
    if processes:
        command += f" -ExclusionProcess {_ps_list(processes)}"
    (run or _run)([powershell(), "-NoProfile", "-NonInteractive", "-Command", command])


#: The characters PowerShell reads as a single quote (doubled inside a quoted string).
_PS_QUOTES: Final = re.compile("['\u2018\u2019\u201a\u201b]")


def defender_or_warn(layout: Layout, role: str | None, *, add: bool,
                     run: Run | None = None) -> bool:  # fmt: skip
    """:func:`defender`; a failure (no Defender, or the site's policy forbids it) is a
    warning in the MSI's log: the site's antivirus is the site's to manage."""
    done = "added" if add else "removed"
    try:
        defender(layout, role, add=add, run=run)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"warning: the Defender exclusions were not {done} ({exc}); see the Windows "
              "operations guide", file=sys.stderr)  # fmt: skip
        return False
    print(f"Defender exclusions {done}")
    return True


def _ps_list(paths: list[Path]) -> str:
    """``paths`` as a PowerShell list of verbatim strings."""
    return ",".join("'" + _PS_QUOTES.sub(lambda m: m[0] * 2, str(p)) + "'" for p in paths)


def _walk(folder: Path) -> list[Path]:
    """``folder`` and everything under it."""
    return [folder] + [Path(d) / n for d, dirs, files in os.walk(folder) for n in dirs + files]


def initdb_argv(initdb: str, folder: str, password_file: str) -> list[str]:
    """The command that makes a coordinator's database in ``folder``."""
    return [initdb, "-D", folder, "-U", DB_USER, "--auth=scram-sha-256",
            f"--pwfile={password_file}", "-E", "UTF8", "--locale=C"]  # fmt: skip


def local_dsn(pg_port: int) -> str:
    """This machine's own database, as ``--dsn`` names it."""
    return f"{DB_USER}@{PG_HOST}:{pg_port}/{DB_NAME}"


def serve_argv(layout: Layout, host: str, port: int, pg_port: int) -> list[str]:
    """``georeg``'s arguments for a coordinator with this machine's database and workers."""
    return ["serve", "--host", host, "--port", str(port), "--workers", "auto",
            "--secret-key-file", str(layout.secret_key_file), "--dsn", local_dsn(pg_port),
            "--password-file", str(layout.password_file)]  # fmt: skip


def program_env(layout: Layout) -> dict[str, str]:
    """What georeg's programs find in their environment: the weights and the compiled
    kernels' cache."""
    return {"GEOREG_WEIGHTS": str(layout.home / "weights"),
            "NUMBA_CACHE_DIR": str(layout.numba)}  # fmt: skip


def service_xml(layout: Layout, service: str, argv: Sequence[str], depends: str | None) -> str:
    """The WinSW configuration of one service: ``python -m georeg.cli`` with ``argv``,
    restarted after a failure, its output kept in rolled log files of JSON lines. The account is not
    here: the MSI sets it on the service."""
    title = service.replace("-", " ")
    args = subprocess.list2cmdline(["-I", "-m", "georeg.cli", *argv])
    env = "".join(f'  <env name="{name}" value="{escape(value)}"/>\n'
                  for name, value in program_env(layout).items())  # fmt: skip
    dep = f"  <depend>{escape(depends)}</depend>\n" if depends else ""
    return (
        "<service>\n"
        f"  <id>{escape(service)}</id>\n"
        f"  <name>{escape(title)}</name>\n"
        f"  <description>The {escape(title)} service</description>\n"
        f"  <executable>{escape(str(layout.python))}</executable>\n"
        f"  <arguments>{escape(args)}</arguments>\n"
        f"  <workingdirectory>{escape(str(layout.data))}</workingdirectory>\n"
        f"{env}"
        # One JSON object a line, naming each task's job and image, for Alloy (ADR 0017).
        '  <env name="GEOREG_LOG_FORMAT" value="json"/>\n'
        # Warnings and errors to the Event Log too, under the source the MSI registers.
        '  <env name="GEOREG_EVENT_LOG" value="georeg"/>\n'
        f"{dep}"
        "  <stoptimeout>60 sec</stoptimeout>\n"
        '  <onfailure action="restart" delay="10 sec"/>\n'
        '  <onfailure action="restart" delay="60 sec"/>\n'
        f"  <logpath>{escape(str(layout.logs))}</logpath>\n"
        '  <log mode="roll-by-size"><sizeThreshold>10240</sizeThreshold>'
        "<keepFiles>10</keepFiles></log>\n"
        "</service>\n"
    )


def new_password(path: Path) -> None:
    """A new random database password in ``path`` (created, never overwritten)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(secrets.token_urlsafe(32) + "\n")


def _restrict(folder: Path, account: str, run: Run, *, write: bool) -> None:
    """Only SYSTEM, Administrators and ``account`` may open ``folder`` (and what is in
    it); ``account`` may change it only if ``write``."""
    right = "(OI)(CI)M" if write else "(OI)(CI)RX"
    who = _WELL_KNOWN.get(account.upper(), account)  # names differ by Windows language
    run(["icacls", str(folder), "/inheritance:r",
         "/grant:r", f"*{SYSTEM}:(OI)(CI)F", "/grant:r", f"*{ADMINS}:(OI)(CI)F",
         "/grant:r", f"{who}:{right}"])  # fmt: skip


def _run(argv: Sequence[str]) -> None:
    subprocess.run(list(argv), check=True, stdout=subprocess.DEVNULL)  # noqa: S603 (no shell)


@functools.cache
def _advapi() -> Any:  # pragma: no cover (Windows only)
    import ctypes  # noqa: PLC0415

    return ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]


def _local_free(p: object) -> None:  # pragma: no cover (Windows only)
    import ctypes  # noqa: PLC0415

    ctypes.windll.kernel32.LocalFree(p)  # type: ignore[attr-defined,unused-ignore]


def _account_sid(account: str) -> bytes:  # pragma: no cover (Windows only; CI installs it)
    """``account``'s SID, as Windows stores it."""
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    advapi = _advapi()
    sid = ctypes.create_string_buffer(68)
    sid_size, domain_size = wintypes.DWORD(68), wintypes.DWORD(256)
    domain, use = ctypes.create_unicode_buffer(256), wintypes.DWORD()
    if not advapi.LookupAccountNameW(None, account, sid, ctypes.byref(sid_size), domain,
                                     ctypes.byref(domain_size), ctypes.byref(use)):  # fmt: skip
        error = ctypes.get_last_error()  # type: ignore[attr-defined,unused-ignore]
        raise OSError(f"no account {account!r} (error {error})")
    return sid.raw[: sid_size.value]


def _sid_text(sid: object) -> str:  # pragma: no cover (Windows only)
    import ctypes  # noqa: PLC0415

    advapi = _advapi()
    text = ctypes.c_wchar_p()
    if not advapi.ConvertSidToStringSidW(sid, ctypes.byref(text)):
        raise OSError("cannot read a SID")
    try:
        return str(text.value)
    finally:
        _local_free(text)


def foreign_owned(paths: list[Path], account: str) -> list[Path]:  # pragma: no cover (Windows)
    """Those of ``paths`` owned by anyone but SYSTEM, Administrators and ``account``."""
    import ctypes  # noqa: PLC0415

    if os.name != "nt":
        raise OSError("reading file owners needs Windows")
    advapi = _advapi()
    known = _WELL_KNOWN.get(account.upper())
    own = known[1:] if known else _sid_text(ctypes.create_string_buffer(_account_sid(account)))
    allowed = {SYSTEM, ADMINS, own}
    owner_info, se_file_object = 1, 1
    found = []
    for path in paths:
        owner, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
        status = advapi.GetNamedSecurityInfoW(str(path), se_file_object, owner_info,
                                              ctypes.byref(owner), None, None, None,
                                              ctypes.byref(descriptor))  # fmt: skip
        if status:
            raise OSError(f"cannot read the owner of {path} (error {status})")
        try:
            if _sid_text(owner) not in allowed:
                found.append(path)
        finally:
            _local_free(descriptor)
    return found


def grant_service_logon(account: str) -> None:  # pragma: no cover (Windows only; CI installs it)
    """Gives ``account`` (``DOMAIN\\user``) the right to log on as a service
    (SeServiceLogonRight), through the LSA: no password is needed or seen."""
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    if os.name != "nt":
        raise OSError("granting a service logon right needs Windows")
    advapi = _advapi()

    class LsaString(ctypes.Structure):
        _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                    ("Buffer", wintypes.LPWSTR)]  # fmt: skip

    class LsaAttributes(ctypes.Structure):
        _fields_ = [("Length", wintypes.ULONG), ("RootDirectory", wintypes.HANDLE),
                    ("ObjectName", ctypes.c_void_p), ("Attributes", wintypes.ULONG),
                    ("SecurityDescriptor", ctypes.c_void_p),
                    ("SecurityQualityOfService", ctypes.c_void_p)]  # fmt: skip

    sid = ctypes.create_string_buffer(_account_sid(account))
    policy = wintypes.HANDLE()
    attrs = LsaAttributes()
    attrs.Length = ctypes.sizeof(LsaAttributes)
    policy_create_account, policy_lookup_names = 0x10, 0x800
    status = advapi.LsaOpenPolicy(None, ctypes.byref(attrs),
                                  policy_create_account | policy_lookup_names,
                                  ctypes.byref(policy))  # fmt: skip
    if status:
        raise OSError(f"cannot open the local security policy (status {status:#x})")
    try:
        name = "SeServiceLogonRight"
        right = LsaString(len(name) * 2, (len(name) + 1) * 2, name)
        status = advapi.LsaAddAccountRights(policy, sid, ctypes.byref(right), 1)
        if status:
            raise OSError(f"cannot let {account} log on as a service (status {status:#x})")
    finally:
        advapi.LsaClose(policy)
