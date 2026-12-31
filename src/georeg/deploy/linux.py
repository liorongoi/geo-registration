"""The Linux package's set-up: georeg's containers as Podman Quadlet services (NFR-OPS-012).

A Linux site runs the two images the air-gapped bundle carries (``georeg-coordinator``,
``georeg-worker``) under rootless Podman, as a site service account (``georeg``, say):
each is a systemd user service from a Quadlet unit in ``~/.config/containers/systemd``,
started at boot (lingering). No step needs root, and it refuses to run as root. The
containers' user (1001) is that account (``--userns keep-id``), so the secrets, the cache
and the shares are simply the account's own, and no host UID 1001 plays any part.

This step asks the machine's role (coordinator, worker, or both), the questions that role
needs, then:

1. copies the secrets it was given (the database password, the AD settings and their CA,
   a worker's token and the site's CA) into a staging folder, with the coordinator's
   map-service key kept, or made once;
2. runs the install checks (``georeg check``) in the service's own image, with the
   service's own mounts, devices and arguments, so they test what the service will use;
3. only when they pass (or ``--checks warn``): puts the secrets in place, writes the unit,
   turns lingering on, reloads systemd and (re)starts the service. A failed check changes
   nothing.

It needs only the host's ``python3`` (3.9 or later) and Podman (4.5 or later), so the
bundle carries this file as ``georeg-setup-linux.py``: ``python3
georeg-setup-linux.py``, as the service account, asks its questions,
``--help`` lists them as flags. Run again, it keeps the secrets it is not given and
rewrites the units, so an upgrade (a new ``--version``) is the same command.

The coordinator runs on the host's network: users and remote workers reach it through the
site's NGINX (``--trusted-proxy``), and it sees their addresses as NGINX sends them. Its
database is the site's PostgreSQL or Patroni cluster (``deploy/linux/patroni``).
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Final
from urllib.parse import urlsplit

# Stdlib only, and nothing from georeg: the host has python3 and Podman, not georeg. The
# rules below repeat the services' own (georeg.jobs.storage.ROOT_NAME, the coordinator's
# address, a database's form, a secret file's first line, the PCI GPU count);
# tests/unit/test_deploy_linux.py holds them equal.

#: A storage root's name (georeg.jobs.storage.ROOT_NAME).
ROOT_NAME: Final = re.compile(r"[a-z][a-z0-9_-]{0,31}")
#: A host name users reach the site by.
_HOST_NAME: Final = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?")
_PEM_CERT: Final = b"-----BEGIN CERTIFICATE-----"
#: The images' user, USER 1001:0 (packaging/container/Containerfile), mapped to the
#: service account and its group: the containers read and write what the account does.
USERNS: Final = "keep-id:uid=1001,gid=0"
#: The secrets: the service account's alone.
SECRET_MODE: Final = 0o600
SECRETS_MODE: Final = 0o700

COORDINATOR: Final = "georeg-coordinator"
WORKER: Final = "georeg-worker"
ROLES: Final = ("coordinator", "worker", "both")
GPU_CHOICES: Final = ("auto", "gpu", "cpu")
#: Where the secrets are inside the containers, and where shares and the cache are.
IN_SECRETS: Final = PurePosixPath("/run/georeg/secrets")
IN_SHARES: Final = PurePosixPath("/mnt/georeg")
IN_CACHE: Final = PurePosixPath("/var/lib/georeg/cache")
#: CDI specifications the NVIDIA container toolkit writes (nvidia-ctk cdi generate).
CDI_SPECS: Final = (Path("/etc/cdi/nvidia.yaml"), Path("/var/run/cdi/nvidia.yaml"))
GPU_DEVICE: Final = "nvidia.com/gpu=all"
#: The secrets' file names, in ~/.config/georeg/secrets and IN_SECRETS alike.
DB_PASSWORD: Final = "db-password"  # noqa: S105 (a file's name)
SECRET_KEY: Final = "connections.key"  # noqa: S105 (a file's name)
AD_CONFIG: Final = "ad.json"
AD_CA: Final = "ad-ca.pem"
ADMIN_HASH: Final = "admin.hash"
WORKER_TOKEN: Final = "worker-token"  # noqa: S105 (a file's name)
SITE_CA: Final = "ca.pem"


@dataclass(frozen=True)  # no slots: RHEL 9's python3 is 3.9
class Layout:
    """Where things go, in the service account's home: ``etc`` (the secrets, the check's
    outcome), ``units`` (where rootless Quadlet reads them), ``cache``."""

    etc: Path
    units: Path
    cache: Path

    @classmethod
    def home(cls, home: Path | None = None) -> Layout:
        home = Path.home() if home is None else home
        return cls(home / ".config" / "georeg", home / ".config" / "containers" / "systemd",
                   home / ".local" / "share" / "georeg" / "cache")  # fmt: skip

    @property
    def secrets(self) -> Path:
        return self.etc / "secrets"

    @property
    def old_secrets(self) -> Path:
        """The secrets being replaced, while the new ones are moved in."""
        return self.etc / ".secrets-old"

    @property
    def check_report(self) -> Path:
        return self.etc / "install-check.txt"


@dataclass(frozen=True)  # no slots: RHEL 9's python3 is 3.9
class Options:
    """The installer's answers. ``roots`` are ``(name, host folder)``. A coordinator (or
    ``both``) gives ``dsn`` and ``password_source`` (its database), ``proxies`` (the site's
    NGINX servers) and sign-in: ``ad_config``, or a local administrator's password set
    before. A worker gives ``coordinators`` with ``token_source`` (and ``ca_source``), or
    ``dsn`` with ``password_source``; with no roots, ``cache_gb``. ``image_registry`` and
    ``version`` name the images, as the Helm chart's ``image.registry`` and ``image.tag``."""

    role: str
    image_registry: str
    version: str
    roots: tuple[tuple[str, str], ...] = ()
    dsn: str = ""
    password_source: Path | None = None
    ad_config: Path | None = None
    public_hosts: tuple[str, ...] = ()
    proxies: tuple[str, ...] = ()
    port: int = 8000
    worker_port: int = 50051
    coordinators: tuple[str, ...] = ()
    token_source: Path | None = None
    ca_source: Path | None = None
    cache_gb: float | None = None
    gpu: str = "auto"
    #: Coordinator: set the local administrator's password (asked in its image) first.
    set_admin_password: bool = False
    #: The worker's name in the queue, and the name its token was issued for.
    name: str = field(default_factory=socket.gethostname)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"the role is coordinator, worker or both, got {self.role!r}")
        if self.gpu not in GPU_CHOICES:
            raise ValueError(f"--gpu is auto, gpu or cpu, got {self.gpu!r}")
        if not re.fullmatch(r"[A-Za-z0-9.:_/-]+", self.image_registry.strip("/")):
            raise ValueError(f"the image registry is host[:port]/path, got {self.image_registry!r}")
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", self.version):
            raise ValueError(f"the version is an image tag, got {self.version!r}")
        self._check_roots()
        if self.dsn:
            parse_dsn(self.dsn)
        if self.dsn and self.password_source is None:
            raise ValueError("--dsn needs --password-file: the database user's password")
        for port in (self.port, self.worker_port):
            if not 1024 <= port < 65536:  # rootless: no privileged ports
                raise ValueError("ports must be between 1024 and 65535")
        if self.role == "worker":
            self._check_worker()
        else:
            self._check_coordinator()

    def _check_roots(self) -> None:
        names = [n for n, _ in self.roots]
        for name, folder in self.roots:
            if not ROOT_NAME.fullmatch(name) or not folder.startswith("/"):
                raise ValueError(f"a storage root is name=/folder, with a lower-case name "
                                 f"and an absolute folder, got {name}={folder}")  # fmt: skip
            if names.count(name) > 1:
                raise ValueError(f"root {name} given twice")
            _plain(folder, "a storage root's folder")

    def _check_coordinator(self) -> None:
        if self.coordinators:
            raise ValueError("--coordinator is for a worker")
        if not self.dsn:
            raise ValueError("a coordinator needs --dsn: the site's PostgreSQL (or Patroni's "
                             "HAProxy) as user@host:port/database")  # fmt: skip
        if not self.proxies:
            raise ValueError("a coordinator needs --trusted-proxy: the site's NGINX "
                             "servers, the only way users and workers reach it")  # fmt: skip
        for proxy in self.proxies:
            try:
                ipaddress.ip_network(proxy, strict=False)
            except ValueError:
                raise ValueError(f"a trusted proxy is an address or a network such as "
                                 f"10.0.0.0/24, got {proxy!r}") from None  # fmt: skip
        for host in self.public_hosts:
            if not _HOST_NAME.fullmatch(host):
                raise ValueError(f"a public host is a host name, got {host!r}")
        if self.cache_gb is not None:
            raise ValueError("--cache-gb is for a worker that sees no share")

    def _check_worker(self) -> None:
        _plain(self.name, "the worker's name")
        if bool(self.dsn) == bool(self.coordinators):
            raise ValueError("a worker needs --coordinator (through the site's NGINX) or "
                             "--dsn (the coordinator's database), one of them")  # fmt: skip
        for url in self.coordinators:
            coordinator_url(url)
        if self.coordinators and self.token_source is None:
            raise ValueError("--coordinator needs --token-file: the worker token an "
                             "administrator issued for this machine")  # fmt: skip
        if (self.cache_gb is not None) != bool(self.coordinators and not self.roots):
            raise ValueError("--cache-gb is for a worker that reaches a --coordinator and "
                             "sees no share (no --root), and such a worker needs it")  # fmt: skip
        if self.cache_gb is not None and not 2**-10 <= self.cache_gb < 1e6:
            raise ValueError(f"--cache-gb is a size in GB, 1 MB at least, got {self.cache_gb}")
        if self.ad_config or self.proxies or self.public_hosts or self.set_admin_password:
            raise ValueError("--ad-config, --set-admin-password, --trusted-proxy and "
                             "--public-host are for a coordinator")  # fmt: skip

    def image(self, service: str) -> str:
        return f"{self.image_registry.rstrip('/')}/{service}:{self.version}"


def coordinator_url(url: str) -> str:
    """``url`` when it is a coordinator's address through NGINX, ``https://host[:port]``
    (georeg.jobs.remote.coordinator_target, for another machine)."""
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.path not in ("", "/")
            or parts.query or parts.username):  # fmt: skip
        raise ValueError(f"the coordinator's address is https://host[:port], got {url!r}")
    return url


def parse_dsn(dsn: str) -> tuple[str, str, int, str]:
    """``user@host:port/database``'s parts (georeg.jobs.postgres.parse_dsn)."""
    user, sep, rest = dsn.partition("@")
    hostport, sep2, database = rest.rpartition("/")
    host, sep3, port = hostport.rpartition(":")
    if not (sep and sep2 and sep3 and user and host and database and port.isdigit()):
        raise ValueError(f"the database is user@host:port/database, got {dsn!r}")
    _plain(dsn, "the database")
    return user, host, int(port), database


def _plain(text: str, what: str) -> str:
    """``text`` when a unit can hold it as it is: no space, quote, backslash or control
    character (each would need systemd's quoting, and none belongs in these values)."""
    if not text or re.search(r"[\s\"'\\\x00-\x1f\x7f]", text):
        raise ValueError(f"{what} cannot hold spaces, quotes or backslashes, got {text!r}")
    return text


@dataclass(frozen=True)  # no slots: RHEL 9's python3 is 3.9
class Service:
    """One container service: what its unit runs, and what its install check runs too."""

    name: str
    image: str
    args: tuple[str, ...]
    volumes: tuple[str, ...]
    devices: tuple[str, ...]
    environment: tuple[str, ...] = ("GEOREG_LOG_FORMAT=json",)

    @property
    def command(self) -> str:
        """``serve`` or ``worker``: the image's entry point (Containerfile)."""
        return "serve" if self.name == COORDINATOR else "worker"

    def settings(self) -> list[tuple[str, str, str]]:
        """Its container's settings, each as a Quadlet key, the ``podman run`` flag that
        says the same, and a value: the unit and its install check share them."""
        found = [("UserNS", "--userns", USERNS),
                 ("Network", "--network", "host"),
                 ("ReadOnly", "--read-only", ""),  # /tmp a tmpfs, the state its own volume
                 ("NoNewPrivileges", "--security-opt", "no-new-privileges"),
                 ("DropCapability", "--cap-drop", "all"),
                 ("Volume", "--volume", f"{self.name}-state:/var/lib/georeg")]  # fmt: skip
        found += [("Environment", "--env", e) for e in self.environment]
        found += [("Volume", "--volume", v) for v in self.volumes]
        found += [("AddDevice", "--device", d) for d in self.devices]
        return found

    def unit(self) -> str:
        """Its Quadlet ``.container`` unit."""
        quadlet = {"ReadOnly": "true", "NoNewPrivileges": "true"}  # flags with no value
        lines = [
            "# Written by georeg-setup-linux; run it again to change this machine's set-up.",
            "[Unit]",
            f"Description=georeg {self.command}",
            "Wants=network-online.target",
            "After=network-online.target",
            "",
            "[Container]",
            f"Image={self.image}",
            f"ContainerName={self.name}",
            *(f"{key}={quadlet.get(key, value)}" for key, _, value in self.settings()),
            # Ctrl+C's signal: a worker finishes its running task, then stops (SIGTERM
            # would end it at once, and the task would wait for its lease to run out).
            "PodmanArgs=--stop-signal=SIGINT --stop-timeout=120",
            f"Exec={' '.join(_escape(a) for a in self.args)}",
            "",
            "[Service]",
            "Restart=always",
            "TimeoutStopSec=150",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        ]
        return "\n".join(lines)

    def check_argv(self, podman: str = "podman") -> list[str]:
        """``podman run`` of ``georeg check`` in the service's image, with its settings
        and arguments."""
        argv = [podman, "run", "--rm"]
        for _, flag, value in self.settings():
            argv += [flag, value] if value else [flag]
        return [*argv, "--entrypoint", "georeg", self.image, "check", self.command, *self.args]


def _escape(arg: str) -> str:
    """An argument as systemd reads it in ``Exec=``: ``%`` and ``$`` doubled."""
    return arg.replace("%", "%%").replace("$", "$$")


def service(options: Options, secrets_dir: Path, layout: Layout, gpu: bool) -> Service:
    """The service this machine runs (``both`` is a coordinator with its workers in it),
    reading secrets from ``secrets_dir``: the staging folder for the checks, the real one
    for the unit."""
    volumes = [f"{secrets_dir}:{IN_SECRETS}:ro,Z",
               *(f"{folder}:{IN_SHARES / name}" for name, folder in options.roots)]  # fmt: skip
    roots: list[str] = []
    for name, _ in options.roots:
        roots += ["--root", f"{name}={IN_SHARES / name}"]
    if options.role == "worker":
        name, args = WORKER, _worker_args(options, secrets_dir)
    else:
        name, args = COORDINATOR, _coordinator_args(options, secrets_dir)
    if options.cache_gb is not None:
        volumes.append(f"{layout.cache}:{IN_CACHE}:Z")
    return Service(name, options.image(name), (*args, *roots), tuple(volumes),
                   (GPU_DEVICE,) if gpu else ())  # fmt: skip


def _coordinator_args(options: Options, secrets_dir: Path) -> list[str]:
    """``georeg serve``'s: on the host's network for the site's NGINX alone, the queue in
    the site's database, and with ``both`` its workers in the same service."""
    args = ["--host", "0.0.0.0", "--port", str(options.port),  # noqa: S104 (NGINX only)
            "--worker-port", str(options.worker_port),
            "--dsn", options.dsn, "--password-file", str(IN_SECRETS / DB_PASSWORD),
            "--secret-key-file", str(IN_SECRETS / SECRET_KEY), "--no-basemap",
            "--admin-password-file", str(IN_SECRETS / ADMIN_HASH)]  # fmt: skip
    if (secrets_dir / AD_CONFIG).exists():
        args += ["--ad-config", str(IN_SECRETS / AD_CONFIG)]
    for host in options.public_hosts:
        args += ["--public-host", host]
    for proxy in options.proxies:
        args += ["--trusted-proxy", proxy]
    if options.role == "both":
        args += ["--workers", "cpu" if options.gpu == "cpu" else "auto"]
    return args


def _worker_args(options: Options, secrets_dir: Path) -> list[str]:
    """``georeg worker``'s arguments."""
    args = ["--name", options.name]
    if options.dsn:
        args += ["--dsn", options.dsn, "--password-file", str(IN_SECRETS / DB_PASSWORD)]
    else:
        for url in options.coordinators:
            args += ["--coordinator", url]
        args += ["--token-file", str(IN_SECRETS / WORKER_TOKEN)]
        if (secrets_dir / SITE_CA).exists():
            args += ["--ca-file", str(IN_SECRETS / SITE_CA)]
    if options.cache_gb is not None:
        args += ["--cache", str(IN_CACHE), "--cache-gb", str(options.cache_gb)]
    if options.gpu == "cpu":
        args += ["--resource", "cpu"]
    return args


# ------------------------------------------------------------------ the host's checks


def pci_nvidia_gpus(devices: Path = Path("/sys/bus/pci/devices")) -> int:
    """NVIDIA display and 3D controllers on the PCI bus (install_check.pci_nvidia_gpus)."""
    count = 0
    for device in devices.glob("*") if devices.is_dir() else ():
        with contextlib.suppress(OSError):
            vendor = (device / "vendor").read_text().strip()
            cls = (device / "class").read_text().strip()
            count += vendor == "0x10de" and cls[:6] in ("0x0300", "0x0302")
    return count


def use_gpu(options: Options, gpus: int, specs: Iterable[Path] = CDI_SPECS) -> bool:
    """Whether the worker gets the GPUs; raises when it should and cannot (the container
    toolkit's CDI specification is what lets Podman hand the GPUs in)."""
    if options.gpu == "cpu" or options.role == "coordinator":
        return False
    if gpus == 0:
        if options.gpu == "gpu":
            raise ValueError("--gpu gpu, but this machine has no NVIDIA GPU")
        return False
    if not any(p.exists() for p in specs):
        raise ValueError(f"this machine has {gpus} NVIDIA GPU(s) but Podman cannot hand "
                         "them to a container: install the NVIDIA driver and container "
                         "toolkit, then run nvidia-ctk cdi generate "
                         "--output=/etc/cdi/nvidia.yaml (or --gpu cpu)")  # fmt: skip
    return True


# ------------------------------------------------------------------ the secrets


def stage_secrets(options: Options, layout: Layout) -> Path:
    """A new folder beside the secrets: the ones kept from before, with those given
    copied over them (each checked), and the coordinator's key made if there is none."""
    layout.etc.mkdir(parents=True, exist_ok=True, mode=SECRETS_MODE)
    old = layout.old_secrets
    if old.is_dir() and not layout.secrets.exists():  # a run stopped while swapping them
        old.rename(layout.secrets)
    for left in layout.etc.glob(".secrets-*"):  # a run stopped before it cleaned up
        _remove(left)
    staging = Path(tempfile.mkdtemp(prefix=".secrets-", dir=layout.etc))
    try:
        _stage(options, layout, staging)
    except BaseException:
        _remove(staging)
        raise
    return staging


def _stage(options: Options, layout: Layout, staging: Path) -> None:
    if layout.secrets.is_dir():
        for kept in layout.secrets.iterdir():
            if kept.is_file() and not kept.is_symlink():
                shutil.copyfile(kept, staging / kept.name)
    if options.password_source is not None:
        _copy_first_line(options.password_source, staging / DB_PASSWORD, "password")
    if options.role != "worker":
        _coordinator_secrets(options, staging)
    elif options.coordinators:
        assert options.token_source is not None  # noqa: S101 (Options checked it)
        _copy_first_line(options.token_source, staging / WORKER_TOKEN, "worker token")
        if options.ca_source is not None:
            (staging / SITE_CA).write_bytes(_pem(options.ca_source))
    for path in staging.iterdir():
        os.chmod(path, SECRET_MODE)
    os.chmod(staging, SECRETS_MODE)


def _remove(folder: Path) -> None:
    """A secrets folder, gone (its owner may not write in it: opened first)."""
    with contextlib.suppress(FileNotFoundError):
        os.chmod(folder, 0o700)
    shutil.rmtree(folder, ignore_errors=True)


def _coordinator_secrets(options: Options, staging: Path) -> None:
    if not (staging / SECRET_KEY).exists():  # made once: it opens the saved passwords
        (staging / SECRET_KEY).write_text(secrets.token_bytes(32).hex() + "\n", "ascii")
    if options.ad_config is not None:
        try:
            ad = json.loads(options.ad_config.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{options.ad_config} is not the AD settings' JSON: {exc}") from None
        if not isinstance(ad, dict) or not str(ad.get("url", "")).startswith("ldaps://"):
            raise ValueError(f"{options.ad_config}: the AD settings need url, ldaps://...")
        if ad.get("ca_file"):  # its CA comes along, as the container sees it
            ca = Path(str(ad["ca_file"]))
            if not ca.is_absolute():
                ca = options.ad_config.parent / ca
            (staging / AD_CA).write_bytes(_pem(ca))
            ad["ca_file"] = str(IN_SECRETS / AD_CA)
        (staging / AD_CONFIG).write_text(json.dumps(ad, indent=1) + "\n", encoding="utf-8")
    if not ((staging / AD_CONFIG).exists() or (staging / ADMIN_HASH).exists()
            or options.set_admin_password):  # fmt: skip
        raise ValueError("the coordinator needs sign-in: give --ad-config, or set the local "
                         "administrator's password first (--set-admin-password)")  # fmt: skip


def first_line(path: Path) -> str:
    """``path``'s first line, stripped ("" if none): UTF-8 with or without a byte-order
    mark, or UTF-16 (georeg.textfile.first_line, as the services read their secrets)."""
    raw = path.read_bytes()
    utf16 = raw[:2] in (b"\xff\xfe", b"\xfe\xff")
    lines = (raw.decode("utf-16") if utf16 else raw.decode("utf-8-sig")).splitlines()
    return lines[0].strip() if lines else ""


def _copy_first_line(source: Path, to: Path, what: str) -> None:
    """The secret on ``source``'s first line, written to ``to`` as plain UTF-8."""
    secret = first_line(source)
    if not secret:
        raise ValueError(f"{source} holds no {what} on its first line")
    to.write_text(secret + "\n", encoding="utf-8")


def _pem(path: Path) -> bytes:
    pem = path.read_bytes()
    if _PEM_CERT not in pem:
        raise ValueError(f"{path} holds no PEM certificate ({_PEM_CERT.decode()})")
    return pem


def put_in_place(staging: Path, layout: Layout) -> None:
    """The staged secrets become the secrets, the old ones removed."""
    old = layout.old_secrets
    _remove(old)
    if layout.secrets.exists():
        layout.secrets.rename(old)
    staging.rename(layout.secrets)
    _remove(old)


# ------------------------------------------------------------------ the set-up


Run = Callable[[Sequence[str]], int]


#: The account's own systemd (its user services).
SYSTEMCTL: Final = ("systemctl", "--user")


def _run(argv: Sequence[str]) -> int:
    return subprocess.run(list(argv), check=False).returncode  # noqa: S603 (our argv)


def setup(options: Options, layout: Layout, *, checks: str = "stop", run: Run = _run,
          gpus: int | None = None, specs: Iterable[Path] = CDI_SPECS,
          out: Callable[[str], None] = print) -> list[Path]:  # fmt: skip
    """Stages the secrets, runs the install checks in the services' images, and when they
    pass (or ``checks`` is ``warn``) puts it all in place and (re)starts the services.
    Returns the units written. ``run`` runs a command and returns its exit code."""
    if checks not in ("stop", "warn"):
        raise ValueError(f"--checks is stop or warn, got {checks!r}")
    gpu = use_gpu(options, pci_nvidia_gpus() if gpus is None else gpus, specs)
    staging = stage_secrets(options, layout)
    try:
        if options.set_admin_password:
            _admin_password(options, staging, run)
        if options.cache_gb is not None:  # the checks mount it too
            layout.cache.mkdir(parents=True, exist_ok=True, mode=SECRETS_MODE)
        checked = service(options, staging, layout, gpu)
        out(f"checking {checked.name} in {checked.image} ...")
        failed = run(checked.check_argv()) != 0
        if failed and checks == "stop":
            raise ValueError(f"the install checks failed for {checked.name} (above): fix "
                             "what they name and run this again, or give --checks warn to "
                             "install anyway; nothing was changed")  # fmt: skip
    except BaseException:
        _remove(staging)
        raise
    put_in_place(staging, layout)
    mine = service(options, layout.secrets, layout, gpu)
    other = WORKER if mine.name == COORDINATOR else COORDINATOR
    stale = layout.units / f"{other}.container"
    if stale.exists():  # a role given up
        run([*SYSTEMCTL, "stop", f"{other}.service"])
        stale.unlink()
    layout.units.mkdir(parents=True, exist_ok=True)
    unit = layout.units / f"{mine.name}.container"
    tmp = unit.with_name(f".{unit.name}.tmp")
    tmp.write_text(mine.unit(), encoding="utf-8")
    tmp.replace(unit)
    note = "with failed checks (--checks warn)" if failed else "checks passed"
    layout.check_report.write_text(f"{mine.name}: {note}\n", "utf-8")
    if run(["loginctl", "enable-linger"]) != 0:  # the services start at boot, logged in or not
        raise RuntimeError(
            "loginctl enable-linger failed: ask an administrator to run "
            "loginctl enable-linger <this account>, then run this again"
        )
    for argv in ([*SYSTEMCTL, "daemon-reload"], [*SYSTEMCTL, "restart", f"{mine.name}.service"]):
        if run(argv) != 0:
            raise RuntimeError(f"{' '.join(argv)} failed: see journalctl --user -xe (log in "
                               "as the account itself, as over SSH or machinectl shell, so "
                               "systemctl --user reaches its session)")  # fmt: skip
    return [unit]


def _admin_password(options: Options, staging: Path, run: Run) -> None:
    """The local administrator's password, asked by ``georeg admin-password`` in the
    coordinator's image, its hash written with the staged secrets."""
    argv = ["podman", "run", "--rm", "-it", "--network", "none", "--userns", USERNS, "--volume",
            f"{staging}:{IN_SECRETS}:Z", "--entrypoint", "georeg",
            options.image(COORDINATOR), "admin-password", str(IN_SECRETS / ADMIN_HASH)]  # fmt: skip
    if run(argv) != 0 or not (staging / ADMIN_HASH).exists():
        raise RuntimeError("georeg admin-password failed (above); nothing was changed")
    os.chmod(staging / ADMIN_HASH, SECRET_MODE)


# ------------------------------------------------------------------ the questions


Ask = Callable[[str], str]


def interview(ask: Ask, have: argparse.Namespace, kept: Sequence[str] = ()) -> argparse.Namespace:
    """Asks for what the flags left out, in the decision guide's order (role, then where
    the queue is, then the shares and the GPU). ``ask`` returns the answer to a prompt;
    ``kept`` names the secrets an earlier install left, which it does not ask for again."""

    def question(prompt: str, default: str = "", choices: Sequence[str] = ()) -> str:
        shown = f" [{default}]" if default else ""
        while True:
            answer = ask(f"{prompt}{shown}: ").strip() or default
            if answer and (not choices or answer in choices):
                return answer
            print(f"  (one of: {', '.join(choices)})" if choices else "  (an answer, please)")

    def many(prompt: str) -> list[str]:
        answer = ask(f"{prompt} (separate with spaces; none: Enter): ").strip()
        return answer.split()

    a = have
    a.role = a.role or question("This machine's role: coordinator, worker, or both "
                                "(a coordinator that also processes)", "worker", ROLES)  # fmt: skip
    a.image_registry = a.image_registry or question(
        "The registry the site's images are in (as registry.site.example:5000/georeg)"
    )
    a.version = a.version or question("georeg's version (the images' tag)")
    if a.role == "worker" and not (a.dsn or a.coordinator):
        how = question("How does it reach the queue: nginx (the coordinator's https "
                       "address, with a worker token) or database", "nginx",
                       ("nginx", "database"))  # fmt: skip
        if how == "nginx":
            a.coordinator = [question("The coordinator's address (https://georeg's host)")]
            a.coordinator += many("Standby coordinators' addresses")
            a.token_file = a.token_file or Path(question("The worker token's file"))
            ca = ask("The site's CA certificate (PEM), if this machine does not trust it "
                     "(Enter: it does): ").strip()  # fmt: skip
            a.ca_file = a.ca_file or (Path(ca) if ca else None)
    if a.role != "worker" or not a.coordinator:
        a.dsn = a.dsn or question("The database, user@host:port/database (Patroni's "
                                  "HAProxy, or the coordinator's PostgreSQL)")  # fmt: skip
        a.password_file = a.password_file or Path(question("The database password's file"))
    if a.role != "worker":
        a.trusted_proxy = a.trusted_proxy or many("The site's NGINX servers' addresses")
        a.public_host = a.public_host or many("The names users reach georeg by")
        signed_in = AD_CONFIG in kept or ADMIN_HASH in kept
        if a.ad_config is None and not a.set_admin_password and not signed_in:
            ad = ask("The AD settings' file (Enter: sign in as the local administrator "
                     "only, and set its password now): ").strip()  # fmt: skip
            a.ad_config = Path(ad) if ad else None
            a.set_admin_password = not ad
    if not a.root:
        a.root = many("The shares, as name=/folder (the same names the coordinator uses)")
    if a.role != "coordinator" and a.gpu is None:
        a.gpu = question("GPU tasks: auto (what this machine has), gpu or cpu", "auto",
                         GPU_CHOICES)  # fmt: skip
    if a.role == "worker" and a.coordinator and not a.root and a.cache_gb is None:
        a.cache_gb = float(question("No shares: the most its cache of inputs holds, in GB"))
    return a


# ------------------------------------------------------------------ the command


DESCRIPTION: Final = (
    "Set up georeg's containers on this Linux machine as systemd services (Podman "
    "Quadlet). Asks for what the flags leave out; docs/decision-guide.md says which role "
    "a machine takes."
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="georeg-setup-linux", description=DESCRIPTION)
    add_arguments(p)
    return p


def add_arguments(p: argparse.ArgumentParser) -> None:
    """The set-up's flags (here, and in ``georeg setup-linux``)."""
    p.add_argument("--role", choices=ROLES)
    p.add_argument("--image-registry", metavar="HOST[:PORT]/PATH",
                   help="where the site's mirror holds georeg's images")  # fmt: skip
    p.add_argument("--version", metavar="TAG", help="the images' tag (georeg's version)")
    p.add_argument("--root", action="append", default=[], metavar="NAME=/FOLDER",
                   help="a share as this machine mounts it; repeatable")  # fmt: skip
    p.add_argument("--dsn", metavar="USER@HOST:PORT/DB", help="the queue's database")
    p.add_argument("--password-file", type=Path, help="the database user's password")
    p.add_argument("--ad-config", type=Path, help="coordinator: AD sign-in (LDAPS) settings")
    p.add_argument("--set-admin-password", action="store_true",
                   help="coordinator: set the local administrator's password first")  # fmt: skip
    p.add_argument("--public-host", action="append", default=[], metavar="NAME")
    p.add_argument("--trusted-proxy", action="append", default=[], metavar="ADDRESS")
    p.add_argument("--port", type=int, default=Options.port, help="coordinator: the web app's port")
    p.add_argument("--worker-port", type=int, default=Options.worker_port,
                   help="coordinator: the port NGINX passes workers' gRPC to")  # fmt: skip
    p.add_argument("--coordinator", action="append", default=[], metavar="URL",
                   help="worker: the coordinator's https address; repeat for standbys")  # fmt: skip
    p.add_argument("--token-file", type=Path, help="worker: its token, issued for this machine")
    p.add_argument("--ca-file", type=Path, help="worker: the site's CA, when not trusted")
    p.add_argument("--cache-gb", type=float, help="worker with no shares: its cache's size")
    p.add_argument("--gpu", choices=GPU_CHOICES, help="worker: GPU tasks (default auto)")
    p.add_argument("--name", default=socket.gethostname(),
                   help="worker: its name in the queue, as its token was issued for")  # fmt: skip
    p.add_argument("--checks", choices=("stop", "warn"), default="stop",
                   help="warn: install even when an install check fails")  # fmt: skip
    p.add_argument("--yes", action="store_true", help="ask nothing: every answer is a flag")


def options_from(a: argparse.Namespace) -> Options:
    roots = []
    for r in a.root:
        name, sep, folder = r.partition("=")
        if not sep:
            raise ValueError(f"a storage root is name=/folder, got {r!r}")
        roots.append((name, folder))
    return Options(
        role=a.role or "", image_registry=a.image_registry or "", version=a.version or "",
        roots=tuple(roots), dsn=a.dsn or "", password_source=a.password_file,
        ad_config=a.ad_config, public_hosts=tuple(a.public_host),
        proxies=tuple(a.trusted_proxy), port=a.port, worker_port=a.worker_port,
        coordinators=tuple(a.coordinator), token_source=a.token_file, ca_source=a.ca_file,
        cache_gb=a.cache_gb, gpu=a.gpu or "auto", name=a.name,
        set_admin_password=a.set_admin_password,
    )  # fmt: skip


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_setup(parser().parse_args(argv), ask)


def run_setup(a: argparse.Namespace, ask: Ask = input) -> int:
    """The set-up, from its parsed flags; 2 when it stops."""
    try:
        if os.geteuid() == 0:
            raise ValueError("run this as the site's service account (georeg, say), not "
                             "root: the containers run rootless, as that account")  # fmt: skip
        layout = Layout.home()
        if not a.yes:
            kept = [p.name for p in layout.secrets.iterdir()] if layout.secrets.is_dir() else []
            a = interview(ask, a, kept)
        options = options_from(a)
        for unit in setup(options, layout, checks=a.checks):
            print(f"wrote {unit}")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"georeg-setup-linux: {exc}", file=sys.stderr)
        return 2
    print(
        "done: systemctl --user status 'georeg-*' and journalctl --user -u 'georeg-*' "
        "show the services"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover (the bundle's georeg-setup-linux.py)
    raise SystemExit(main())
