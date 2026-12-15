"""Install checks (plan, Phase 6; SRS NFR-OPS-012): before a package finishes, test what
the service it set up will need, and say what to fix.

``georeg check worker ARGS`` and ``georeg check serve ARGS`` take the service's own
arguments, so the check tests exactly what the service will use:

- the **coordinator** a worker reaches (``--coordinator``): its name is known, it answers
  HTTPS as a georeg coordinator with a certificate this machine trusts, and its gRPC takes
  this machine's worker token (through the site's NGINX, which must pass gRPC);
- the **GPU**: an NVIDIA GPU in the machine that CUDA cannot use (no driver, or one too
  old), or GPU tasks asked for (``--resource gpu``) with no GPU usable;
- each **share** (``--root``, and the height folders of ``--height``): it is a folder
  this machine can list, within a time limit, as a share that cannot be reached hangs;
- **AD** (``--ad-config``): the settings read, and the directory answers LDAPS with a
  certificate this machine trusts.

Each check gives a :class:`Finding`; the command exits 2 when any failed. Nothing here is
written anywhere but the coordinator's list of machines, which the worker's check-in (its
node report, as the running worker sends) updates.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import socket
import ssl
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

#: How long one check may wait on the network or a share, in seconds.
TIMEOUT_S: Final = 10.0
#: The PCI vendor of NVIDIA, and the PCI classes of display and 3D controllers.
_NVIDIA: Final = "0x10de"
_DISPLAY: Final = ("0x0300", "0x0302")

Want = Literal["gpu", "cpu", "auto"]


@dataclass(frozen=True, slots=True)
class Finding:
    """One check's result: what was checked, whether it passed, what was seen, and (when
    it failed) what to do."""

    check: str
    ok: bool
    detail: str
    fix: str = ""


# ----------------------------------------------------------------------- coordinator


def coordinator(url: str, token: str | None, ca: Path | None, machine: str,
                *, timeout: float = TIMEOUT_S) -> Finding:  # fmt: skip
    """A worker's coordinator address: well formed, known, answering as georeg over a
    trusted HTTPS, and taking ``token`` for ``machine`` over gRPC (the worker's check-in)."""
    from georeg.jobs.remote import coordinator_target  # noqa: PLC0415 (gRPC)

    name = f"coordinator {url}"
    try:
        target, tls = coordinator_target(url)
    except ValueError as exc:
        return Finding(name, False, str(exc),
                       "give the address users open georeg at: https://HOST[:PORT]")  # fmt: skip
    host = target.rpartition(":")[0].strip("[]")
    try:
        socket.getaddrinfo(host, None)
    except OSError:
        return Finding(name, False, f"the name {host} is not known on this machine",
                       "check the address's spelling, and this machine's DNS")  # fmt: skip
    # Plain http is a coordinator on this machine, its gRPC port named: no web API there.
    if tls and (bad := _health(url, ca, timeout)) is not None:
        return Finding(name, False, *bad)
    if token is None:
        return Finding(name, True, "answers as a georeg coordinator (no token to check)")
    return _check_in(name, url, token, ca, machine)


def _health(url: str, ca: Path | None, timeout: float) -> tuple[str, str] | None:
    """None when ``url``'s ``/health`` answers as a georeg coordinator; else what was seen
    and what to do."""
    context = ssl.create_default_context(cafile=None if ca is None else str(ca))
    where = url.rstrip("/") + "/health"
    wrong = "check the address: it is georeg's own host name at the site's NGINX"
    try:
        with urllib.request.urlopen(where, timeout=timeout, context=context) as r:  # noqa: S310 (http(s) only, checked above)
            body = r.read(4096)
    except urllib.error.HTTPError as exc:
        return f"it answers HTTP {exc.code} at /health, not as a georeg coordinator", wrong
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, ssl.SSLCertVerificationError):
            return (f"its certificate is not trusted here ({reason.verify_message})",
                    "give the site's CA certificate (--ca-file; CAFILE in the MSI), or check "
                    "that the address is the name on the certificate")  # fmt: skip
        return (f"nothing answers there ({reason})",
                "check the address and port, and that the site's NGINX lets this "
                "machine in")  # fmt: skip
    except (OSError, ValueError) as exc:  # a reset, a timeout, a malformed answer
        return f"nothing answers there ({exc})", "check the address and port"
    try:
        answer = json.loads(body)
    except ValueError:
        answer = None
    if not (isinstance(answer, dict) and answer.get("status") == "ok"
            and answer.get("role") in ("leader", "standby")):  # fmt: skip
        return "it answers at /health, but not as a georeg coordinator", wrong
    return None


def _check_in(name: str, url: str, token: str, ca: Path | None, machine: str) -> Finding:
    """The worker's node report over gRPC, as the running worker sends it."""
    from georeg.jobs.nodes import Speeds, gather  # noqa: PLC0415
    from georeg.jobs.remote import RemoteError, RemoteQueue  # noqa: PLC0415 (gRPC)
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    queue = RemoteQueue(url, token, ca=None if ca is None else ca.read_bytes())
    try:
        queue.report(gather(machine, StorageRoots({}), (), Speeds()))
    except ConnectionError as exc:
        return Finding(name, False, f"HTTPS answers, but gRPC does not ({exc})",
                       "the site's NGINX must pass gRPC to georeg for this host (HTTP/2, "
                       "grpc_pass; the runbook's NGINX settings)")  # fmt: skip
    except (RemoteError, ValueError) as exc:
        fix = ("the token was issued for another machine: give this worker that name "
               "(--name), or ask for a token for this one" if "is not machine" in str(exc)
               else "ask an administrator for this machine's worker token "
                    "(POST /admin/worker-tokens)")  # fmt: skip
        return Finding(name, False, f"the coordinator refused this machine ({exc})", fix)
    finally:
        queue.close()
    return Finding(name, True, f"answers as a georeg coordinator and took {machine}'s token")


# ------------------------------------------------------------------------------ GPU


def nvidia_gpus(sys_pci: Path = Path("/sys/bus/pci/devices"),
                windows: Callable[[], str] | None = None) -> int:  # fmt: skip
    """How many NVIDIA GPUs the machine holds, driver or not (Linux: the PCI devices;
    Windows: the display adapters); 0 where it cannot tell."""
    if sys.platform == "win32":  # pragma: no cover (Windows; its CI installs the MSI)
        names = (windows or _windows_adapters)()
        return sum("nvidia" in line.lower() for line in names.splitlines())
    count = 0
    try:
        for dev in sys_pci.iterdir():
            try:
                vendor = (dev / "vendor").read_text().strip()
                cls = (dev / "class").read_text().strip()[:6]
            except OSError:
                continue
            count += vendor == _NVIDIA and cls in _DISPLAY
    except OSError:
        return 0
    return count


def _powershell() -> str:  # pragma: no cover (Windows only)
    """Windows PowerShell's full path (an installer's PATH is not to be trusted)."""
    root = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return str(Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")


def _windows_adapters() -> str:  # pragma: no cover (Windows only)
    import subprocess  # noqa: PLC0415

    try:
        done = subprocess.run(  # noqa: S603 (a fixed command)
            [
                _powershell(),
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-CimInstance Win32_VideoController).Name",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout


@dataclass(frozen=True, slots=True)
class Gpu:
    """What the machine has: NVIDIA GPUs in it, and what PyTorch can use."""

    nvidia: int
    cuda: str  # the first CUDA GPU's name; "" for none
    mps: bool


def gpu_seen() -> Gpu:
    """This machine's GPUs, as :func:`gpu` judges them (loads PyTorch)."""
    from georeg.compute.device import DeviceKind, select_device  # noqa: PLC0415 (PyTorch)

    best = select_device("auto")
    return Gpu(nvidia_gpus(), best.name if best.kind is DeviceKind.CUDA else "",
               best.kind is DeviceKind.MPS)  # fmt: skip


def gpu(want: Want, seen: Gpu) -> Finding:
    """``want``: the tasks asked for (``gpu`` among them, ``cpu`` only, or ``auto``: what
    the machine has)."""
    if seen.cuda:
        return Finding("GPU", True, f"CUDA uses {seen.cuda}")
    if seen.mps:
        return Finding("GPU", True, "the Apple GPU (MPS) is used")
    driver = ("install the NVIDIA driver (a recent one: PyTorch's CUDA needs it); in a "
              "container, the NVIDIA container toolkit too, and give it the GPU")  # fmt: skip
    if seen.nvidia and want != "cpu":
        return Finding("GPU", False,
                       f"{seen.nvidia} NVIDIA GPU(s) in this machine, but CUDA cannot use them",
                       driver + "; or run CPU tasks only (--resource cpu)")  # fmt: skip
    if want == "gpu":
        return Finding("GPU", False, "GPU tasks are asked for (--resource gpu), but this "
                       "machine has no GPU that CUDA can use", driver)  # fmt: skip
    return Finding("GPU", True, "no GPU used: CPU tasks only")


# ---------------------------------------------------------------------------- shares


def share(name: str, folder: Path, *, timeout: float = TIMEOUT_S) -> Finding:
    """``folder`` is a folder this machine can list, within ``timeout`` (an unreachable
    network share can hang a listing for minutes)."""
    check = f"share {name} ({folder})"

    def listed() -> str:
        if not folder.is_dir():
            raise FileNotFoundError("not found, or not a folder")
        with os.scandir(folder) as entries:
            next(entries, None)
        return f"{_free(folder)} free" if _free(folder) else "readable"

    pool = concurrent.futures.ThreadPoolExecutor(1)
    try:
        return Finding(check, True, pool.submit(listed).result(timeout=timeout))
    except concurrent.futures.TimeoutError:
        return Finding(check, False, f"did not answer in {timeout:g} s",
                       "check the share is up and reachable from this machine")  # fmt: skip
    except OSError as exc:
        return Finding(check, False, f"cannot be listed ({exc.strerror or exc})",
                       "check the path, that the share is mounted, and that the service's "
                       "account may read it")  # fmt: skip
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _free(folder: Path) -> str:
    import shutil  # noqa: PLC0415

    try:
        return f"{shutil.disk_usage(folder).free / 2**30:.0f} GB"
    except OSError:
        return ""


# -------------------------------------------------------------------------------- AD


def directory(config: Path, *, timeout: float = TIMEOUT_S) -> Finding:
    """The AD settings read, and the directory answers LDAPS with a trusted certificate."""
    from ldap3 import Connection  # noqa: PLC0415
    from ldap3.core.exceptions import LDAPException  # noqa: PLC0415

    from georeg.coordinator.ldap import LdapDirectory, LdapSettings  # noqa: PLC0415

    try:
        settings = LdapSettings.read(config)
    except ValueError as exc:
        return Finding("AD", False, str(exc), "fix the AD settings file")
    try:
        server = LdapDirectory(settings).server
        server.connect_timeout = timeout
        conn = Connection(server, receive_timeout=timeout, raise_exceptions=True)
        try:
            conn.open()
        finally:
            conn.unbind()
            if conn.socket is not None:  # ldap3 leaves it open when the connect fails
                conn.socket.close()
    except (LDAPException, OSError) as exc:
        text = str(exc)
        fix = ("give AD's CA certificate (ca_file in the AD settings)"
               if "certificate" in text.lower() or "ssl" in text.lower()
               else "check the AD address and port (LDAPS, usually 636), and that this "
                    "machine may reach it")  # fmt: skip
        return Finding("AD", False, f"{settings.url} cannot be reached over LDAPS ({text})", fix)
    return Finding("AD", True, f"{settings.url} answers over LDAPS")


# ----------------------------------------------------------------------------- runs


def _want(resources: Sequence[str] | None) -> Want:
    if not resources:
        return "auto"
    return "gpu" if "gpu" in resources else "cpu"


def findings(command: str, args: argparse.Namespace,
             seen: Callable[[], Gpu] | None = None) -> Iterator[Finding]:  # fmt: skip
    """The checks for a service started as ``georeg COMMAND`` with ``args``; ``seen``
    gives the machine's GPUs (:func:`gpu_seen` by default)."""
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    roots = StorageRoots.parse(args.root)
    if command == "worker":
        from georeg.jobs.remote import read_token  # noqa: PLC0415 (gRPC)

        token = None if args.token_file is None else read_token(args.token_file)
        for url in args.coordinator or ():
            yield coordinator(url, token, args.ca_file, args.name)
    elif args.ad_config is not None:
        yield directory(args.ad_config)
    resources = args.resource if command == "worker" else args.workers
    if command == "worker" or resources is not None:  # tasks run on this machine
        yield gpu(_want(resources), (seen or gpu_seen)())
    for name in roots.names:
        yield share(name, roots.folder(name))
    if command == "serve" and args.height is not None:
        from georeg.connectors.height import HeightConfig  # noqa: PLC0415

        config = HeightConfig.model_validate_json(args.height.read_bytes())
        for f in config.folders:
            yield share(f"heights {f.name}", roots.resolve(f.folder))


def summary(found: Sequence[Finding]) -> str:
    """One line a check, and what to do under each that failed (plain ASCII: installers'
    logs are not always UTF-8)."""
    lines = []
    for f in found:
        lines.append(f"{'ok  ' if f.ok else 'FAIL'}  {f.check}: {f.detail}")
        if not f.ok:
            lines.append(f"      fix: {f.fix}")
    failed = sum(not f.ok for f in found)
    lines.append(f"{len(found) - failed} passed, {failed} failed")
    return "\n".join(lines)


def as_json(found: Sequence[Finding]) -> str:
    return json.dumps({"passed": all(f.ok for f in found),
                       "checks": [asdict(f) for f in found]}, indent=1)  # fmt: skip


__all__ = ["Finding", "Gpu", "as_json", "coordinator", "directory", "findings", "gpu",
           "gpu_seen", "nvidia_gpus", "share", "summary"]  # fmt: skip
