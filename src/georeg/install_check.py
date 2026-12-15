"""Install checks (plan, Phase 6; SRS NFR-OPS-012): before a package finishes, test what
the service it set up will need, and say what to fix.

``georeg check worker ARGS`` and ``georeg check serve ARGS`` take the service's own
arguments, so the check tests exactly what the service will use:

- the **coordinator** a worker reaches (``--coordinator``): its name is known, and its
  gRPC takes this machine's worker token (through the site's NGINX, which must pass
  gRPC); when gRPC is not reached, its HTTPS tells why: nothing there, a certificate this
  machine does not trust, a server that is not georeg, or NGINX not passing gRPC;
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
import json
import os
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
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
    it failed, or passed with a ``warning``) what to do."""

    check: str
    ok: bool
    detail: str
    fix: str = ""
    warning: bool = False


def passed(found: Sequence[Finding]) -> bool:
    """Whether every check passed (warnings pass)."""
    return all(f.ok for f in found)


# ----------------------------------------------------------------------- coordinator


class _UnusableError(Exception):
    """An address or CA that cannot be tried: what was seen, and what to do."""


def coordinator(url: str, token: str | None, ca: Path | None, machine: str,
                *, timeout: float = TIMEOUT_S) -> Finding:  # fmt: skip
    """A worker's coordinator address: well formed and known; taking ``token`` for
    ``machine`` over gRPC (the worker's check-in); or, with no token or when gRPC is not
    reached, answering as georeg over a trusted HTTPS, to tell why."""
    name = f"coordinator {url}"
    try:
        tls, pem, context = _reachable(url, ca)
    except _UnusableError as exc:
        return Finding(name, False, *exc.args)
    refused = None
    if token is not None:
        refused = _check_in(url, token, pem, machine, timeout)
        if refused is None:
            return Finding(name, True, f"took {machine}'s worker token")
        if refused[1]:  # the coordinator itself refused the token
            return Finding(name, False, *refused)
    # No token, or gRPC not reached: is it georeg at all? (Plain http names a local
    # coordinator's gRPC port, with no web API.)
    if tls and (bad := _health(url, context, timeout)) is not None:
        return Finding(name, False, *bad)
    if refused is None:
        return Finding(name, True, "answers as a georeg coordinator (no token to check)")
    return Finding(name, False, f"HTTPS answers, but gRPC does not ({refused[0]})",
                   "the site's NGINX must pass gRPC to georeg for this host (HTTP/2, "
                   "grpc_pass; the runbook's NGINX settings)")  # fmt: skip


def _reachable(url: str, ca: Path | None) -> tuple[bool, bytes | None, ssl.SSLContext]:
    """Whether ``url`` is TLS, the CA's PEM and a context that trusts it; or
    :class:`_UnusableError`: a malformed address, an unknown name, a CA that is no PEM."""
    from georeg.jobs.remote import coordinator_target  # noqa: PLC0415 (gRPC)

    try:
        target, tls = coordinator_target(url)
    except ValueError as exc:
        raise _UnusableError(str(exc), "give the address users open georeg at: "
                             "https://HOST[:PORT]") from None  # fmt: skip
    host = target.rpartition(":")[0].strip("[]")
    try:
        socket.getaddrinfo(host, None)
    except OSError:
        raise _UnusableError(f"the name {host} is not known on this machine",
                             "check the address's spelling, and this machine's "
                             "DNS") from None  # fmt: skip
    try:
        pem = None if ca is None else ca.read_bytes()
        context = ssl.create_default_context(cadata=None if pem is None else pem.decode("ascii"))
    except (OSError, ValueError, ssl.SSLError) as exc:
        raise _UnusableError(f"the CA certificate {ca} cannot be used ({exc})",
                             "give the site's CA certificate as a PEM file") from None  # fmt: skip
    return tls, pem, context


def _health(url: str, context: ssl.SSLContext, timeout: float) -> tuple[str, str] | None:
    """None when ``url``'s ``/health`` answers as a georeg coordinator; else what was seen
    and what to do."""
    where = url.rstrip("/") + "/health"
    wrong = "check the address: it is georeg's own host name at the site's NGINX"
    try:
        with urllib.request.urlopen(where, timeout=timeout, context=context) as r:  # noqa: S310 (https only, checked above)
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


def _check_in(url: str, token: str, ca: bytes | None, machine: str,
              timeout: float) -> tuple[str, str] | None:  # fmt: skip
    """The worker's node report over gRPC, as the running worker sends it. None when it
    was taken; else what was seen and, when the coordinator refused the token, what to do
    ("" when gRPC was not reached)."""
    from georeg.jobs.nodes import Speeds, gather  # noqa: PLC0415
    from georeg.jobs.remote import RemoteError, RemoteQueue  # noqa: PLC0415 (gRPC)
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    queue = RemoteQueue(url, token, ca=ca, timeout=timeout)
    try:
        queue.report(gather(machine, StorageRoots({}), (), Speeds()))
    except (ConnectionError, RemoteError, ValueError) as exc:
        code = getattr(exc, "code", "")
        if code == "PERMISSION_DENIED":
            return (f"the coordinator refused this machine ({exc})",
                    "the token was issued for another machine: give this worker that name "
                    "(--name), or ask for a token for this one")  # fmt: skip
        if code == "UNAUTHENTICATED":
            return (f"the coordinator refused this machine ({exc})",
                    "ask an administrator for this machine's worker token "
                    "(POST /admin/worker-tokens)")  # fmt: skip
        return str(exc), ""  # not reached, or not georeg's gRPC
    finally:
        queue.close()
    return None


# ------------------------------------------------------------------------------ GPU


def nvidia_gpus() -> int:
    """How many NVIDIA GPUs the machine holds, driver or not (Linux: the PCI devices;
    Windows: the display adapters); 0 where it cannot tell."""
    if sys.platform == "win32":  # pragma: no cover (Windows; its CI installs the MSI)
        return sum("nvidia" in line.lower() for line in _windows_adapters().splitlines())
    return pci_nvidia_gpus(Path("/sys/bus/pci/devices"))


def pci_nvidia_gpus(devices: Path) -> int:
    """The NVIDIA display and 3D controllers among the PCI ``devices`` (Linux sysfs)."""
    count = 0
    try:
        for dev in devices.iterdir():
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
    if best.kind is DeviceKind.CPU:  # only then is a GPU CUDA cannot use worth looking for
        return Gpu(nvidia_gpus(), "", mps=False)
    return Gpu(0, best.name if best.kind is DeviceKind.CUDA else "", best.kind is DeviceKind.MPS)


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
    """``folder`` is a folder this machine can list, within ``timeout``."""
    return shares([(name, folder)], timeout=timeout)[0]


def shares(named: Sequence[tuple[str, Path]], *, timeout: float = TIMEOUT_S) -> list[Finding]:
    """Each folder can be listed, all within one ``timeout``. An unreachable network share
    can hang a listing for minutes, so each is listed on a thread that does not hold the
    process up, and all at once."""
    seen: dict[int, str | OSError] = {}

    def listed(i: int, folder: Path) -> None:
        try:
            if not folder.is_dir():
                raise FileNotFoundError("not found, or not a folder")
            with os.scandir(folder) as entries:
                next(entries, None)
            free = _free(folder)
            seen[i] = f"{free} free" if free else "readable"
        except OSError as exc:
            seen[i] = exc

    threads = [threading.Thread(target=listed, args=(i, folder), daemon=True)
               for i, (_, folder) in enumerate(named)]  # fmt: skip
    for t in threads:
        t.start()
    deadline = time.monotonic() + timeout
    for t in threads:
        t.join(max(deadline - time.monotonic(), 0))
    out = []
    for i, (name, folder) in enumerate(named):
        check, result = f"share {name} ({folder})", seen.get(i)
        if result is None:
            out.append(Finding(check, False, f"did not answer in {timeout:g} s",
                               "check the share is up and reachable from here"))  # fmt: skip
        elif isinstance(result, OSError):
            out.append(Finding(check, False, f"cannot be listed ({result.strerror or result})",
                               "check the path, that the share is mounted, and that the "
                               "service's account may read it"))  # fmt: skip
        else:
            out.append(Finding(check, True, result))
    return out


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


def findings(command: str, args: argparse.Namespace) -> Iterator[Finding]:
    """The checks for a service started as ``georeg COMMAND`` with ``args``."""
    if command == "worker":
        yield from _coordinators(args)
        resources, height = args.resource, None
    else:
        if args.ad_config is not None:
            yield directory(args.ad_config)
        resources, height = args.workers, args.height
    if command == "worker" or resources is not None:  # tasks run on this machine
        yield gpu(_want(resources), gpu_seen())
    yield from _shares(args.root, height)


def _coordinators(args: argparse.Namespace) -> Iterator[Finding]:
    """Each coordinator a worker names. With several (a site's standbys), one that fails
    while another passed is a warning: the worker goes on to the next it can reach."""
    from georeg.jobs.remote import read_token  # noqa: PLC0415 (gRPC)

    token = None
    if args.token_file is not None:
        try:
            token = read_token(args.token_file)
        except (OSError, ValueError) as exc:
            yield Finding("worker token", False, f"{args.token_file}: {exc}",
                          "give the worker token an administrator issued for this machine "
                          "(POST /admin/worker-tokens)")  # fmt: skip
    found = [coordinator(url, token, args.ca_file, args.name) for url in args.coordinator or ()]
    if any(f.ok for f in found):
        found = [f if f.ok else Finding(f.check, True, f"not reached now: {f.detail}", f.fix,
                                        warning=True) for f in found]  # fmt: skip
    yield from found


def _shares(items: Sequence[str], height: Path | None) -> Iterator[Finding]:
    from georeg.jobs.storage import StorageError, StorageRoots  # noqa: PLC0415

    try:
        roots = StorageRoots.parse(items)
    except StorageError as exc:
        yield Finding(
            "shares", False, str(exc), "give each share once, as NAME=FOLDER with a full path"
        )
        return
    named = [(name, roots.folder(name)) for name in roots.names]
    if height is not None:
        from georeg.connectors.height import HeightConfig  # noqa: PLC0415

        try:
            config = HeightConfig.model_validate_json(height.read_bytes())
            named += [(f"heights {f.name}", roots.resolve(f.folder)) for f in config.folders]
        except (OSError, ValueError) as exc:  # pydantic's and the roots' errors among them
            yield Finding("heights", False, f"{height}: {exc}",
                          "fix the height settings; each folder names one of the "
                          "shares")  # fmt: skip
    yield from shares(named)


def summary(found: Sequence[Finding]) -> str:
    """One line a check, and what to do under each that failed (plain ASCII: installers'
    logs are not always UTF-8)."""
    lines = []
    for f in found:
        lines.append(f"{'FAIL' if not f.ok else 'WARN' if f.warning else 'ok  '}  {f.check}: "
                     f"{f.detail}")  # fmt: skip
        if f.fix:
            lines.append(f"      fix: {f.fix}")
    failed = sum(not f.ok for f in found)
    lines.append(f"{len(found) - failed} passed, {failed} failed")
    return "\n".join(lines)


def as_json(found: Sequence[Finding]) -> str:
    return json.dumps({"passed": passed(found),
                       "checks": [asdict(f) for f in found]}, indent=1)  # fmt: skip


__all__ = ["Finding", "Gpu", "as_json", "coordinator", "directory", "findings", "gpu",
           "gpu_seen", "nvidia_gpus", "passed", "pci_nvidia_gpus", "share", "shares",
           "summary"]  # fmt: skip
