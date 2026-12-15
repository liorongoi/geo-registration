"""The install checks (SRS NFR-OPS-012): a wrong coordinator address, a missing GPU driver,
an unreachable share and AD out of reach are each caught and named, with what to do."""

from __future__ import annotations

import contextlib
import datetime as dt
import ipaddress
import json
import os
import socket
import ssl
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from georeg import cli, install_check
from georeg.audit import MemoryAuditLog
from georeg.coordinator.worker_tokens import MemoryWorkerTokenStore, WorkerTokens
from georeg.install_check import (
    Finding,
    Gpu,
    coordinator,
    directory,
    gpu,
    nvidia_gpus,
    pci_nvidia_gpus,
    share,
)
from georeg.jobs import MemoryOrchestrator
from georeg.jobs.nodes import MemoryNodeStore
from georeg.jobs.remote import WorkerService, serve_workers

x509 = pytest.importorskip("cryptography.x509")


# ------------------------------------------------------------------- certificates


@dataclass(frozen=True)
class Pki:
    ca: Path  # the site's CA (PEM)
    cert: Path  # the server's certificate, for localhost and 127.0.0.1, signed by the CA
    key: Path


@pytest.fixture(scope="module")
def pki(tmp_path_factory: pytest.TempPathFactory) -> Pki:
    from cryptography.hazmat.primitives import hashes, serialization  # noqa: PLC0415
    from cryptography.hazmat.primitives.asymmetric import ec  # noqa: PLC0415
    from cryptography.x509.oid import NameOID  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("pki")
    now = dt.datetime.now(dt.UTC)

    def name(cn: str) -> Any:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca = (x509.CertificateBuilder().subject_name(name("site CA")).issuer_name(name("site CA"))
          .public_key(ca_key.public_key()).serial_number(1)
          .not_valid_before(now - dt.timedelta(hours=1)).not_valid_after(now + dt.timedelta(days=1))
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False,
                                       key_encipherment=False, data_encipherment=False,
                                       key_agreement=False, key_cert_sign=True, crl_sign=True,
                                       encipher_only=False, decipher_only=False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
                         critical=False)
          .sign(ca_key, hashes.SHA256()))  # fmt: skip
    cert = (x509.CertificateBuilder().subject_name(name("localhost")).issuer_name(ca.subject)
            .public_key(key.public_key()).serial_number(2)
            .not_valid_before(now - dt.timedelta(hours=1))
            .not_valid_after(now + dt.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([
                x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                           critical=False)
            .sign(ca_key, hashes.SHA256()))  # fmt: skip
    pem = serialization.Encoding.PEM
    out = Pki(folder / "ca.pem", folder / "cert.pem", folder / "key.pem")
    out.ca.write_bytes(ca.public_bytes(pem))
    out.cert.write_bytes(cert.public_bytes(pem))
    out.key.write_bytes(key.private_bytes(pem, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))  # fmt: skip
    return out


def _tls(pki: Pki) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pki.cert, pki.key)
    return context


@pytest.fixture
def web(pki: Pki) -> Iterator[dict[str, Any]]:
    """An HTTPS server whose /health answers as ``answer["status"]``, ``answer["body"]``."""
    answer: dict[str, Any] = {"status": 200, "body": b'{"status": "ok", "role": "leader"}'}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(answer["status"])
            self.end_headers()
            self.wfile.write(answer["body"])

        def log_message(self, *a: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.socket = _tls(pki).wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    answer["url"] = f"https://localhost:{server.server_address[1]}"
    yield answer
    server.shutdown()
    server.server_close()


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ------------------------------------------------------------------- coordinator


@pytest.mark.parametrize(
    ("url", "detail", "fix"),
    [("georeg.example.org", "https://host[:port]", "https://HOST"),
     ("http://georeg.example.org", "plain http", "https://HOST"),
     ("https://georeg.invalid", "is not known", "DNS")],
)  # fmt: skip
def test_a_malformed_or_unknown_coordinator_address_is_named(url: str, detail: str,
                                                             fix: str) -> None:  # fmt: skip
    found = coordinator(url, None, None, "vm-01")
    assert not found.ok
    assert detail in found.detail
    assert fix in found.fix


def test_a_coordinator_is_checked_over_https(web: dict[str, Any], pki: Pki) -> None:
    found = coordinator(web["url"], None, pki.ca, "vm-01")
    assert found.ok, found
    untrusted = coordinator(web["url"], None, None, "vm-01")  # the site's CA not given
    assert not untrusted.ok
    assert "not trusted" in untrusted.detail
    assert "CA certificate" in untrusted.fix


@pytest.mark.parametrize(
    ("status", "body", "detail"),
    [(404, b"not here", "HTTP 404"),
     (200, b"<html>a web server</html>", "not as a georeg coordinator"),
     (200, b'{"status": "ok"}', "not as a georeg coordinator")],
)  # fmt: skip
def test_another_server_at_the_address_is_not_taken_for_georeg(
    web: dict[str, Any], pki: Pki, status: int, body: bytes, detail: str
) -> None:
    web.update(status=status, body=body)
    found = coordinator(web["url"], None, pki.ca, "vm-01")
    assert not found.ok
    assert detail in found.detail
    assert "georeg's own host name" in found.fix


def test_nothing_listening_is_named() -> None:
    found = coordinator(f"https://127.0.0.1:{_closed_port()}", None, None, "vm-01")
    assert not found.ok
    assert "nothing answers" in found.detail


@contextlib.contextmanager
def _coordinator(tls: tuple[bytes, bytes] | None = None) -> Iterator[
        tuple[int, WorkerTokens, MemoryNodeStore]]:  # fmt: skip
    """A coordinator's gRPC service on a free port (``tls``: serving TLS itself)."""
    tokens, nodes = WorkerTokens(MemoryWorkerTokenStore()), MemoryNodeStore()

    def machine(secret: str | None) -> str | None:
        token = tokens.check(secret)
        return None if token is None else token.machine

    service = WorkerService(MemoryOrchestrator(), machine, MemoryAuditLog(), nodes=nodes)
    server, port = serve_workers(service, "127.0.0.1:0", threads=2, tls=tls)
    try:
        yield port, tokens, nodes
    finally:
        server.stop(None)


@pytest.fixture
def grpc_site() -> Iterator[tuple[str, WorkerTokens, MemoryNodeStore]]:
    with _coordinator() as (port, tokens, nodes):
        yield f"http://127.0.0.1:{port}", tokens, nodes


@pytest.fixture
def grpc_tls_site(pki: Pki) -> Iterator[tuple[str, WorkerTokens]]:
    """A coordinator serving gRPC over TLS itself, with no web API (an OpenShift Route
    passing TLS through to it)."""
    with _coordinator((pki.cert.read_bytes(), pki.key.read_bytes())) as (port, tokens, _):
        yield f"https://localhost:{port}", tokens


def test_a_grpc_only_coordinator_is_checked_by_its_check_in(
    grpc_tls_site: tuple[str, WorkerTokens], pki: Pki
) -> None:
    url, tokens = grpc_tls_site
    secret, _ = tokens.issue("vm-01", "root")
    found = coordinator(url, secret, pki.ca, "vm-01")
    assert found.ok, found
    untrusted = coordinator(url, secret, None, "vm-01")  # gRPC fails; HTTPS tells why
    assert not untrusted.ok
    assert "not trusted" in untrusted.detail


def test_a_ca_file_that_cannot_be_used_is_named(tmp_path: Path) -> None:
    (tmp_path / "ca.pem").write_text("not a certificate")
    for ca in (tmp_path / "ca.pem", tmp_path / "missing.pem"):
        found = coordinator("https://localhost", None, ca, "vm-01")
        assert not found.ok
        assert "cannot be used" in found.detail
        assert "PEM" in found.fix


def test_the_worker_token_is_checked_in(
    grpc_site: tuple[str, WorkerTokens, MemoryNodeStore],
) -> None:
    url, tokens, nodes = grpc_site
    secret, _ = tokens.issue("vm-01", "root")
    found = coordinator(url, secret, None, "vm-01")
    assert found.ok, found
    assert "took vm-01's worker token" in found.detail
    assert [n.report.machine for n in nodes.nodes()] == ["vm-01"]  # listed for the admin

    wrong = coordinator(url, "not-a-token", None, "vm-01")
    assert not wrong.ok
    assert "worker token" in wrong.fix
    other = coordinator(url, secret, None, "vm-02")  # vm-01's token on vm-02
    assert not other.ok
    assert "another machine" in other.fix


def test_https_without_grpc_is_named(
    grpc_site: tuple[str, WorkerTokens, MemoryNodeStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    """NGINX that passes the web API but not gRPC: /health answers, the check-in cannot."""
    monkeypatch.setattr(install_check, "_health", lambda *a: None)
    url = f"https://127.0.0.1:{_closed_port()}"
    found = coordinator(url, "secret", None, "vm-01")
    assert not found.ok
    assert "gRPC does not" in found.detail
    assert "grpc_pass" in found.fix


# ---------------------------------------------------------------------------- GPU


@pytest.mark.parametrize(
    ("want", "seen", "ok", "says"),
    [("auto", Gpu(1, "NVIDIA L40S", mps=False), True, "CUDA uses NVIDIA L40S"),
     ("auto", Gpu(0, "", mps=True), True, "Apple GPU"),
     ("auto", Gpu(0, "", mps=False), True, "CPU tasks only"),
     ("cpu", Gpu(2, "", mps=False), True, "CPU tasks only"),  # a CPU pod on a GPU node
     ("auto", Gpu(2, "", mps=False), False, "2 NVIDIA GPU(s)"),  # the driver is missing
     ("gpu", Gpu(1, "", mps=False), False, "1 NVIDIA GPU(s)"),
     ("gpu", Gpu(0, "", mps=False), False, "no GPU that CUDA can use")],
)  # fmt: skip
def test_a_gpu_with_no_driver_is_caught(want: install_check.Want, seen: Gpu, ok: bool,
                                        says: str) -> None:  # fmt: skip
    found = gpu(want, seen)
    assert found.ok is ok
    assert says in found.detail
    assert ok or "NVIDIA driver" in found.fix


def test_nvidia_gpus_are_counted_from_the_pci_devices(tmp_path: Path) -> None:
    # Named as sysfs names them, less the colons (which Windows' folders cannot hold).
    for name, vendor, cls in (
        ("0000-01-00.0", "0x10de", "0x030200"),  # an NVIDIA 3D controller
        ("0000-02-00.0", "0x10de", "0x030000"),  # an NVIDIA display
        ("0000-02-00.1", "0x10de", "0x040300"),  # its audio
        ("0000-03-00.0", "0x1af4", "0x030000"),  # a virtual display
    ):
        dev = tmp_path / name
        dev.mkdir()
        (dev / "vendor").write_text(vendor + "\n")
        (dev / "class").write_text(cls + "\n")
    (tmp_path / "0000-04-00.0").mkdir()  # unreadable: skipped
    assert pci_nvidia_gpus(tmp_path) == 2
    assert pci_nvidia_gpus(tmp_path / "none") == 0
    assert nvidia_gpus() >= 0  # this machine's


def test_this_machines_gpu_is_seen() -> None:
    seen = install_check.gpu_seen()
    assert seen.nvidia >= 0
    assert not (seen.cuda and seen.mps)


# -------------------------------------------------------------------------- shares


def test_a_share_is_listed(tmp_path: Path) -> None:
    (tmp_path / "a.tif").write_bytes(b"")
    found = share("inputs", tmp_path)
    assert found.ok, found
    assert "free" in found.detail
    missing = share("heights", tmp_path / "not-mounted")
    assert not missing.ok
    assert "not found" in missing.detail
    assert "mounted" in missing.fix


def test_a_share_that_hangs_is_given_up_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.scandir

    def slow(path: Any) -> Any:
        time.sleep(0.5)
        return real(path)

    monkeypatch.setattr(install_check.os, "scandir", slow)
    found = share("inputs", tmp_path, timeout=0.05)
    assert not found.ok
    assert "did not answer in 0.05 s" in found.detail


# ------------------------------------------------------------------------------ AD


def _ad(tmp_path: Path, url: str, ca: Path | None = None) -> Path:
    path = tmp_path / "ad.json"
    path.write_text(json.dumps({"url": url, "domain": "corp.example", "base_dn": "dc=corp",
                                "users_group": "cn=users", "admins_group": "cn=admins",
                                **({"ca_file": str(ca)} if ca else {})}))  # fmt: skip
    return path


def test_ad_settings_that_cannot_be_used_are_named(tmp_path: Path) -> None:
    found = directory(_ad(tmp_path, "ldap://dc.corp.example"))
    assert not found.ok
    assert "must be ldaps://" in found.detail


def test_ad_out_of_reach_is_named(tmp_path: Path) -> None:
    found = directory(_ad(tmp_path, f"ldaps://127.0.0.1:{_closed_port()}"), timeout=2)
    assert not found.ok
    assert "cannot be reached over LDAPS" in found.detail
    assert "636" in found.fix


@pytest.fixture
def ldaps(pki: Pki) -> Iterator[int]:
    """A TLS listener (all the check needs of AD is its handshake)."""
    # Both of localhost's addresses (a Mac tries ::1 first), where the machine has both.
    if socket.has_dualstack_ipv6():
        listener = socket.create_server(("::", 0), family=socket.AF_INET6, dualstack_ipv6=True)
    else:
        listener = socket.create_server(("127.0.0.1", 0))
    context = _tls(pki)

    def accept() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with (conn, contextlib.suppress(OSError),  # an untrusted handshake ends here
                  context.wrap_socket(conn, server_side=True) as tls):  # fmt: skip
                tls.recv(1)

    threading.Thread(target=accept, daemon=True).start()
    yield int(listener.getsockname()[1])
    listener.close()


def test_ad_is_reached_over_ldaps(tmp_path: Path, pki: Pki, ldaps: int) -> None:
    found = directory(_ad(tmp_path, f"ldaps://localhost:{ldaps}", pki.ca), timeout=5)
    assert found.ok, found
    untrusted = directory(_ad(tmp_path, f"ldaps://localhost:{ldaps}"), timeout=5)
    assert not untrusted.ok
    assert "AD's CA certificate" in untrusted.fix


# --------------------------------------------------------------------- the command


def _no_gpu() -> Gpu:
    return Gpu(0, "", mps=False)


def test_check_takes_the_workers_own_arguments(
    grpc_site: tuple[str, WorkerTokens, MemoryNodeStore], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    url, tokens, _ = grpc_site
    secret, _ = tokens.issue("vm-01", "root")
    (tmp_path / "token.txt").write_text(secret + "\n")
    monkeypatch.setattr(install_check, "gpu_seen", _no_gpu)
    argv = ["check", "worker", "--coordinator", url, "--token-file", str(tmp_path / "token.txt"),
            "--name", "vm-01", "--resource", "cpu", "--root", f"inputs={tmp_path}"]  # fmt: skip
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "3 passed, 0 failed" in out

    assert cli.main([*argv, "--root", f"heights={tmp_path / 'gone'}"]) == 2
    out = capsys.readouterr().out
    assert "FAIL  share heights" in out
    assert "      fix: check the path" in out
    assert "3 passed, 1 failed" in out


def test_check_takes_the_coordinators_own_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(install_check, "gpu_seen", lambda: Gpu(1, "", mps=False))
    monkeypatch.setattr(install_check, "directory",
                        lambda path: Finding("AD", True, f"read {path.name}"))  # fmt: skip
    (tmp_path / "dem").mkdir()
    height = tmp_path / "height.json"
    height.write_text(json.dumps({"folders": [
        {"name": "glo30", "folder": "share:dem", "datum": "ellipsoid"}]}))  # fmt: skip
    argv = ["check", "--json", "serve", "--root", f"share={tmp_path}", "--height", str(height),
            "--ad-config", str(tmp_path / "ad.json")]  # fmt: skip
    assert cli.main(argv) == 0  # no workers here: the GPU is not checked
    report = json.loads(capsys.readouterr().out)
    assert report["passed"]
    assert [c["check"] for c in report["checks"]] == [
        "AD", f"share share ({tmp_path})", f"share heights glo30 ({tmp_path / 'dem'})"]  # fmt: skip

    assert cli.main([*argv, "--workers", "auto"]) == 2  # workers here: the driver is missing
    report = json.loads(capsys.readouterr().out)
    assert [c["check"] for c in report["checks"] if not c["ok"]] == ["GPU"]


def test_a_down_standby_is_a_warning_when_another_coordinator_answers(
    grpc_site: tuple[str, WorkerTokens, MemoryNodeStore], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    url, tokens, _ = grpc_site
    secret, _ = tokens.issue("vm-01", "root")
    (tmp_path / "token.txt").write_text(secret + "\n")
    monkeypatch.setattr(install_check, "gpu_seen", _no_gpu)
    down = f"http://127.0.0.1:{_closed_port()}"
    argv = ["check", "worker", "--coordinator", url, "--coordinator", down, "--token-file",
            str(tmp_path / "token.txt"), "--name", "vm-01"]  # fmt: skip
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert f"WARN  coordinator {down}: not reached now" in out
    alone = ["check", "worker", "--coordinator", down, "--token-file",
             str(tmp_path / "token.txt"), "--name", "vm-01"]  # fmt: skip
    assert cli.main(alone) == 2  # with no other: a failure


@pytest.mark.parametrize(
    ("argv", "check", "says"),
    [(["worker", "--coordinator", "https://localhost", "--token-file", "{tmp}/none.txt"],
      "worker token", "none.txt"),
     (["worker", "--root", "nameless"], "shares", "name=folder"),
     (["serve", "--root", "dem={tmp}", "--height", "{tmp}/none.json"], "heights", "none.json"),
     (["serve", "--root", "dem={tmp}", "--height", "{tmp}/other.json"], "heights", "other")],
)  # fmt: skip
def test_unusable_settings_are_findings_not_tracebacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    *, argv: list[str], check: str, says: str,
) -> None:  # fmt: skip
    monkeypatch.setattr(install_check, "gpu_seen", _no_gpu)
    (tmp_path / "other.json").write_text(json.dumps({"folders": [
        {"name": "glo30", "folder": "other:dem", "datum": "ellipsoid"}]}))  # fmt: skip
    argv = [a.replace("{tmp}", str(tmp_path)) for a in argv]
    assert cli.main(["check", "--json", *argv]) == 2
    failed = [c for c in json.loads(capsys.readouterr().out)["checks"] if not c["ok"]]
    assert failed[0]["check"] == check
    assert says in failed[0]["detail"]
