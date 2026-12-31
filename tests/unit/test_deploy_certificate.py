"""The server's own certificate (georeg.deploy.certificate, ADR 0022)."""

from __future__ import annotations

import datetime as dt
import os
import socket
import ssl
import threading
from pathlib import Path

import pytest
from cryptography import x509

from georeg.deploy.certificate import (
    DAYS,
    RENEW_DAYS,
    check_certificate,
    fingerprint,
    own_certificate,
)


@pytest.fixture
def file(tmp_path: Path) -> Path:
    return tmp_path / "a.pem"


def test_a_client_that_trusts_it_connects_by_every_name(file: Path) -> None:
    assert own_certificate(file, ["gpu1.example.test", "192.0.2.7", "localhost"])
    assert os.name != "posix" or file.stat().st_mode & 0o077 == 0
    check_certificate(file)
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(file)
    client = ssl.create_default_context(cafile=str(file))

    def greet(name: str) -> None:
        ours, theirs = socket.socketpair()

        def serve() -> None:
            try:
                server.wrap_socket(theirs, server_side=True).close()
            except OSError:
                theirs.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            client.wrap_socket(ours, server_hostname=name).close()
        finally:
            ours.close()
            thread.join()

    for name in ("gpu1.example.test", "192.0.2.7"):
        greet(name)
    with pytest.raises(ssl.SSLCertVerificationError):
        greet("other.example.test")


def test_it_is_made_again_only_when_it_must(file: Path) -> None:
    own_certificate(file, ["a.test", "192.0.2.7"])
    first = fingerprint(file)
    assert not own_certificate(file, ["a.test"])  # an address that went away
    assert fingerprint(file) == first
    assert own_certificate(file, ["a.test", "192.0.2.8"])  # a new one
    late = dt.datetime.now(dt.UTC) + dt.timedelta(days=DAYS - RENEW_DAYS)
    assert own_certificate(file, ["a.test"], now=late)
    file.write_text("broken")
    assert own_certificate(file, ["a.test"])
    made = x509.load_pem_x509_certificate(file.read_bytes())
    assert (made.not_valid_after_utc - made.not_valid_before_utc).days <= DAYS


def test_what_cannot_serve_is_refused(file: Path, tmp_path: Path) -> None:
    own_certificate(file, ["a.test"])
    other = tmp_path / "b.pem"
    own_certificate(other, ["a.test"], now=dt.datetime(2020, 1, 1, tzinfo=dt.UTC))
    mixed = tmp_path / "c.pem"
    key = "-----BEGIN PRIVATE KEY-----"
    mixed.write_text(file.read_text().split(key)[0] + key + other.read_text().split(key)[1])
    with pytest.raises(ValueError, match="cannot be used together"):
        check_certificate(mixed)
    with pytest.raises(ValueError, match="ended on"):
        check_certificate(other)
