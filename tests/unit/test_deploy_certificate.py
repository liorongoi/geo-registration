"""The server's own certificate (georeg.deploy.certificate, ADR 0022)."""

from __future__ import annotations

import datetime as dt
import socket
import ssl
import threading
from pathlib import Path

import pytest
from cryptography import x509

from georeg.deploy.certificate import DAYS, RENEW_DAYS, check_pair, fingerprint, own_certificate


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "a.crt", tmp_path / "a.key"


def test_a_client_that_trusts_it_connects_by_every_name(pair: tuple[Path, Path]) -> None:
    assert own_certificate(*pair, ["gpu1.example.test", "192.0.2.7", "localhost"])
    assert pair[1].stat().st_mode & 0o077 == 0
    check_pair(*pair)
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(*pair)
    client = ssl.create_default_context(cafile=str(pair[0]))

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


def test_it_is_made_again_only_when_it_must(pair: tuple[Path, Path]) -> None:
    own_certificate(*pair, ["a.test", "192.0.2.7"])
    first = fingerprint(pair[0])
    assert not own_certificate(*pair, ["a.test"])  # an address that went away
    assert fingerprint(pair[0]) == first
    assert own_certificate(*pair, ["a.test", "192.0.2.8"])  # a new one
    late = dt.datetime.now(dt.UTC) + dt.timedelta(days=DAYS - RENEW_DAYS)
    assert own_certificate(*pair, ["a.test"], now=late)
    pair[0].write_text("broken")
    assert own_certificate(*pair, ["a.test"])
    made = x509.load_pem_x509_certificate(pair[0].read_bytes())
    assert (made.not_valid_after_utc - made.not_valid_before_utc).days <= DAYS


def test_a_pair_that_cannot_serve_is_refused(pair: tuple[Path, Path], tmp_path: Path) -> None:
    own_certificate(*pair, ["a.test"])
    other = tmp_path / "b.crt", tmp_path / "b.key"
    own_certificate(*other, ["a.test"], now=dt.datetime(2020, 1, 1, tzinfo=dt.UTC))
    with pytest.raises(ValueError, match="cannot be used together"):
        check_pair(pair[0], other[1])
    with pytest.raises(ValueError, match="ended on"):
        check_pair(*other)
