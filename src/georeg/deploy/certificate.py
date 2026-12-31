"""A certificate of georeg's own, for a server whose site gives it none (ADR 0022).

It is self-signed, so a browser warns until the certificate is trusted on that computer; the
connection is encrypted either way. It names every name and address the server is reached
by, and is made again when one is added or its end is near, so that people have to trust it
again only then.

A certificate and its key are one PEM file, so that a stop half way never leaves two that do
not belong together.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import ssl
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from georeg.coordinator.auth import write_private

#: The longest life Apple's systems accept, in days.
DAYS: Final = 825
#: Made again at a start when fewer days than this are left: as many as a server may run
#: with no restart.
RENEW_DAYS: Final = 365


def _name(text: str) -> x509.GeneralName:
    try:
        return x509.IPAddress(ipaddress.ip_address(text))
    except ValueError:
        return x509.DNSName(text)


def _names(cert: x509.Certificate) -> set[x509.GeneralName]:
    try:
        return set(cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value)
    except x509.ExtensionNotFound:
        return set()


def own_certificate(file: Path, names: Iterable[str], *, now: dt.datetime | None = None) -> bool:
    """Make the certificate and key in ``file`` for ``names`` (host names and IP addresses,
    the first one its title), unless the one there still serves; whether it did."""
    now = now or dt.datetime.now(dt.UTC)
    listed = list(dict.fromkeys(names))
    wanted = [_name(n) for n in listed]
    if file.exists():
        try:
            was = x509.load_pem_x509_certificate(file.read_bytes())
            left = was.not_valid_after_utc - now
            if set(wanted) <= _names(was) and left > dt.timedelta(days=RENEW_DAYS):
                return False
        except ValueError:
            pass  # not a certificate: made again
    private = ec.generate_private_key(ec.SECP256R1())
    title = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"georeg on {listed[0]}"[:64])])
    made = (
        x509.CertificateBuilder()
        .subject_name(title)
        .issuer_name(title)
        .public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))  # a computer whose clock is behind
        .not_valid_after(now + dt.timedelta(days=DAYS - 1))
        .add_extension(x509.SubjectAlternativeName(wanted), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(private, hashes.SHA256())
    )
    pem = private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())  # fmt: skip
    write_private(file, (made.public_bytes(serialization.Encoding.PEM) + pem).decode())
    return True


def check_certificate(file: Path) -> None:
    """ValueError unless the certificate (or chain) and the key in ``file`` can serve."""
    try:
        # A key with a password would wait for someone to type it: give none.
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(file, password=lambda: b"")
        left = x509.load_pem_x509_certificate(file.read_bytes()).not_valid_after_utc
    except (ValueError, OSError) as exc:  # ssl.SSLError is an OSError
        why = f"the certificate and its key cannot be used together ({exc})"
        raise ValueError(f"{why}: give PEM files, the key without a password") from None
    if left <= dt.datetime.now(dt.UTC):
        raise ValueError(f"the certificate ended on {left:%d %b %Y}")


def fingerprint(file: Path) -> str:
    """The SHA-256 fingerprint, as browsers show it."""
    made = x509.load_pem_x509_certificate(file.read_bytes())
    return made.fingerprint(hashes.SHA256()).hex(":").upper()


__all__ = ["DAYS", "RENEW_DAYS", "check_certificate", "fingerprint", "own_certificate"]
