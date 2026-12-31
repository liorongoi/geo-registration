"""A certificate of georeg's own, for a server whose site gives it none (ADR 0022).

It is self-signed, so a browser warns until the certificate is trusted on that computer; the
connection is encrypted either way. It names every name and address the server is reached
by, and is made again when one is added or its end is near, so that people have to trust it
again only then.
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
#: Made again when fewer days than this are left.
RENEW_DAYS: Final = 60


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


def own_certificate(cert: Path, key: Path, names: Iterable[str], *,
                    now: dt.datetime | None = None) -> bool:  # fmt: skip
    """Make the certificate ``cert`` and its ``key`` for ``names`` (host names and IP
    addresses, the first one its title), unless the ones there still serve; whether it did."""
    now = now or dt.datetime.now(dt.UTC)
    listed = list(dict.fromkeys(names))
    wanted = [_name(n) for n in listed]
    if cert.exists() and key.exists():
        try:
            was = x509.load_pem_x509_certificate(cert.read_bytes())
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
    write_private(key, pem.decode())
    write_private(cert, made.public_bytes(serialization.Encoding.PEM).decode())
    return True


def check_pair(cert: Path, key: Path) -> None:
    """ValueError unless ``cert`` (a PEM chain) and ``key`` belong together and can serve."""
    try:
        # A key with a password would wait for someone to type it: give none.
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key, password=lambda: b"")
        left = x509.load_pem_x509_certificate(cert.read_bytes()).not_valid_after_utc
    except (ValueError, OSError) as exc:  # ssl.SSLError is an OSError
        why = f"the certificate {cert} and the key {key} cannot be used together ({exc})"
        raise ValueError(f"{why}: give PEM files, the key without a password") from None
    if left <= dt.datetime.now(dt.UTC):
        raise ValueError(f"the certificate {cert} ended on {left:%d %b %Y}")


def fingerprint(cert: Path) -> str:
    """The SHA-256 fingerprint, as browsers show it."""
    made = x509.load_pem_x509_certificate(cert.read_bytes())
    return made.fingerprint(hashes.SHA256()).hex(":").upper()


__all__ = ["DAYS", "RENEW_DAYS", "check_pair", "fingerprint", "own_certificate"]
