"""Connector credentials encrypted at rest (SRS FR-CON-006).

A :class:`Vault` seals a secret with AES-256-GCM under a key kept in its own file, outside
the database, so a copy of the database (a backup, a replica) holds no usable password.
Each sealed value is bound to where it is kept (its connection and field) as associated
data, so a sealed value moved to another connection or field does not open.

The key file holds 32 random bytes in hex, readable by the coordinator's account only.
:func:`load_or_create_key` makes it on first use. Losing it loses the stored secrets (not
the connections): an administrator then enters the passwords again.
"""

from __future__ import annotations

import base64
import os
import secrets
from pathlib import Path
from typing import Final

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

#: Marks a sealed value and its format version.
PREFIX: Final = "sealed:v1:"
_KEY_BYTES: Final = 32
_NONCE_BYTES: Final = 12


class VaultError(RuntimeError):
    """A sealed value that does not open: another key, or moved or changed."""


def load_or_create_key(path: Path) -> bytes:
    """The key in ``path``, made (readable by this account only) when there is none."""
    if not path.exists():
        key = secrets.token_bytes(_KEY_BYTES)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written whole beside it, then linked in: never half a key, and never one that
        # replaces a key another process made meanwhile.
        tmp = path.with_name(f"{path.name}.{secrets.token_hex(6)}.tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="ascii") as f:
                f.write(key.hex() + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.link(tmp, path)
        except FileExistsError:
            pass  # another process made it first: read theirs
        else:
            return key
        finally:
            tmp.unlink(missing_ok=True)
    try:
        key = bytes.fromhex(path.read_text(encoding="ascii").strip())
    except (ValueError, UnicodeDecodeError):
        raise VaultError(
            f"{path} is not a georeg secret key: restore it from a backup, or move it "
            "away and enter the map services' passwords again"
        ) from None
    if len(key) != _KEY_BYTES:
        raise VaultError(
            f"{path} is not a georeg secret key: restore it from a backup, or move it "
            "away and enter the map services' passwords again"
        )
    return key


class Vault:
    """Seals and opens secrets with one key."""

    def __init__(self, key: bytes) -> None:
        if len(key) != _KEY_BYTES:
            raise ValueError("the key must be 32 bytes")
        self._aead = AESGCM(key)

    @classmethod
    def ephemeral(cls) -> Vault:
        """A vault whose key lives only in memory, for a store that does too."""
        return cls(secrets.token_bytes(_KEY_BYTES))

    def seal(self, secret: str, where: str) -> str:
        """``secret`` encrypted, bound to ``where`` (such as ``<connection>/password``)."""
        nonce = secrets.token_bytes(_NONCE_BYTES)
        box = self._aead.encrypt(nonce, secret.encode(), where.encode())
        return PREFIX + base64.urlsafe_b64encode(nonce + box).decode("ascii")

    def open(self, sealed: str, where: str) -> str:
        """The secret :meth:`seal` sealed at ``where``."""
        if not sealed.startswith(PREFIX):
            raise VaultError(f"{where}: not a sealed value")
        try:
            raw = base64.urlsafe_b64decode(sealed[len(PREFIX) :])
            plain = self._aead.decrypt(raw[:_NONCE_BYTES], raw[_NONCE_BYTES:], where.encode())
        except (ValueError, InvalidTag):
            raise VaultError(
                f"{where}: the stored secret does not open with this key; enter it again"
            ) from None
        return plain.decode()
