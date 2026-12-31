"""Sign-in for the coordinator (SRS NFR-SEC-001, NFR-SEC-002).

Users sign in with their Active Directory name and password, checked by a bind to the
directory (:class:`Directory`; the LDAPS client is in :mod:`georeg.coordinator.ldap`), or
with an account of georeg's own (:mod:`georeg.coordinator.accounts`). One
local administrator account, kept in a file as a scrypt hash, works without the directory,
for setup and recovery (:class:`LocalAdmin`). A sign-in opens a session (:class:`Sessions`):
a random token in an HttpOnly cookie, kept only as its SHA-256 here, ended after
:data:`IDLE_S` without a request or :data:`MAX_S` in all.

No password is ever kept, logged or compared other than through the directory's bind or
a local hash.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from georeg.qa.report import atomic_write

#: A session ends after this long without a request, seconds.
IDLE_S: Final = 30 * 60
#: A session ends this long after sign-in whatever happens, seconds.
MAX_S: Final = 12 * 60 * 60
#: The local administrator's user name.
LOCAL_ADMIN: Final = "georeg-admin"
#: The cookie that carries the session.
COOKIE: Final = "georeg_session"
#: The longest name or password accepted, characters (AD allows 256 for a password).
MAX_INPUT: Final = 256
#: The shortest password georeg's own accounts may have, characters.
MIN_PASSWORD: Final = 12

# scrypt at OWASP's suggested cost: 2^17 rounds, block size 8, about 128 MB and 0.3 s.
_N, _R, _P = 1 << 17, 8, 1
_MAXMEM: Final = 256 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class User:
    """A signed-in user: ``name`` the account name (the job owner), ``display`` the name
    the screen shows, ``admin`` whether they manage connectors and nodes."""

    name: str
    display: str
    admin: bool = False


class Directory(Protocol):
    """Where users' passwords are checked: the company AD, or a stand-in in tests."""

    def authenticate(self, name: str, password: str) -> User | None:
        """The user, when ``password`` is theirs and they may use the app; else None."""
        ...


def _hash(password: str, salt: bytes, n: int = _N, r: int = _R, p: int = _P) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=_MAXMEM)


def password_hash(password: str) -> str:
    """``password`` as a salted scrypt hash. ValueError when it is too short or too long."""
    if not MIN_PASSWORD <= len(password) <= MAX_INPUT:
        raise ValueError(f"the password must be {MIN_PASSWORD} to {MAX_INPUT} characters")
    salt = secrets.token_bytes(16)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${_hash(password, salt).hex()}"


def check_password(password: str, kept: str) -> bool:
    """Whether ``password`` is the one :func:`password_hash` made ``kept`` from."""
    try:
        kind, n, r, p, salt, want = kept.strip().split("$")
        if kind != "scrypt":
            return False
        got = _hash(password, bytes.fromhex(salt), int(n), int(r), int(p))
        return hmac.compare_digest(got, bytes.fromhex(want))
    except ValueError:
        return False


def write_private(path: Path, text: str) -> None:
    """Write ``text`` to ``path``, whole or not at all, readable by this account only."""

    def private(tmp: Path) -> None:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w",
                       encoding="utf-8") as f:  # fmt: skip
            f.write(text)

    atomic_write(path, private, durable=True)


def set_admin_password(path: Path, password: str) -> None:
    """Keep the local administrator's password at ``path`` as a salted scrypt hash, readable
    by this account only."""
    write_private(path, password_hash(password) + "\n")


#: A hash no password has, checked for a name that is not there, so that it takes as long.
NO_PASSWORD: Final = f"scrypt${_N}${_R}${_P}${'00' * 16}${'00' * 64}"


class LocalAdmin:
    """The local administrator account, checked against the hash
    :func:`set_admin_password` wrote; no account when the file is missing."""

    def __init__(self, path: Path | None) -> None:
        self.path = path

    def authenticate(self, name: str, password: str) -> User | None:
        if name != LOCAL_ADMIN or self.path is None or not self.path.is_file():
            return None
        try:
            kept = self.path.read_text(encoding="ascii")
        except (OSError, ValueError):
            return None
        if not check_password(password, kept):
            return None
        return User(LOCAL_ADMIN, "Local administrator", admin=True)

    def change(self, name: str, *, password: str) -> bool:
        """A new password for the account; whether it is this one, and kept here."""
        if name != LOCAL_ADMIN or self.path is None:
            return False
        set_admin_password(self.path, password)
        return True


class SignIn:
    """Checks a name and password: the local administrator first, then the directory."""

    def __init__(self, directory: Directory | None, admin: LocalAdmin) -> None:
        self.directory = directory
        self.admin = admin

    def __call__(self, name: str, password: str) -> User | None:
        if not name or not password or len(name) > MAX_INPUT or len(password) > MAX_INPUT:
            return None
        if name == LOCAL_ADMIN:  # never sent to the directory
            return self.admin.authenticate(name, password)
        return None if self.directory is None else self.directory.authenticate(name, password)


@dataclass(slots=True)
class _Session:
    user: User
    started: float
    seen: float

    def expired(self, now: float) -> bool:
        return now - self.seen > IDLE_S or now - self.started > MAX_S


#: Sign-in attempts checked at once (each local one costs scrypt's 128 MB), and how many
#: failures a name may have in :data:`FAILED_WINDOW_S` before it must wait that long.
CHECKS_AT_ONCE: Final = 4
MAX_FAILED: Final = 5
FAILED_WINDOW_S: Final = 15 * 60


class Throttle:
    """Limits sign-in attempts: a few checked at once, and a name refused for a while
    after :data:`MAX_FAILED` failures (guessing, or an AD account locked out by them)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._failed: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self.checks = threading.BoundedSemaphore(CHECKS_AT_ONCE)

    def blocked(self, name: str) -> bool:
        now, key = self._clock(), name.lower()
        with self._lock:
            recent = [t for t in self._failed.get(key, []) if now - t < FAILED_WINDOW_S]
            if recent:
                self._failed[key] = recent
            else:
                self._failed.pop(key, None)
            return len(recent) >= MAX_FAILED

    def failed(self, name: str) -> None:
        with self._lock:
            self._failed.setdefault(name.lower(), []).append(self._clock())

    def passed(self, name: str) -> None:
        with self._lock:
            self._failed.pop(name.lower(), None)


class Sessions:
    """Open sessions, by the SHA-256 of their token. In memory: a coordinator restart signs
    everyone out."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._by_key: dict[bytes, _Session] = {}
        self._ended: dict[str, int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(token: str) -> bytes:
        return hashlib.sha256(token.encode()).digest()

    def ended(self, name: str) -> int:
        """How often the sessions of the user ``name`` were ended (:meth:`close_user`)."""
        with self._lock:
            return self._ended.get(name, 0)

    def open(self, user: User, ended: int | None = None) -> str | None:
        """A new session for ``user``; its token. None when the user's sessions were ended
        since they were ``ended`` times: the password was checked against an account that
        has changed or gone since."""
        token = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            if ended is not None and ended != self._ended.get(user.name, 0):
                return None
            self._sweep(now)
            self._by_key[self._key(token)] = _Session(user, now, now)
        return token

    def user(self, token: str | None, *, touch: bool = True) -> User | None:
        """The session's user, when it is open; marks it used unless not ``touch`` (a
        page's background requests, which are not the user at work)."""
        if not token or len(token) > 100:
            return None
        now, key = self._clock(), self._key(token)
        with self._lock:
            s = self._by_key.get(key)
            if s is None:
                return None
            if s.expired(now):
                del self._by_key[key]
                return None
            if touch:
                s.seen = now
            return s.user

    def close(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._by_key.pop(self._key(token), None)

    def close_user(self, name: str, *, but: str | None = None) -> None:
        """End every session of the user ``name``, except the one of the token ``but``."""
        keep = None if but is None else self._key(but)
        with self._lock:
            self._ended[name] = self._ended.get(name, 0) + 1
            for key in [k for k, s in self._by_key.items()
                        if s.user.name == name and k != keep]:  # fmt: skip
                del self._by_key[key]

    def _sweep(self, now: float) -> None:
        for key in [k for k, s in self._by_key.items() if s.expired(now)]:
            del self._by_key[key]


__all__ = ["COOKIE", "IDLE_S", "LOCAL_ADMIN", "MAX_S", "MIN_PASSWORD", "NO_PASSWORD", "Directory",
           "LocalAdmin", "Sessions", "SignIn", "Throttle", "User", "check_password",
           "password_hash", "set_admin_password", "write_private"]  # fmt: skip
