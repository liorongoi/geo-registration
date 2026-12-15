"""Access tokens for agents on the MCP endpoint (SRS FR-MCP-005, FR-XFM-007).

A signed-in user asks the app for a token and gives it to their agent; the agent sends it
as ``Authorization: Bearer <token>`` and acts as that user (FR-MCP-002). The token is
shown once: only its SHA-256 is kept, beside its owner, the name the user gave it and its
end. A token ends on its date, or earlier when its owner or an administrator removes it.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Annotated, Final, Protocol

from pydantic import BaseModel, ConfigDict, Field

from georeg.coordinator.auth import User

if TYPE_CHECKING:
    import pg8000.native

#: Every token starts with this, so a leaked one is easy to find in a scan.
PREFIX: Final = "grt_"
MAX_DAYS: Final = 90
#: The most live tokens one user may hold.
MAX_PER_OWNER: Final = 20
_DAY_S: Final = 86_400


class TokenIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: What the token is for, as the list shows it (for example the agent's name).
    name: Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f\x7f]+$")]
    days: Annotated[int, Field(ge=1, le=MAX_DAYS)] = 30


@dataclass(frozen=True, slots=True)
class McpToken:
    id: str
    sha256: str
    owner: str
    display: str
    name: str
    created_at: float
    expires_at: float

    def view(self) -> dict[str, object]:
        """What the API shows: never the hash."""
        return {"id": self.id, "owner": self.owner, "name": self.name,
                "created_at": self.created_at, "expires_at": self.expires_at}  # fmt: skip

    @property
    def user(self) -> User:
        """Who the agent acts as: its owner, never with administrator rights, even an
        administrator's token (Lior, 14 Dec 2026)."""
        return User(self.owner, self.display)


class TokenStore(Protocol):
    def add(self, token: McpToken, *, now: float) -> None:
        """Keep ``token``; ValueError when its owner already holds :data:`MAX_PER_OWNER`
        live ones."""
        ...

    def find(self, sha256: str) -> McpToken | None: ...

    def tokens(self, owner: str | None) -> list[McpToken]:
        """``owner``'s tokens (everyone's for None), newest first."""
        ...

    def remove(self, token_id: str) -> bool: ...


def _full() -> ValueError:
    return ValueError(f"you hold {MAX_PER_OWNER} tokens: remove one first")


class MemoryTokenStore:
    def __init__(self) -> None:
        self._by_id: dict[str, McpToken] = {}
        self._by_sha: dict[str, McpToken] = {}
        self._lock = threading.Lock()

    def add(self, token: McpToken, *, now: float) -> None:
        with self._lock:
            live = [t for t in self._by_id.values()
                    if t.owner == token.owner and t.expires_at > now]  # fmt: skip
            if len(live) >= MAX_PER_OWNER:
                raise _full()
            self._by_id[token.id] = self._by_sha[token.sha256] = token

    def find(self, sha256: str) -> McpToken | None:
        with self._lock:
            return self._by_sha.get(sha256)

    def tokens(self, owner: str | None) -> list[McpToken]:
        with self._lock:
            found = [t for t in self._by_id.values() if owner is None or t.owner == owner]
        return sorted(found, key=lambda t: -t.created_at)

    def remove(self, token_id: str) -> bool:
        with self._lock:
            token = self._by_id.pop(token_id, None)
            if token is None:
                return False
            del self._by_sha[token.sha256]
            return True


_TABLE: Final = (
    "CREATE TABLE IF NOT EXISTS {t} (id text PRIMARY KEY, sha256 text UNIQUE NOT NULL, "
    "owner text NOT NULL, expires_at double precision NOT NULL, body jsonb NOT NULL)"
)
_LOCK: Final = "SELECT pg_advisory_xact_lock(7311, hashtext(:k))"


class PostgresTokenStore:
    """The store in the queue's database: ``<schema>.mcp_tokens``."""

    def __init__(self, connect: Callable[[], pg8000.native.Connection], schema: str) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._t = PgTable(connect, schema, "mcp_tokens", (_TABLE,))

    def add(self, token: McpToken, *, now: float) -> None:
        with self._t.transaction() as run:
            run(_LOCK, k=f"{self._t.schema}.{token.owner}")
            [[n]] = run("SELECT count(*) FROM {t} WHERE owner = :o AND expires_at > :n",
                        o=token.owner, n=now)  # fmt: skip
            if n >= MAX_PER_OWNER:
                raise _full()
            run("INSERT INTO {t} (id, sha256, owner, expires_at, body) "
                "VALUES (:i, :h, :o, :e, CAST(:b AS jsonb))", i=token.id, h=token.sha256,
                o=token.owner, e=token.expires_at, b=json.dumps(asdict(token)))  # fmt: skip

    def find(self, sha256: str) -> McpToken | None:
        rows = self._t.run("SELECT body FROM {t} WHERE sha256 = :h", read=True, h=sha256)
        return McpToken(**rows[0][0]) if rows else None

    def tokens(self, owner: str | None) -> list[McpToken]:
        if owner is None:
            rows = self._t.run("SELECT body FROM {t}", read=True)
        else:
            rows = self._t.run("SELECT body FROM {t} WHERE owner = :o", read=True, o=owner)
        return sorted((McpToken(**r[0]) for r in rows), key=lambda t: -t.created_at)

    def remove(self, token_id: str) -> bool:
        return bool(self._t.run("DELETE FROM {t} WHERE id = :i RETURNING id", i=token_id))

    def close(self) -> None:
        self._t.close()


def _digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


class Tokens:
    """Issues and checks tokens over ``store``."""

    def __init__(self, store: TokenStore, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self._clock = clock

    def issue(self, user: User, spec: TokenIn) -> tuple[str, McpToken]:
        """A new token for ``user``: the secret (shown once) and what is kept."""
        secret = PREFIX + secrets.token_urlsafe(32)
        now = self._clock()
        token = McpToken(uuid.uuid4().hex, _digest(secret), user.name, user.display,
                         spec.name, now, now + spec.days * _DAY_S)  # fmt: skip
        self.store.add(token, now=now)
        return secret, token

    def check(self, secret: str | None) -> McpToken | None:
        """The live token ``secret`` is; None for any other string."""
        if not secret or not secret.startswith(PREFIX) or len(secret) > 100:
            return None
        token = self.store.find(_digest(secret))
        if token is None or token.expires_at <= self._clock():
            return None
        return token


__all__ = ["MAX_DAYS", "PREFIX", "McpToken", "MemoryTokenStore", "PostgresTokenStore",
           "TokenIn", "TokenStore", "Tokens"]  # fmt: skip
