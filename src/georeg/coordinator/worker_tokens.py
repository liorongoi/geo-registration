"""Tokens that let a worker machine reach the coordinator's queue (plan, Phase 5).

A worker on another machine does not log in to the database: it calls the coordinator
(:mod:`georeg.jobs.remote`) with a token an administrator issued for that machine. The
token names the machine, and the queue holds the worker to that name: a worker can claim,
renew and report only tasks under its own name, and read only the jobs whose tasks it
holds. The token is shown once; only its SHA-256 is kept. It lasts until an administrator
removes it (taking a machine out of the fleet), which reaches the workers within
:data:`CHECK_CACHE_S` seconds.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Annotated, Final, Protocol

from fastapi import FastAPI, HTTPException, Request, status
from fastapi import Path as PathParam
from pydantic import BaseModel, ConfigDict, Field

from georeg.audit import AuditLog
from georeg.coordinator.tokens import _digest

if TYPE_CHECKING:
    import pg8000.native

#: Every worker token starts with this, so a leaked one is easy to find in a scan.
PREFIX: Final = "gwk_"
#: The most worker tokens a site holds (a token per machine).
MAX_TOKENS: Final = 1000
#: How long a checked token is trusted without asking the store again, in seconds: so a
#: worker's heartbeats do not each read the database, and a removed token stops working
#: within this time.
CHECK_CACHE_S: Final = 30.0
#: A machine's name, as workers are named after it (``<machine>/gpu``, ``<machine>/cpu``).
MACHINE = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$"  # pydantic's pattern; checked with fullmatch
_MACHINE: Final = re.compile(MACHINE)


class WorkerTokenIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: The machine's name, as its workers give it (``georeg worker --name``).
    machine: Annotated[str, Field(pattern=MACHINE)]


@dataclass(frozen=True, slots=True)
class WorkerToken:
    id: str
    sha256: str
    machine: str
    created_by: str
    created_at: float

    def view(self) -> dict[str, object]:
        """What the API shows: never the hash."""
        return {k: v for k, v in asdict(self).items() if k != "sha256"}


class WorkerTokenStore(Protocol):
    def add(self, token: WorkerToken) -> None:
        """Keep ``token``; ValueError when the site holds :data:`MAX_TOKENS` already."""
        ...

    def find(self, sha256: str) -> WorkerToken | None: ...

    def tokens(self) -> list[WorkerToken]:
        """Every token, newest first."""
        ...

    def remove(self, token_id: str) -> bool: ...


def _full() -> ValueError:
    return ValueError(f"the site holds {MAX_TOKENS} worker tokens: remove one first")


class MemoryWorkerTokenStore:
    def __init__(self) -> None:
        self._by_sha: dict[str, WorkerToken] = {}  # found on every check; removed rarely
        self._lock = threading.Lock()

    def add(self, token: WorkerToken) -> None:
        with self._lock:
            if len(self._by_sha) >= MAX_TOKENS:
                raise _full()
            self._by_sha[token.sha256] = token

    def find(self, sha256: str) -> WorkerToken | None:
        with self._lock:
            return self._by_sha.get(sha256)

    def tokens(self) -> list[WorkerToken]:
        with self._lock:
            return sorted(self._by_sha.values(), key=lambda t: -t.created_at)

    def remove(self, token_id: str) -> bool:
        with self._lock:
            sha = next((h for h, t in self._by_sha.items() if t.id == token_id), None)
            return sha is not None and self._by_sha.pop(sha, None) is not None


_TABLE: Final = (
    "CREATE TABLE IF NOT EXISTS {t} (id text PRIMARY KEY, sha256 text UNIQUE NOT NULL, "
    "body jsonb NOT NULL)"
)
_LOCK: Final = "SELECT pg_advisory_xact_lock(7312, hashtext(:k))"


class PostgresWorkerTokenStore:
    """The store in the queue's database: ``<schema>.worker_tokens``."""

    def __init__(self, connect: Callable[[], pg8000.native.Connection], schema: str) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._t = PgTable(connect, schema, "worker_tokens", (_TABLE,))

    def add(self, token: WorkerToken) -> None:
        with self._t.transaction() as run:
            run(_LOCK, k=self._t.schema)
            [[n]] = run("SELECT count(*) FROM {t}")
            if n >= MAX_TOKENS:
                raise _full()
            run("INSERT INTO {t} (id, sha256, body) VALUES (:i, :h, CAST(:b AS jsonb))",
                i=token.id, h=token.sha256, b=json.dumps(asdict(token)))  # fmt: skip

    def find(self, sha256: str) -> WorkerToken | None:
        rows = self._t.run("SELECT body FROM {t} WHERE sha256 = :h", read=True, h=sha256)
        return WorkerToken(**rows[0][0]) if rows else None

    def tokens(self) -> list[WorkerToken]:
        rows = self._t.run("SELECT body FROM {t}", read=True)
        return sorted((WorkerToken(**r[0]) for r in rows), key=lambda t: -t.created_at)

    def remove(self, token_id: str) -> bool:
        return bool(self._t.run("DELETE FROM {t} WHERE id = :i RETURNING id", i=token_id))

    def close(self) -> None:
        self._t.close()


class WorkerTokens:
    """Issues and checks worker tokens over ``store``."""

    def __init__(
        self, store: WorkerTokenStore, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.store = store
        self._clock = clock
        self._checked: dict[str, tuple[float, WorkerToken | None]] = {}
        self._lock = threading.Lock()

    def issue(self, machine: str, by: str) -> tuple[str, WorkerToken]:
        """A new token for ``machine``: the secret (shown once) and what is kept."""
        if not _MACHINE.fullmatch(machine):
            raise ValueError(f"not a machine name: {machine!r}")
        secret = PREFIX + secrets.token_urlsafe(32)
        token = WorkerToken(uuid.uuid4().hex, _digest(secret), machine, by, time.time())
        self.store.add(token)
        return secret, token

    def remove(self, token_id: str) -> bool:
        """Remove a token; its workers are refused within :data:`CHECK_CACHE_S` seconds."""
        token = next((t for t in self.store.tokens() if t.id == token_id), None)
        if token is None or not self.store.remove(token_id):
            return False
        with self._lock:  # after the removal: a check meanwhile must not keep it
            self._checked.pop(token.sha256, None)
        return True

    def check(self, secret: str | None) -> WorkerToken | None:
        """The token ``secret`` is; None for any other string."""
        if not secret or not secret.startswith(PREFIX) or len(secret) > 100:
            return None
        sha = _digest(secret)
        now = self._clock()
        with self._lock:
            hit = self._checked.get(sha)
        if hit is not None and now - hit[0] < CHECK_CACHE_S:
            return hit[1]
        token = self.store.find(sha)
        with self._lock:
            if len(self._checked) > 4 * MAX_TOKENS:  # wrong guesses must not grow it for ever
                self._checked.clear()
            self._checked[sha] = (now, token)
        return token


def mount_worker_tokens(
    app: FastAPI,
    tokens: WorkerTokens,
    log: AuditLog,
    *,
    admin: Callable[[Request], str],
) -> None:
    """``/admin/worker-tokens``: an administrator issues, lists and removes the tokens of
    worker machines. ``admin`` returns the request's administrator, or raises 403."""

    @app.post("/admin/worker-tokens", status_code=status.HTTP_201_CREATED)
    def worker_token_issue(body: WorkerTokenIn, request: Request) -> dict[str, object]:
        """A new token, shown this once."""
        by = admin(request)
        try:
            secret, token = tokens.issue(body.machine, by)
        except ValueError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        log.record(by, "worker.token.issued", subject={"grant": token.id},
                   detail={"machine": token.machine})  # fmt: skip
        return {"token": secret, **token.view()}

    @app.get("/admin/worker-tokens")
    def worker_token_list(request: Request) -> list[dict[str, object]]:
        admin(request)
        return [t.view() for t in tokens.store.tokens()]

    @app.delete("/admin/worker-tokens/{token_id}", status_code=status.HTTP_204_NO_CONTENT)
    def worker_token_remove(token_id: Annotated[str, PathParam(pattern=r"^[0-9a-f]{32}$")],
                            request: Request) -> None:  # fmt: skip
        by = admin(request)
        if not tokens.remove(token_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no worker token {token_id}")
        log.record(by, "worker.token.removed", subject={"grant": token_id})


__all__ = ["MACHINE", "PREFIX", "MemoryWorkerTokenStore", "PostgresWorkerTokenStore",
           "WorkerToken", "WorkerTokenIn", "WorkerTokenStore", "WorkerTokens",
           "mount_worker_tokens"]  # fmt: skip
