"""Saved connections (SRS FR-CON-002 to 007): map services an administrator configured
once, offered to users by name.

A connection is kept as JSON in which every secret (password, token, client secret and
every add-on value, since add-ons often carry an API key) is sealed by a
:class:`~georeg.connectors.vault.Vault`. Secrets are never shown again after entry:
:func:`public_view` replaces each with :data:`HIDDEN`, and sending :data:`HIDDEN` back
on a change keeps the stored value, so an administrator can edit a connection without
typing its password again. The view also shows the combined request URL with the
secrets hidden (``https://user:**********@host/path?key=**********``).

The store sits beside the queue, in PostgreSQL; a coordinator without a database keeps the
connections in a file of its own (:mod:`georeg.localfile`).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Final, Protocol
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

from pydantic import AnyHttpUrl, Field, SecretStr

from georeg.connectors.http import (
    SECRET_FIELDS,
    ApiKeyGrantAuth,
    BasicAuth,
    ClientCredentialsAuth,
    Connection,
    TokenAuth,
    _Model,
    auth_secrets,
    origin,
    redact,
)
from georeg.connectors.reference import ReferenceSource
from georeg.connectors.vault import Vault
from georeg.localfile import LocalFile

if TYPE_CHECKING:
    import pg8000.native

#: What a secret shows as, and what keeps the stored one when sent back.
HIDDEN: Final = "**********"
#: The most connections kept.
MAX_CONNECTIONS: Final = 500
#: Shown when a connection is saved, until an administrator acknowledges it (FR-CON-007).
TERMS_WARNING: Final = (
    "Some providers forbid automated analysis of their imagery or keeping copies of it. "
    "Check this service's terms: using it for matching, and caching what it serves, is "
    "your organization's responsibility."
)

Lonlat = tuple[
    Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)],
    Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)],
]


class SavedConnection(_Model):
    """A connection as an administrator saves it."""

    name: Annotated[str, Field(min_length=1, max_length=100, pattern=r"^\S(?:.*\S)?$")]
    source: ReferenceSource
    #: The provider's terms of use (FR-CON-007).
    terms_url: AnyHttpUrl | None = None
    #: Whether fetched areas may be kept as local COGs (FR-CON-008).
    cache_allowed: bool = True
    #: A point the service covers, where the connection test fetches its first tile; the
    #: layer's own extent when not given.
    test_point: Lonlat | None = None


@dataclass(frozen=True, slots=True)
class Kept:
    """A saved connection with its bookkeeping; ``body`` holds sealed secrets."""

    id: str
    body: dict[str, Any]
    created_at: float
    created_by: str
    changed_at: float
    changed_by: str
    terms_acknowledged_by: str | None
    terms_acknowledged_at: float | None


# ------------------------------------------------------------------- secrets


def _secret_paths(conn: dict[str, Any]) -> list[tuple[dict[str, Any], str, str]]:
    """(the dict holding it, its key, its name) of every secret in a connection's JSON."""
    found: list[tuple[dict[str, Any], str, str]] = []
    auth = conn.get("auth")
    if isinstance(auth, dict):
        found.extend((auth, k, k) for k in SECRET_FIELDS if isinstance(auth.get(k), str))
    add_ons = conn.get("add_ons")
    if isinstance(add_ons, dict):
        found.extend((add_ons, k, f"add_ons.{k}") for k in add_ons)
    return found


def _revealed(saved: SavedConnection) -> dict[str, Any]:
    """``saved`` as JSON with its secrets in clear (only ever sealed or sent)."""
    body = saved.model_dump(mode="json")
    for key, value in auth_secrets(saved.source.connection.auth).items():
        body["source"]["connection"]["auth"][key] = value.get_secret_value()
    return body


def seal(saved: SavedConnection, vault: Vault, cid: str) -> dict[str, Any]:
    """``saved`` as JSON for the store, each secret sealed and bound to ``cid``."""
    body = _revealed(saved)
    for holder, key, name in _secret_paths(body["source"]["connection"]):
        holder[key] = vault.seal(holder[key], f"{cid}/{name}")
    return body


def unseal(body: dict[str, Any], vault: Vault, cid: str) -> SavedConnection:
    """The connection :func:`seal` kept, with its secrets."""
    plain = copy.deepcopy(body)
    for holder, key, name in _secret_paths(plain["source"]["connection"]):
        holder[key] = vault.open(holder[key], f"{cid}/{name}")
    return SavedConnection.model_validate(plain)


def merge_hidden(new: SavedConnection, old: SavedConnection) -> SavedConnection:
    """``new`` with the secrets it hides taken from ``old`` (:func:`merge_secrets`)."""
    merged = merge_secrets(new.source.connection, old.source.connection)
    return new.model_copy(update={"source": new.source.model_copy(update={"connection": merged})})


def merge_secrets(conn: Connection, before: Connection) -> Connection:
    """``conn`` with each secret sent as :data:`HIDDEN` taken from ``before``: the
    password, token or client secret when the sign-in kind and identity are unchanged,
    and an add-on's value when ``before`` has that add-on. Nothing is kept for a service on
    another origin (scheme, host, port): a stored secret is never sent to a new host."""
    if not same_service(conn, before):
        before = before.model_copy(update={"add_ons": {}, "auth": None})
    add_ons = {k: before.add_ons.get(k, v) if v == HIDDEN else v for k, v in conn.add_ons.items()}
    if any(v == HIDDEN for v in add_ons.values()):
        raise ValueError("an add-on shown as hidden has no stored value: enter it")
    auth = conn.auth
    match auth, before.auth:
        case BasicAuth(), BasicAuth() if (
            auth.password.get_secret_value() == HIDDEN and auth.username == before.auth.username
        ):
            auth = auth.model_copy(update={"password": before.auth.password})
        case TokenAuth(), TokenAuth() if auth.token.get_secret_value() == HIDDEN:
            auth = auth.model_copy(update={"token": before.auth.token})
        case (ClientCredentialsAuth() | ApiKeyGrantAuth() as grant,
              ClientCredentialsAuth() | ApiKeyGrantAuth() as was) if (
            type(grant) is type(was)
            and (grant.token_url, grant.client_id) == (was.token_url, was.client_id)
        ):  # fmt: skip
            kept = auth_secrets(was)
            hidden = {
                k: kept[k] for k, v in auth_secrets(grant).items() if v.get_secret_value() == HIDDEN
            }
            auth = grant.model_copy(update=hidden)
        case _:
            pass
    if _hidden_in(auth_secrets(auth).values()):
        raise ValueError("the sign-in changed: enter its password, token or secret")
    return conn.model_copy(update={"add_ons": add_ons, "auth": auth})


def _hidden_in(secrets: Iterable[SecretStr]) -> bool:
    return any(v.get_secret_value() == HIDDEN for v in secrets)


def has_hidden(conn: Connection) -> bool:
    """Whether any secret of ``conn`` is sent as the :data:`HIDDEN` placeholder."""
    return _hidden_in(auth_secrets(conn.auth).values()) or HIDDEN in conn.add_ons.values()


def same_service(a: Connection, b: Connection) -> bool:
    """Whether two connections reach the same service (scheme, host and port, and the
    same other origins signed in to): the rule for keeping stored secrets and the terms
    acknowledgement across a change."""

    def where(c: Connection) -> tuple[object, frozenset[object]]:
        return origin(str(c.url)), frozenset(origin(str(u)) for u in c.signed_origins)

    return where(a) == where(b)


def public_view(kept: Kept) -> dict[str, Any]:
    """What an administrator sees: the connection with every secret :data:`HIDDEN`, the
    combined request URL with the secrets hidden, and its bookkeeping."""
    body = copy.deepcopy(kept.body)
    conn = body["source"]["connection"]
    for holder, key, _ in _secret_paths(conn):
        holder[key] = HIDDEN
    return {
        "id": kept.id,
        **body,
        "kind": body["source"]["layer"]["kind"],
        "request_url": combined_url(conn),
        "terms_warning": TERMS_WARNING,
        "terms_acknowledged": kept.terms_acknowledged_by is not None,
        "terms_acknowledged_by": kept.terms_acknowledged_by,
        "terms_acknowledged_at": kept.terms_acknowledged_at,
        "created_at": kept.created_at,
        "created_by": kept.created_by,
        "changed_at": kept.changed_at,
        "changed_by": kept.changed_by,
    }


def combined_url(conn: dict[str, Any]) -> str:
    """The URL every request starts from, with the user name, and the add-ons appended;
    the password and add-on values as they are in ``conn`` (hidden in a public view)."""
    p = urlsplit(redact(conn["url"]))
    auth = conn.get("auth") or {}
    netloc = p.netloc
    if auth.get("kind") == "basic":
        netloc = f"{quote(auth['username'], safe='')}:{auth['password']}@{netloc}"
    query = urlencode(conn.get("add_ons") or {}, safe="*")
    return urlunsplit((p.scheme, netloc, p.path, query, ""))


# --------------------------------------------------------------------- store


class ConnectionStore(Protocol):
    @property
    def lasting(self) -> bool:
        """Whether the connections outlast a restart."""
        ...

    def add(self, body: dict[str, Any], by: str, cid: str) -> None:
        """Keep a new connection under ``cid`` (from :func:`new_id`, already sealed)."""
        ...

    def all(self) -> list[Kept]:
        """Every connection, newest first."""
        ...

    def get(self, cid: str) -> Kept | None: ...

    def change(self, cid: str, body: dict[str, Any], by: str, *, reset_terms: bool) -> bool:
        """Replace a connection's body; with ``reset_terms`` (another service), the terms
        must be acknowledged again."""
        ...

    def acknowledge(self, cid: str, by: str) -> bool:
        """Record that ``by`` read the terms warning for this connection."""
        ...

    def remove(self, cid: str) -> bool: ...


def new_id() -> str:
    return uuid.uuid4().hex


def _name_taken(name: str) -> ValueError:
    return ValueError(f"a connection named {name!r} already exists")


def _full() -> ValueError:
    return ValueError(f"at most {MAX_CONNECTIONS} connections are kept")


def _check_name(kept: list[Kept], name: str, cid: str) -> None:
    if any(k.body["name"] == name and k.id != cid for k in kept):
        raise _name_taken(name)


class MemoryConnectionStore:
    """The store in memory: a restart empties it."""

    lasting = False

    def __init__(self, wall: Callable[[], float] = time.time) -> None:
        self._lock = threading.Lock()
        self._kept: dict[str, Kept] = {}
        self._wall = wall

    @contextlib.contextmanager
    def _open(self, *, write: bool = False) -> Iterator[dict[str, Kept]]:
        """The connections by ID, for one caller at a time; changed only with ``write``."""
        del write
        with self._lock:
            yield self._kept

    def add(self, body: dict[str, Any], by: str, cid: str) -> None:
        with self._open(write=True) as kept:
            if len(kept) >= MAX_CONNECTIONS:
                raise _full()
            _check_name(list(kept.values()), body["name"], cid)
            at = self._wall()
            kept[cid] = Kept(cid, copy.deepcopy(body), at, by, at, by, None, None)

    def all(self) -> list[Kept]:
        with self._open() as kept:
            return sorted(kept.values(), key=lambda k: k.created_at, reverse=True)

    def get(self, cid: str) -> Kept | None:
        with self._open() as kept:
            return kept.get(cid)

    def change(self, cid: str, body: dict[str, Any], by: str, *, reset_terms: bool) -> bool:
        with self._open(write=True) as kept:
            if (k := kept.get(cid)) is None:
                return False
            _check_name(list(kept.values()), body["name"], cid)
            k = dataclasses.replace(k, body=copy.deepcopy(body), changed_at=self._wall(),
                                    changed_by=by)  # fmt: skip
            if reset_terms:
                k = dataclasses.replace(k, terms_acknowledged_by=None, terms_acknowledged_at=None)
            kept[cid] = k
            return True

    def acknowledge(self, cid: str, by: str) -> bool:
        with self._open(write=True) as kept:
            if (k := kept.get(cid)) is None:
                return False
            kept[cid] = dataclasses.replace(k, terms_acknowledged_by=by,
                                                  terms_acknowledged_at=self._wall())  # fmt: skip
            return True

    def remove(self, cid: str) -> bool:
        with self._open(write=True) as kept:
            return kept.pop(cid, None) is not None


class LocalConnectionStore(MemoryConnectionStore):
    """The store of a coordinator without a database, in its own file."""

    lasting = True

    def __init__(self, file: LocalFile, wall: Callable[[], float] = time.time) -> None:
        super().__init__(wall)
        self._file = file

    @contextlib.contextmanager
    def _open(self, *, write: bool = False) -> Iterator[dict[str, Kept]]:
        with self._file.rows("connections", write=write) as rows:
            kept = {r["id"]: Kept(**r) for r in rows}
            yield kept
            rows[:] = [dataclasses.asdict(k) for k in kept.values()]


class PostgresConnectionStore:
    """The store in the queue's database, ``<schema>.connections``."""

    lasting = True

    def __init__(
        self,
        connect: Callable[[], pg8000.native.Connection],
        schema: str,
        wall: Callable[[], float] = time.time,
    ) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._db = PgTable(connect, schema, "connections", (_TABLE,))
        self._wall = wall

    def add(self, body: dict[str, Any], by: str, cid: str) -> None:
        with self._db.transaction() as run:
            run(_LOCK, k=f"georeg.connections.{self._db.schema}")
            [[n]] = run(_COUNT)
            if n >= MAX_CONNECTIONS:
                raise _full()
            if run(_NAMED, n=body["name"], i=cid):
                raise _name_taken(body["name"])
            at = self._wall()
            run(_INSERT, i=cid, b=json.dumps(body), t=at, by=by)

    def all(self) -> list[Kept]:
        return [_row(r) for r in self._db.run(_ALL, read=True)]

    def get(self, cid: str) -> Kept | None:
        rows = self._db.run(_ONE, read=True, i=cid)
        return _row(rows[0]) if rows else None

    def change(self, cid: str, body: dict[str, Any], by: str, *, reset_terms: bool) -> bool:
        with self._db.transaction() as run:
            run(_LOCK, k=f"georeg.connections.{self._db.schema}")
            if run(_NAMED, n=body["name"], i=cid):
                raise _name_taken(body["name"])
            return bool(run(_CHANGE, i=cid, b=json.dumps(body), t=self._wall(), by=by,
                            r=reset_terms))  # fmt: skip

    def acknowledge(self, cid: str, by: str) -> bool:
        return bool(self._db.run(_ACK, i=cid, by=by, t=self._wall()))

    def remove(self, cid: str) -> bool:
        return bool(self._db.run(_DELETE, i=cid))

    def close(self) -> None:
        self._db.close()


def _row(r: list[Any]) -> Kept:
    cid, body, created_at, created_by, changed_at, changed_by, ack_by, ack_at = r
    body = json.loads(body) if isinstance(body, str) else body
    return Kept(cid, body, created_at, created_by, changed_at, changed_by, ack_by, ack_at)


_TABLE = (
    "CREATE TABLE IF NOT EXISTS {t} (seq bigserial PRIMARY KEY, id text UNIQUE NOT NULL, "
    "body jsonb NOT NULL, created_at double precision NOT NULL, created_by text NOT NULL, "
    "changed_at double precision NOT NULL, changed_by text NOT NULL, "
    "terms_acknowledged_by text, terms_acknowledged_at double precision)"
)
_LOCK = "SELECT pg_advisory_xact_lock(7309, hashtext(:k))"  # a class of its own
_COUNT = "SELECT count(*) FROM {t}"
_NAMED = "SELECT 1 FROM {t} WHERE body->>'name' = :n AND id <> :i"
_INSERT = ("INSERT INTO {t} (id, body, created_at, created_by, changed_at, changed_by) "
           "VALUES (:i, CAST(:b AS jsonb), :t, :by, :t, :by)")  # fmt: skip
_SELECT = ("SELECT id, body, created_at, created_by, changed_at, changed_by, "
           "terms_acknowledged_by, terms_acknowledged_at FROM {t}")  # fmt: skip
_ALL = _SELECT + " ORDER BY seq DESC"
_ONE = _SELECT + " WHERE id = :i"
_CHANGE = (
    "UPDATE {t} SET body = CAST(:b AS jsonb), changed_at = :t, changed_by = :by, "
    "terms_acknowledged_by = CASE WHEN CAST(:r AS boolean) THEN NULL "
    "ELSE terms_acknowledged_by END, "
    "terms_acknowledged_at = CASE WHEN CAST(:r AS boolean) THEN NULL "
    "ELSE terms_acknowledged_at END "
    "WHERE id = :i RETURNING id"
)
_ACK = ("UPDATE {t} SET terms_acknowledged_by = :by, terms_acknowledged_at = :t "
        "WHERE id = :i RETURNING id")  # fmt: skip
_DELETE = "DELETE FROM {t} WHERE id = :i RETURNING id"
