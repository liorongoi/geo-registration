"""MCP client mode (SRS 11.1, FR-MCC-001 to 006): finished results sent to MCP servers
on the site's own network.

A *target* is an MCP server (Streamable HTTP), the bearer token it takes, the tool to call
and that tool's arguments: a JSON template whose placeholders are filled from each result
(Lior's default, 14 Dec 2026: the tool name and arguments are set per target). A target
names the result types it receives (corrected RPC, QA JSON, PDF report, image clip,
orthophoto clip) and whether they go as soon as each image passes verification
(``automatic``) or when a user presses Send (``on_demand``).

Analysts and administrators set targets up. An analyst's target receives that analyst's
own jobs; an administrator may set one for every user's jobs (Q28). Client mode is off
until the administrator names the internal networks targets may be on (``serve
--mcc-allow``): a target whose address is elsewhere is refused when it is saved and again
before every transfer, so nothing leaves the site (FR-MCC-003, Q25, Q16).

Each transfer is a *delivery*: one image of one job to one target. A failed one is tried
again later, up to :data:`MAX_ATTEMPTS` times; each attempt's outcome is kept, shown per
image and written to the audit log with the target, the files and the result (FR-MCC-006).

The arguments' placeholders (a string that is exactly one of these is replaced by its
value; the scalar ones are also replaced inside longer strings):

- ``{result}``: everything below in one object;
- ``{files}``: the result files, each ``{kind, name, path, mime_type, content_base64}``;
- ``{paths}``: the same files without their content, ``{kind, name, path}``, for a
  target that reads the shared storage itself;
- ``{job_id}``, ``{unit}``, ``{image}`` (the input image's stored path), ``{owner}``,
  ``{grade}``, ``{ce90_m}``, ``{provisional}``.
"""

from __future__ import annotations

import asyncio
import base64
import calendar
import ipaddress
import json
import logging
import re
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Protocol
from urllib.parse import urlsplit

import httpcore2
import httpx2
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, SecretStr, field_validator

from georeg.connectors.inside import address_of
from georeg.connectors.library import HIDDEN
from georeg.connectors.vault import Vault
from georeg.coordinator.browse import inside
from georeg.coordinator.mcp_jobs import FETCHED, unit_results
from georeg.jobs.mission import Mission
from georeg.jobs.model import ImageState, JobStatus
from georeg.jobs.orchestrator import Orchestrator, UnknownJobError
from georeg.jobs.storage import StorageError, StorageRoots

if TYPE_CHECKING:
    import pg8000.native

_log = logging.getLogger(__name__)

#: The result types a target may receive (FR-MCC-004).
ResultKind = Literal["rpc", "qa", "report", "chip", "ortho"]
#: Which of a unit's result files each type is (see :func:`unit_results`).
_FILES: Final[dict[str, tuple[str, ...]]] = {
    "rpc": ("rpc_rpb", "rpc_native"), "qa": ("qa",), "chip": ("clip",), "ortho": ("ortho",),
}  # fmt: skip
#: The most targets kept.
MAX_TARGETS: Final = 200
#: The most attempts at one delivery before it is left failed (a user may send it again).
MAX_ATTEMPTS: Final = 6
#: The wait before the first retry; doubled each time, up to :data:`MAX_BACKOFF_S`.
FIRST_BACKOFF_S: Final = 60.0
MAX_BACKOFF_S: Final = 3600.0
#: The most bytes of files one delivery carries in its arguments.
MAX_DELIVERY_BYTES: Final = 200_000_000
#: How long one call to a target may take, seconds.
CALL_TIMEOUT_S: Final = 120.0
#: The scalar placeholders.
_SCALARS: Final = ("job_id", "unit", "image", "owner", "grade", "ce90_m", "provisional")
_PLACEHOLDER = re.compile(r"\{(" + "|".join(_SCALARS) + r")\}")
_MIME: Final = {**FETCHED, ".tif": "image/tiff", ".tiff": "image/tiff"}


class DeliveryError(ValueError):
    """A target or a transfer refused, in words a user can act on. ``final``: trying
    again later would not help (the target is off, the image has no such result)."""

    def __init__(self, message: str, *, final: bool = False, unreachable: bool = False) -> None:
        super().__init__(message)
        self.final, self.unreachable = final, unreachable


class TargetIn(BaseModel):
    """A target as a user sets it up (FR-MCC-002, 004, 005)."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f\x7f]+$")]
    url: AnyHttpUrl
    #: The bearer token the target takes (None: it takes none). Sent back as hidden.
    token: SecretStr | None = None
    tool: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.\-/]+$")]
    #: The tool's arguments, with placeholders (see the module's description).
    arguments: dict[str, Any] = Field(default_factory=lambda: {"result": "{result}"})
    results: Annotated[frozenset[ResultKind], Field(min_length=1)]
    mode: Literal["automatic", "on_demand"] = "on_demand"
    #: ``all``: every user's jobs (an administrator's target only); ``own``: its owner's.
    scope: Literal["own", "all"] = "own"
    #: Whether a result made before verification ended (provisional) goes too.
    provisional: bool = False
    enabled: bool = True

    @field_validator("arguments")
    @classmethod
    def _small(cls, v: dict[str, Any]) -> dict[str, Any]:
        if len(json.dumps(v)) > 20_000:
            raise ValueError("the arguments are over 20,000 characters")
        return v


@dataclass(frozen=True, slots=True)
class Target:
    id: str
    owner: str
    #: The settings, the token sealed (see :func:`seal_target`).
    spec: dict[str, Any]
    created_at: float
    #: The last connection test: when, and its outcome.
    tested_at: float | None = None
    test: dict[str, Any] | None = None
    #: Since when it has been automatic and on: images verified before are not sent by
    #: themselves (None: it is not).
    armed_at: float | None = None

    @property
    def name(self) -> str:
        return str(self.spec["name"])

    @property
    def automatic(self) -> bool:
        return bool(self.spec.get("enabled")) and self.spec.get("mode") == "automatic"

    def changed(self, spec: dict[str, Any], at: float) -> Target:
        """This target with new settings ``spec`` (sealed), set at ``at``: its test
        cleared, and armed anew only when it becomes automatic and on."""
        new = replace(self, spec=spec, tested_at=None, test=None)
        armed = self.armed_at if self.automatic else at
        return replace(new, armed_at=armed if new.automatic else None)

    def view(self) -> dict[str, Any]:
        """The target as its owner and administrators see it: the token hidden."""
        spec = {**self.spec, "token": HIDDEN if self.spec.get("token") else None,
                "results": sorted(self.spec["results"])}  # fmt: skip
        return {"id": self.id, "owner": self.owner, **spec, "created_at": self.created_at,
                "tested_at": self.tested_at, "test": self.test}  # fmt: skip


def seal_target(spec: TargetIn, vault: Vault, tid: str) -> dict[str, Any]:
    """``spec`` as JSON for the store, its token sealed and bound to ``tid``."""
    body = spec.model_dump(mode="json")
    body["results"] = sorted(spec.results)
    body["token"] = (None if spec.token is None
                     else vault.seal(spec.token.get_secret_value(), f"{tid}/token"))  # fmt: skip
    return body


def token_of(target: Target, vault: Vault) -> str | None:
    sealed = target.spec.get("token")
    return None if not sealed else vault.open(sealed, f"{target.id}/token")


@dataclass(frozen=True, slots=True)
class Delivery:
    """One image of one job sent, or to be sent, to one target."""

    id: str
    target_id: str
    job_id: str
    unit: str
    by: str
    #: ``skipped``: verified before an automatic target was armed, so not sent by itself.
    state: Literal["queued", "sending", "sent", "failed", "skipped"]
    created_at: float
    attempts: int = 0
    #: When the next attempt is due (queued), else None.
    next_at: float | None = None
    sent_at: float | None = None
    #: The files of the last attempt, as stored paths.
    files: tuple[str, ...] = ()
    #: Why the last attempt failed, in plain words.
    error: str | None = None
    #: What the target answered (its tool result's text, cut short).
    answer: str | None = None
    #: Whether the last attempt did not reach the target at all.
    unreachable: bool = False
    history: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def view(self) -> dict[str, Any]:
        out = asdict(self)
        out["files"], out["history"] = list(self.files), list(self.history)
        return out


# ---------------------------------------------------------------- the store


class DeliveryStore(Protocol):
    def add_target(self, target: Target) -> None: ...
    def targets(self) -> list[Target]: ...
    def target(self, tid: str) -> Target | None: ...
    def change_target(self, target: Target) -> bool: ...
    def tested(self, tid: str, at: float, test: dict[str, Any]) -> bool:
        """Keep a connection test's outcome, and nothing else of the target."""
        ...

    def remove_target(self, tid: str) -> bool:
        """Remove the target and its deliveries."""
        ...

    def add_delivery(self, delivery: Delivery) -> bool:
        """Add ``delivery`` unless one for its target, job and unit is there (False)."""
        ...

    def delivery(self, did: str) -> Delivery | None: ...
    def find(self, tid: str, job_id: str, unit: str) -> Delivery | None:
        """The delivery of one image to one target, if there is one."""
        ...

    def change_delivery(self, delivery: Delivery) -> bool: ...
    def claim(self, delivery: Delivery, attempts: int) -> bool:
        """Store ``delivery`` (being sent) only if the stored one has still made
        ``attempts`` attempts and is queued or its sending lapsed: one sender only."""
        ...

    def deliveries(self, job_id: str | None = None) -> list[Delivery]:
        """Newest first; of one job, or all."""
        ...

    def due(self, now: float) -> list[Delivery]:
        """The deliveries whose attempt is due: queued, or sending past their lease (the
        sender stopped mid-way)."""
        ...

    def sent_keys(self, tid: str) -> set[tuple[str, str]]:
        """(job, unit) of every delivery the target has, whatever its state."""
        ...


def _full() -> ValueError:
    return ValueError(f"there are already {MAX_TARGETS} targets: remove one first")


def _taken(name: str) -> ValueError:
    return ValueError(f"you already have a target named {name!r}")


class MemoryDeliveryStore:
    def __init__(self) -> None:
        self._targets: dict[str, Target] = {}
        self._deliveries: dict[str, Delivery] = {}
        self._lock = threading.Lock()

    def add_target(self, target: Target) -> None:
        with self._lock:
            if len(self._targets) >= MAX_TARGETS:
                raise _full()
            self._named(target)
            self._targets[target.id] = target

    def _named(self, target: Target) -> None:
        if any(t.owner == target.owner and t.name == target.name and t.id != target.id
               for t in self._targets.values()):  # fmt: skip
            raise _taken(target.name)

    def targets(self) -> list[Target]:
        return sorted(self._targets.values(), key=lambda t: t.created_at)

    def target(self, tid: str) -> Target | None:
        return self._targets.get(tid)

    def change_target(self, target: Target) -> bool:
        with self._lock:
            if target.id not in self._targets:
                return False
            self._named(target)
            self._targets[target.id] = target
            return True

    def tested(self, tid: str, at: float, test: dict[str, Any]) -> bool:
        with self._lock:
            if (t := self._targets.get(tid)) is None:
                return False
            self._targets[tid] = replace(t, tested_at=at, test=test)
            return True

    def remove_target(self, tid: str) -> bool:
        with self._lock:
            self._deliveries = {k: d for k, d in self._deliveries.items() if d.target_id != tid}
            return self._targets.pop(tid, None) is not None

    def add_delivery(self, delivery: Delivery) -> bool:
        key = (delivery.target_id, delivery.job_id, delivery.unit)
        with self._lock:
            if any((d.target_id, d.job_id, d.unit) == key for d in self._deliveries.values()):
                return False
            self._deliveries[delivery.id] = delivery
            return True

    def delivery(self, did: str) -> Delivery | None:
        return self._deliveries.get(did)

    def find(self, tid: str, job_id: str, unit: str) -> Delivery | None:
        return next((d for d in self._deliveries.values()
                     if (d.target_id, d.job_id, d.unit) == (tid, job_id, unit)), None)  # fmt: skip

    def change_delivery(self, delivery: Delivery) -> bool:
        with self._lock:
            if delivery.id not in self._deliveries:
                return False
            self._deliveries[delivery.id] = delivery
            return True

    def claim(self, delivery: Delivery, attempts: int) -> bool:
        with self._lock:
            now = self._deliveries.get(delivery.id)
            if now is None or now.attempts != attempts or now.state not in _OPEN:
                return False
            self._deliveries[delivery.id] = delivery
            return True

    def deliveries(self, job_id: str | None = None) -> list[Delivery]:
        found = [d for d in self._deliveries.values() if job_id in {None, d.job_id}]
        return sorted(found, key=lambda d: -d.created_at)

    def due(self, now: float) -> list[Delivery]:
        return sorted((d for d in self._deliveries.values()
                       if d.state in _OPEN and (d.next_at or 0) <= now),
                      key=lambda d: d.next_at or 0)  # fmt: skip

    def sent_keys(self, tid: str) -> set[tuple[str, str]]:
        return {(d.job_id, d.unit) for d in self._deliveries.values() if d.target_id == tid}

    def close(self) -> None:
        pass


_TARGETS = ("CREATE TABLE IF NOT EXISTS {t} (id text PRIMARY KEY, owner text NOT NULL, "
            "name text NOT NULL, created_at double precision NOT NULL, body jsonb NOT NULL, "
            "UNIQUE (owner, name))",)  # fmt: skip
_DELIVERIES = (
    "CREATE TABLE IF NOT EXISTS {t} (id text PRIMARY KEY, target_id text NOT NULL, "
    "job_id text NOT NULL, unit text NOT NULL, state text NOT NULL, "
    "next_at double precision, created_at double precision NOT NULL, body jsonb NOT NULL, "
    "UNIQUE (target_id, job_id, unit))",
    "CREATE INDEX IF NOT EXISTS mcc_deliveries_job ON {t} (job_id)",
    "CREATE INDEX IF NOT EXISTS mcc_deliveries_due ON {t} (next_at) "
    "WHERE state IN ('queued', 'sending')",  # _OPEN
)
_LOCK = "SELECT pg_advisory_xact_lock(7312, hashtext(:k))"  # a class of its own
#: The states a delivery is taken from to be sent (sending: when its lease has lapsed).
_OPEN: Final = frozenset({"queued", "sending"})


def _target_of(body: Any) -> Target:
    b = json.loads(body) if isinstance(body, str) else body
    return Target(**b)


def _row(d: Delivery) -> dict[str, Any]:
    """A delivery's columns, for the SQL."""
    return {"i": d.id, "s": d.state, "n": d.next_at, "b": json.dumps(d.view())}


def _delivery_of(body: Any) -> Delivery:
    b = json.loads(body) if isinstance(body, str) else body
    return Delivery(**{**b, "files": tuple(b["files"]), "history": tuple(b["history"])})


class PostgresDeliveryStore:
    """The store in the queue's database: ``<schema>.mcc_targets`` and
    ``<schema>.mcc_deliveries``."""

    def __init__(self, connect: Callable[[], pg8000.native.Connection], schema: str) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._t = PgTable(connect, schema, "mcc_targets", _TARGETS)
        self._d = PgTable(connect, schema, "mcc_deliveries", _DELIVERIES)

    def add_target(self, target: Target) -> None:
        with self._t.transaction() as run:
            run(_LOCK, k=f"georeg.mcc.{self._t.schema}")
            [[n]] = run("SELECT count(*) FROM {t}")
            if n >= MAX_TARGETS:
                raise _full()
            if run("SELECT 1 FROM {t} WHERE owner = :o AND name = :n", o=target.owner,
                   n=target.name):  # fmt: skip
                raise _taken(target.name)
            run("INSERT INTO {t} (id, owner, name, created_at, body) "
                "VALUES (:i, :o, :n, :c, CAST(:b AS jsonb))", i=target.id, o=target.owner,
                n=target.name, c=target.created_at, b=json.dumps(asdict(target)))  # fmt: skip

    def targets(self) -> list[Target]:
        rows = self._t.run("SELECT body FROM {t} ORDER BY created_at", read=True)
        return [_target_of(r[0]) for r in rows]

    def target(self, tid: str) -> Target | None:
        rows = self._t.run("SELECT body FROM {t} WHERE id = :i", read=True, i=tid)
        return _target_of(rows[0][0]) if rows else None

    def change_target(self, target: Target) -> bool:
        with self._t.transaction() as run:
            run(_LOCK, k=f"georeg.mcc.{self._t.schema}")
            if run("SELECT 1 FROM {t} WHERE owner = :o AND name = :n AND id <> :i",
                   o=target.owner, n=target.name, i=target.id):  # fmt: skip
                raise _taken(target.name)
            return bool(run("UPDATE {t} SET name = :n, body = CAST(:b AS jsonb) WHERE id = :i "
                            "RETURNING id", i=target.id, n=target.name,
                            b=json.dumps(asdict(target))))  # fmt: skip

    def tested(self, tid: str, at: float, test: dict[str, Any]) -> bool:
        return bool(self._t.run("UPDATE {t} SET body = body || CAST(:b AS jsonb) WHERE id = :i "
                                "RETURNING id", i=tid,
                                b=json.dumps({"tested_at": at, "test": test})))  # fmt: skip

    def remove_target(self, tid: str) -> bool:
        self._d.run("DELETE FROM {t} WHERE target_id = :i", i=tid)
        return bool(self._t.run("DELETE FROM {t} WHERE id = :i RETURNING id", i=tid))

    def add_delivery(self, delivery: Delivery) -> bool:
        return bool(self._d.run(
            "INSERT INTO {t} (id, target_id, job_id, unit, state, next_at, created_at, body) "
            "VALUES (:i, :tg, :j, :u, :s, :n, :c, CAST(:b AS jsonb)) "
            "ON CONFLICT (target_id, job_id, unit) DO NOTHING RETURNING id",
            i=delivery.id, tg=delivery.target_id, j=delivery.job_id, u=delivery.unit,
            s=delivery.state, n=delivery.next_at, c=delivery.created_at,
            b=json.dumps(delivery.view()),
        ))  # fmt: skip

    def delivery(self, did: str) -> Delivery | None:
        rows = self._d.run("SELECT body FROM {t} WHERE id = :i", read=True, i=did)
        return _delivery_of(rows[0][0]) if rows else None

    def find(self, tid: str, job_id: str, unit: str) -> Delivery | None:
        rows = self._d.run("SELECT body FROM {t} WHERE target_id = :t AND job_id = :j "
                           "AND unit = :u", read=True, t=tid, j=job_id, u=unit)  # fmt: skip
        return _delivery_of(rows[0][0]) if rows else None

    _SET: Final = "UPDATE {t} SET state = :s, next_at = :n, body = CAST(:b AS jsonb) WHERE id = :i"

    def change_delivery(self, delivery: Delivery) -> bool:
        return bool(self._d.run(self._SET + " RETURNING id", **_row(delivery)))

    def claim(self, delivery: Delivery, attempts: int) -> bool:
        return bool(self._d.run(
            self._SET + " AND state IN ('queued', 'sending') AND (body->>'attempts')::int = :a "
            "RETURNING id", a=attempts, **_row(delivery),
        ))  # fmt: skip

    def deliveries(self, job_id: str | None = None) -> list[Delivery]:
        if job_id is None:
            rows = self._d.run("SELECT body FROM {t} ORDER BY created_at DESC LIMIT 2000",
                               read=True)  # fmt: skip
        else:
            rows = self._d.run("SELECT body FROM {t} WHERE job_id = :j ORDER BY created_at DESC",
                               read=True, j=job_id)  # fmt: skip
        return [_delivery_of(r[0]) for r in rows]

    def due(self, now: float) -> list[Delivery]:
        rows = self._d.run("SELECT body FROM {t} WHERE state IN ('queued', 'sending') AND "
                           "coalesce(next_at, 0) <= :n ORDER BY next_at", read=True,
                           n=now)  # fmt: skip
        return [_delivery_of(r[0]) for r in rows]

    def sent_keys(self, tid: str) -> set[tuple[str, str]]:
        rows = self._d.run("SELECT job_id, unit FROM {t} WHERE target_id = :i", read=True, i=tid)
        return {(str(j), str(u)) for j, u in rows}

    def close(self) -> None:
        self._t.close()
        self._d.close()


# ---------------------------------------------------------------- where targets may be

Networks = tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]


def allowed_addresses(host: str, allow: Networks,
                      resolve: Callable[[str], list[str]] | None = None) -> list[str]:  # fmt: skip
    """The addresses of ``host``, when every one is on an ``allow`` network
    (FR-MCC-003); DeliveryError otherwise."""
    if not allow:
        raise _off()
    literal = address_of(host)
    try:
        found = [literal] if literal else [address_of(a) for a in (resolve or _resolve)(host)]
    except OSError:
        raise DeliveryError(f"{host} cannot be found on this network") from None
    addresses = [a for a in found if a is not None]
    if not addresses:
        raise DeliveryError(f"{host} cannot be found on this network")
    for a in addresses:
        if not any(a in n for n in allow):
            raise DeliveryError(f"{host} ({a}) is outside the site's internal networks: "
                                "results are sent only inside the site", final=True)  # fmt: skip
    return [str(a) for a in addresses]


def _off() -> DeliveryError:
    return DeliveryError("MCP client mode is off: the administrator has named no internal "
                         "networks for targets (serve --mcc-allow)", final=True)  # fmt: skip


def check_address(url: str, allow: Networks,
                  resolve: Callable[[str], list[str]] | None = None) -> None:  # fmt: skip
    """Refuse ``url`` unless its host is, and every address it resolves to is, on one of
    the ``allow`` networks."""
    if not allow:
        raise _off()
    if not (host := urlsplit(url).hostname):
        raise DeliveryError("the target's address has no host", final=True)
    allowed_addresses(host, allow, resolve)


def _resolve(host: str) -> list[str]:
    return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None)})


class _Checked(httpcore2.AsyncNetworkBackend):
    """Connects only to an address checked at that moment: the name is looked up once,
    each address checked, and the connection made to that address (TLS still checks the
    name), so a name that changes after the check cannot lead outside (no DNS
    rebinding)."""

    def __init__(self, inner: httpcore2.AsyncNetworkBackend,
                 addresses: Callable[[str], list[str]]) -> None:  # fmt: skip
        self._inner, self._addresses = inner, addresses

    async def connect_tcp(self, host: str, port: int, timeout: float | None = None,
                          local_address: str | None = None,
                          socket_options: Iterable[Any] | None = None) -> Any:  # fmt: skip
        import anyio  # noqa: PLC0415

        [first, *_] = await anyio.to_thread.run_sync(self._addresses, host)
        return await self._inner.connect_tcp(first, port, timeout=timeout,
                                             local_address=local_address,
                                             socket_options=socket_options)  # fmt: skip

    async def connect_unix_socket(self, *_: Any, **__: Any) -> Any:
        raise DeliveryError("a target is reached over the network only", final=True)

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _Guarded(httpx2.AsyncHTTPTransport):
    """httpx's transport over a connection pool that reaches only checked addresses,
    directly (never through a proxy the environment names)."""

    def __init__(self, addresses: Callable[[str], list[str]]) -> None:
        super().__init__(trust_env=False)
        self._pool = httpcore2.AsyncConnectionPool(
            ssl_context=httpx2.create_ssl_context(trust_env=False),
            network_backend=_Checked(httpcore2.AnyIOBackend(), addresses),
        )


def guarded(addresses: Callable[[str], list[str]]) -> httpx2.AsyncBaseTransport:
    """A transport that reaches only the addresses ``addresses`` (host) allows."""
    return _Guarded(addresses)


# ---------------------------------------------------------------- calling a target

#: Calls a target's tool: (url, token, tool, arguments) to its answer's text; raises
#: DeliveryError when the target refuses or cannot be reached.
Call = Callable[[str, str | None, str, dict[str, Any]], str]
#: Lists a target's tools: (url, token) to {name: input schema}.
ListTools = Callable[[str, str | None], dict[str, Any]]
#: Makes the transport of one call (None: httpx's own).
Transport = Callable[[], httpx2.AsyncBaseTransport | None]


def _client(url: str, token: str | None, transport: Transport) -> Any:
    from mcp import Client  # noqa: PLC0415 (only when client mode is used)
    from mcp.client.streamable_http import streamable_http_client  # noqa: PLC0415

    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    http = httpx2.AsyncClient(headers=headers, timeout=CALL_TIMEOUT_S, transport=transport(),
                              follow_redirects=False, trust_env=False)  # fmt: skip
    return http, Client(streamable_http_client(url, http_client=http))


def _plain(exc: BaseException) -> DeliveryError:
    """An exception (an exception group's first leaf) in a few words."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    if isinstance(exc, DeliveryError):
        return exc
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return DeliveryError(f"the target cannot be reached: {text[:200]}", unreachable=True)


def _over_mcp(url: str, token: str | None, transport: Transport,
              ask: Callable[[Any], Any]) -> Any:  # fmt: skip
    """``ask(client)`` in one MCP session with the target."""

    async def run() -> Any:
        http, client = _client(url, token, transport)
        async with http, client as c:
            return await ask(c)

    try:
        return asyncio.run(run())
    except Exception as exc:
        raise _plain(exc) from None


def mcp_call(transport: Transport = lambda: None) -> Call:
    """Calls over MCP Streamable HTTP."""

    def call(url: str, token: str | None, tool: str, arguments: dict[str, Any]) -> str:
        result = _over_mcp(url, token, transport, lambda c: c.call_tool(tool, arguments))
        text = " ".join(getattr(c, "text", "") for c in result.content)[:500]
        if result.is_error:
            raise DeliveryError(f"the target refused: {text or 'no reason given'}")
        return text

    return call


def mcp_tools(transport: Transport = lambda: None) -> ListTools:
    def tools(url: str, token: str | None) -> dict[str, Any]:
        listed = _over_mcp(url, token, transport, lambda c: c.list_tools())
        return {t.name: t.input_schema for t in listed.tools}

    return tools


# ---------------------------------------------------------------- the arguments


def fill(template: Any, values: dict[str, Any]) -> Any:
    """``template`` with its placeholders replaced (see the module's description)."""
    if isinstance(template, dict):
        return {k: fill(v, values) for k, v in template.items()}
    if isinstance(template, list):
        return [fill(v, values) for v in template]
    if isinstance(template, str):
        if template.startswith("{") and template.endswith("}") and template[1:-1] in values:
            return values[template[1:-1]]
        return _PLACEHOLDER.sub(lambda m: "" if values[m[1]] is None else str(values[m[1]]),
                                template)  # fmt: skip
    return template


def carries_content(template: Any) -> bool:
    """Whether ``template`` sends the files' content (``{files}`` or ``{result}``)."""
    text = json.dumps(template)
    return '"{files}"' in text or '"{result}"' in text


def _exported(found: dict[str, Any]) -> float | None:
    """When a result was exported (its QA JSON says), as a time."""
    at = found.get("exported_at")
    if not isinstance(at, str):
        return None
    try:
        return float(calendar.timegm(time.strptime(at, "%Y-%m-%dT%H:%M:%SZ")))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- the service


class DeliveryService:
    """Plans and sends deliveries.

    ``report`` makes one image's PDF report as the app does (the job, the unit), kept
    beside its QA JSON: where, and its bytes; it raises ``ValueError`` when it cannot. ``record``
    writes an audit entry (actor, action, outcome, subject, detail)."""

    def __init__(
        self,
        store: DeliveryStore,
        vault: Vault,
        orchestrator: Orchestrator,
        roots: StorageRoots,
        allow: tuple[str, ...],
        *,
        report: Callable[[JobStatus, str], tuple[Path, bytes]],
        record: Callable[..., object] = lambda *a, **k: None,
        call: Call | None = None,
        list_tools: ListTools | None = None,
        resolve: Callable[[str], list[str]] | None = None,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.store, self.vault, self.orchestrator, self.roots = store, vault, orchestrator, roots
        self.allow: Networks = tuple(ipaddress.ip_network(n, strict=False) for n in allow)
        self.report, self.record = report, record

        def transport() -> httpx2.AsyncBaseTransport:
            return guarded(lambda host: allowed_addresses(host, self.allow, self.resolve))

        self.call = call or mcp_call(transport)
        self.list_tools = list_tools or mcp_tools(transport)
        self.resolve, self.wall = resolve, wall
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._busy = threading.Lock()

    @property
    def on(self) -> bool:
        """Whether client mode is on: the administrator has named internal networks."""
        return bool(self.allow)

    def check(self, url: str) -> None:
        check_address(url, self.allow, self.resolve)

    # Which jobs a target receives.

    @staticmethod
    def receives(target: Target, job: JobStatus) -> bool:
        return target.spec.get("scope") == "all" or job.owner == target.owner

    # The connection test (FR-MCC-002).

    def test(self, target: Target) -> dict[str, Any]:
        """Reach the target, list its tools and look for the one it is set to call."""
        at = self.wall()
        try:
            self.check(target.spec["url"])
            tools = self.list_tools(target.spec["url"], token_of(target, self.vault))
        except DeliveryError as exc:
            out: dict[str, Any] = {"ok": False, "error": str(exc)}
        else:
            tool = target.spec["tool"]
            out = ({"ok": True, "tool": tool, "input_schema": tools[tool]} if tool in tools
                   else {"ok": False, "error": f"the target has no tool {tool!r}",
                         "tools": sorted(tools)[:100]})  # fmt: skip
        out["ms"] = round((self.wall() - at) * 1e3, 1)
        self.store.tested(target.id, at, out)
        return out

    # Planning.

    def queue(self, target: Target, job_id: str, unit: str, by: str) -> Delivery:
        """A delivery of one image to ``target``, due now: a new one, or the one already
        there sent again (on demand, FR-MCC-005)."""
        now = self.wall()
        fresh = Delivery(uuid.uuid4().hex, target.id, job_id, unit, by, "queued", now,
                         next_at=now)  # fmt: skip
        for _ in range(3):
            if self.store.add_delivery(fresh):
                return fresh
            old = self.store.find(target.id, job_id, unit)
            if old is None:  # removed meanwhile: add it again
                continue
            if old.state == "queued" or (old.state == "sending" and (old.next_at or 0) > now):
                return old
            again = replace(old, state="queued", by=by, attempts=0, next_at=now, error=None)
            if self.store.claim(again, old.attempts) or old.state != "sending":
                self.store.change_delivery(again)
                return again
        raise DeliveryError("the target is changing: try again")

    def plan(self) -> int:
        """Queue every image verified since each automatic target was armed that it has
        not had yet; returns how many were queued."""
        targets = [t for t in self.store.targets() if t.automatic]
        if not targets or not self.on:
            return 0
        jobs = self.orchestrator.jobs()
        queued = 0
        for t in targets:
            had = self.store.sent_keys(t.id)
            for job in jobs:
                if not self.receives(t, job):
                    continue
                output: list[Path | None] = []  # the job's output folder, read when needed
                for image in job.images:
                    if image.state is not ImageState.SUCCEEDED or (job.job_id, image.name) in had:
                        continue
                    if self._before(t, job, image.name, output):  # kept, not looked at again
                        now = self.wall()
                        self.store.add_delivery(Delivery(
                            uuid.uuid4().hex, t.id, job.job_id, image.name, t.owner, "skipped",
                            now, error="verified before the target was set to send by itself",
                        ))  # fmt: skip
                        continue
                    self.queue(t, job.job_id, image.name, t.owner)
                    queued += 1
        return queued

    def _before(self, target: Target, job: JobStatus, unit: str,
                output: list[Path | None]) -> bool:  # fmt: skip
        """Whether the image's result was exported before ``target`` was armed.
        ``output`` caches the job's output folder (empty: not read yet)."""
        armed = target.armed_at or target.created_at
        if job.submitted_at >= armed:
            return False
        if not output:
            try:
                mission = Mission.model_validate_json(self.orchestrator.payload(job.job_id))
                output.append(self.roots.resolve(mission.output) / job.job_id)
            except (ValueError, StorageError, UnknownJobError):
                output.append(None)
        if output[0] is None:
            return True
        exported = _exported(unit_results(output[0], unit, self.roots))
        return exported is None or exported < armed

    # Sending.

    def tick(self) -> int:
        """Plan, then send every delivery that is due; returns how many were tried. A
        target that cannot be reached is not tried again in the same round, so one
        server that is down does not hold the others up."""
        with self._busy:
            self.plan()
            down: set[str] = set()
            tried = 0
            for d in self.store.due(self.wall()):
                if d.target_id in down:
                    continue
                done = self.send(d)
                tried += 1
                if done.unreachable:
                    down.add(d.target_id)
            return tried

    def send(self, delivery: Delivery) -> Delivery:
        """One attempt at ``delivery``, unless another sender has taken it."""
        target = self.store.target(delivery.target_id)
        started = self.wall()
        attempt = replace(delivery, state="sending", attempts=delivery.attempts + 1,
                          next_at=started + 2 * CALL_TIMEOUT_S)  # fmt: skip
        if not self.store.claim(attempt, delivery.attempts):
            return self.store.delivery(delivery.id) or delivery
        files: tuple[str, ...] = ()
        try:
            if target is None:
                raise DeliveryError("the target was removed", final=True)
            if not target.spec.get("enabled"):
                raise DeliveryError("the target is switched off", final=True)
            self.check(target.spec["url"])
            arguments, files = self._arguments(target, delivery)
            answer = self.call(target.spec["url"], token_of(target, self.vault),
                               target.spec["tool"], arguments)  # fmt: skip
        except DeliveryError as exc:
            return self._failed(attempt, target, files, exc, started)
        except Exception as exc:  # a fault of ours: logged, and tried again like the rest
            _log.exception("mcc: delivery %s failed", delivery.id)
            return self._failed(attempt, target, files, DeliveryError(type(exc).__name__),
                                started)  # fmt: skip
        done = replace(attempt, state="sent", sent_at=self.wall(), files=files, error=None,
                       next_at=None, answer=answer or None, unreachable=False,
                       history=(*attempt.history[-19:],
                                {"at": started, "ok": True, "files": len(files)}))  # fmt: skip
        self.store.change_delivery(done)
        self._audit(done, target, "ok", started)
        return done

    def _failed(self, attempt: Delivery, target: Target | None, files: tuple[str, ...],
                exc: DeliveryError, started: float) -> Delivery:  # fmt: skip
        last = exc.final or attempt.attempts >= MAX_ATTEMPTS
        wait = min(FIRST_BACKOFF_S * 2 ** (attempt.attempts - 1), MAX_BACKOFF_S)
        why = str(exc)
        done = replace(attempt, state="failed" if last else "queued", files=files, error=why,
                       next_at=None if last else self.wall() + wait,
                       unreachable=exc.unreachable,
                       history=(*attempt.history[-19:],
                                {"at": started, "ok": False, "error": why}))  # fmt: skip
        self.store.change_delivery(done)
        self._audit(done, target, "failed", started)
        return done

    def _audit(self, d: Delivery, target: Target | None, outcome: str, started: float) -> None:
        self.record(d.by, "mcc.send", outcome,
                    subject={"job_id": d.job_id, "unit": d.unit, "delivery": d.id},
                    detail={"target": target.name if target else d.target_id,
                            "files": list(d.files), "attempt": d.attempts,
                            **({"error": d.error} if d.error else {})},
                    duration_ms=(self.wall() - started) * 1e3)  # fmt: skip

    def _arguments(self, target: Target, d: Delivery) -> tuple[dict[str, Any], tuple[str, ...]]:
        """The tool's arguments for ``d``, and the files they carry."""
        try:
            job = self.orchestrator.status(d.job_id)
        except UnknownJobError:
            raise DeliveryError(f"the job {d.job_id} is gone", final=True) from None
        if not self.receives(target, job):
            raise DeliveryError("the target does not receive this user's jobs", final=True)
        try:
            mission = Mission.model_validate_json(self.orchestrator.payload(d.job_id))
            unit = mission.unit(d.unit)
            output = self.roots.resolve(mission.output) / d.job_id
        except (ValueError, KeyError, StorageError):
            raise DeliveryError("the job has no such image, or its results cannot be read",
                                final=True) from None  # fmt: skip
        found = unit_results(output, d.unit, self.roots)
        if not found["results"]:
            raise DeliveryError("the image has no results yet")
        if found["provisional"] and not target.spec.get("provisional"):
            raise DeliveryError("the result is provisional: the target takes verified ones only",
                                final=True)  # fmt: skip
        content = carries_content(target.spec["arguments"])
        files = list(self._files(target, job, d.unit, found, output, content=content))
        sent = tuple(f["path"] for f in files)
        values: dict[str, Any] = {
            "job_id": d.job_id, "unit": d.unit, "image": unit.image.path, "owner": job.owner,
            "grade": found["grade"], "ce90_m": found["ce90_m"],
            "provisional": found["provisional"],
            "paths": [{k: f[k] for k in ("kind", "name", "path")} for f in files],
            "files": files,
        }  # fmt: skip
        values["result"] = {k: v for k, v in values.items() if k != "paths"}
        return fill(target.spec["arguments"], values), sent

    def _files(self, target: Target, job: JobStatus, unit: str, found: dict[str, Any],
               output: Path, *,
               content: bool) -> Iterator[dict[str, Any]]:  # fmt: skip
        """The result files ``target`` takes, their content read only when its arguments
        carry it."""
        total = 0

        def entry(kind: str, stored: str, data: bytes | None) -> dict[str, Any]:
            nonlocal total
            name = stored.rpartition("/")[2]
            mime = _MIME.get(Path(name).suffix.lower(), "application/octet-stream")
            out = {"kind": kind, "name": name, "path": stored, "mime_type": mime}
            if data is not None:
                total += len(data)
                if total > MAX_DELIVERY_BYTES:
                    why = f"the files are over {MAX_DELIVERY_BYTES // 10**6} MB"
                    raise DeliveryError(f"{why}: send paths ({{paths}}) instead of content",
                                        final=True)  # fmt: skip
                out["content_base64"] = base64.b64encode(data).decode("ascii")
            return out

        kinds = set(target.spec["results"])
        for kind in ("rpc", "qa", "chip", "ortho"):
            if kind not in kinds:
                continue
            for role in _FILES[kind]:
                if stored := found["files"].get(role):
                    yield entry(kind, stored, self._read(stored, output, content=content))
        if "report" in kinds:
            try:
                path, pdf = self.report(job, unit)  # made and kept beside the QA JSON
                stored = self.roots.store(path)
            except ValueError as exc:  # StorageError too
                raise DeliveryError(f"the PDF report cannot be made: {exc}") from None
            yield entry("report", stored, pdf if content else None)

    def _read(self, stored: str, output: Path, *, content: bool) -> bytes | None:
        """A result file (None: only checked to be there), only where it really is
        inside its job's own output folder ``output``, a link followed."""
        try:
            path = self.roots.resolve(stored)
            if not inside(path, output.resolve()):
                raise DeliveryError(f"{stored} is not in the job's folder", final=True)
            if not content:
                if not path.is_file():
                    raise OSError(stored)
                return None
            return path.read_bytes()
        except (StorageError, OSError):
            raise DeliveryError(f"{stored} cannot be read") from None

    # The sender: a daemon thread that ticks until stopped.

    def start(self, every_s: float = 10.0) -> None:
        if self._thread is not None or not self.on:
            return
        # A fresh flag each start: a loop from an earlier start still in its round ends
        # after it, rather than running on beside this one.
        self._stop = stop = threading.Event()

        def loop() -> None:
            while not stop.wait(every_s):
                try:
                    self.tick()
                except Exception:
                    _log.exception("mcc: a round of deliveries failed")

        self._thread = threading.Thread(target=loop, name="georeg-mcc", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
            self._thread = None


def new_target(spec: TargetIn, owner: str, vault: Vault, at: float) -> Target:
    tid = uuid.uuid4().hex
    armed = at if spec.enabled and spec.mode == "automatic" else None
    return Target(tid, owner, seal_target(spec, vault, tid), created_at=at, armed_at=armed)


__all__ = ["MAX_ATTEMPTS", "DeliveryError", "DeliveryService", "DeliveryStore",
           "MemoryDeliveryStore", "PostgresDeliveryStore", "Target", "TargetIn",
           "allowed_addresses", "check_address", "fill", "guarded", "new_target",
           "seal_target"]  # fmt: skip
