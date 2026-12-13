"""The audit log: every action of the software, by people and by the system (Lior, 13 Dec).

One entry per action: when (UTC), who (a person's name as the request gives it until
sign-in in Phase 3, or a worker), what (``job.submit``, ``settings.change``,
``image.graded``...), on what (job, image, mission and area names and ids), the outcome
(``ok``, ``refused``, ``failed``), how long it took and the details.

Classified data is never written (Lior, 13 Dec). :func:`scrub` takes it out of every entry
before it is stored, whoever recorded it:

* secrets: any value under a key naming a password, secret, token, key, credential,
  cookie, DSN or connection, and any ``user@host:port/db`` or ``scheme://`` string;
* the network: IP addresses, ``host:port`` pairs, this machine's host names, and absolute
  folders (only the file's name is kept);
* positions: coordinates, boxes, footprints and AOI geometry under their keys, and in
  text, runs of decimal numbers and numbers with four decimals or more (names are kept).

Entries are kept in the queue's PostgreSQL database (``audit_log``), or, for a coordinator
without one, in JSON-lines files (numbered when full, never deleted), or in memory. Nothing is
removed (Lior, 13 Dec), and entries are not hash-chained (Lior, 13 Dec).
"""

from __future__ import annotations

import collections
import datetime as dt
import functools
import glob
import json
import logging
import os
import re
import socket
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    import pg8000.native

log = logging.getLogger(__name__)

Outcome = Literal["ok", "refused", "failed"]
REDACTED: Final = "[redacted]"
#: The longest text an entry keeps of one value.
MAX_TEXT: Final = 500
#: The most entries one read returns.
MAX_READ: Final = 10_000

#: A key naming a secret: holding password, secret, token, credential or dsn anywhere
#: (PGPASSWORD, dbPassword), or key, auth, pass, pwd, cookie or connection as a word of it
#: (API_KEY, auth-token; not author, keypoints or passes).
_SECRET_KEY = re.compile(
    r"passw(?:or)?d|secret|token|credential|dsn"
    r"|(?:^|[_\-.\s])(?:api_?key|key|auth(?:orization)?|pass|pwd|cookie|connection)(?:$|[_\-.\s])",
    re.IGNORECASE,
)
_POSITION_KEYS: Final = frozenset({"lon", "lat", "x", "y", "box", "bounds", "footprint",
                                   "aoi", "geometry", "coordinates", "wkt", "corners"})  # fmt: skip
_NETWORK = re.compile(
    r"[\w.+-]+@[\w.-]+(?::\d+)?/\S*"  # user@host:port/db
    r"|[a-z][a-z0-9+.-]*://\S+"  # scheme://...
    r"|\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"  # IPv4, with its port
    r"|\b(?:[0-9a-f]{1,4}:){5,7}[0-9a-f]{1,4}\b"  # IPv6, in full
    r"|\[?(?<![\w:])(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6})?::"  # IPv6 with ::
    r"(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6})?(?![\w:])\]?(?::\d+)?"
    r"|\b(?:pass\w*|pwd|secret|token|api[_-]?key)\s*[=:]\s*\S+"  # password=...
    r"|\b(?:localhost|[a-z][\w-]*(?:\.[\w-]+)+):\d{2,5}\b"  # host.domain:port
    r"|\bhost\s+\S+\s+and\s+port\s+\d+",  # a driver's "host db.lan and port 5432"
    re.IGNORECASE,
)
#: Positions in text: two or more decimal numbers in a row ("34.78 32.07", "[34.7, 32.1]"),
#: or one with four decimals or more (a degree's ten-thousandth is about 10 m).
_POSITIONS = re.compile(r"-?\d{1,3}\.\d+(?:\s*[,;\s]\s*-?\d{1,3}\.\d+)+|-?\d{1,3}\.\d{4,}")
#: An absolute folder (POSIX, home, Windows drive or share): its last part is kept.
# A folder's names may hold single spaces ("Survey Data"), not ": " (where a message goes on).
_FOLDER = re.compile(r"(?<![\w.])(?:~|[a-z]:)?[/\\]{1,2}"
                     r"(?:[^\s/\\'\"]+(?: [^\s/\\'\":]+)*[/\\])+", re.IGNORECASE)  # fmt: skip


@functools.cache
def _host_names() -> re.Pattern[str] | None:
    """This machine's names, to take out of every text."""
    names = {socket.gethostname(), socket.getfqdn()} - {"", "localhost"}
    names |= {n.split(".")[0] for n in names}
    names = {n for n in names if len(n) >= 3}
    if not names:
        return None
    return re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)),
                      re.IGNORECASE)  # fmt: skip


def scrub_text(text: str) -> str:
    """``text`` with the network, secrets in connection strings and folders taken out."""
    text = _NETWORK.sub(REDACTED, text[: MAX_TEXT * 2])
    text = _FOLDER.sub("", text)
    text = _POSITIONS.sub("[position]", text)
    if (hosts := _host_names()) is not None:
        text = hosts.sub("[host]", text)
    return text[:MAX_TEXT]


def scrub(value: object, key: str = "") -> object:
    """``value`` as the audit log may keep it (see the module's description)."""
    if key and _SECRET_KEY.search(key):
        return REDACTED
    if isinstance(value, Mapping):
        return {str(k): scrub(v, str(k)) for k, v in value.items()
                if str(k).lower() not in _POSITION_KEYS}  # fmt: skip
    if isinstance(value, list | tuple | set | frozenset):
        return [scrub(v) for v in list(value)[:100]]
    if isinstance(value, str):
        return scrub_text(value)
    if value is None or isinstance(value, bool | int | float):
        return value
    return scrub_text(str(value))


@dataclass(frozen=True, slots=True)
class Entry:
    """One action. ``at``: seconds since the epoch (UTC)."""

    at: float
    actor: str
    action: str
    outcome: Outcome = "ok"
    subject: dict[str, Any] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)
    duration_ms: float | None = None

    def as_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["time"] = dt.datetime.fromtimestamp(self.at, dt.UTC).isoformat(timespec="milliseconds")
        return d


class AuditLog:
    """Where entries are kept. Every store scrubs and stamps them here; a store gives
    ``_write`` and ``_read``."""

    def __init__(self, wall: Callable[[], float] = time.time) -> None:
        self._wall = wall

    def record(
        self,
        actor: str,
        action: str,
        outcome: Outcome = "ok",
        *,
        subject: Mapping[str, object] | None = None,
        detail: Mapping[str, object] | None = None,
        duration_ms: float | None = None,
    ) -> None:
        """Keep an entry, scrubbed. Never raises: an action is not undone because the log
        could not be written (the failure goes to the process's log)."""
        try:
            entry = Entry(self._wall(), str(scrub(actor))[:200], action[:100], outcome,
                          scrub(subject or {}), scrub(detail or {}),  # type: ignore[arg-type]
                          None if duration_ms is None else round(duration_ms, 1))  # fmt: skip
            self._write(entry)
        except Exception:  # the log must never fail an action
            log.warning("audit entry %s not kept", action[:100], exc_info=True)

    def entries(self, limit: int = 100, action: str | None = None,
                since: float | None = None) -> list[Entry]:  # fmt: skip
        """The newest entries first: at most ``limit``, those whose action starts with
        ``action``, at or after ``since``."""
        return self._read(max(0, min(limit, MAX_READ)), action, since)

    def close(self) -> None:
        """Let go of what the store holds open."""

    def _write(self, entry: Entry) -> None:
        raise NotImplementedError

    def _read(self, limit: int, action: str | None, since: float | None) -> list[Entry]:
        raise NotImplementedError


class NullAuditLog(AuditLog):
    """Keeps nothing: for a worker or task runner given no log."""

    def _write(self, entry: Entry) -> None:
        pass

    def _read(self, limit: int, action: str | None, since: float | None) -> list[Entry]:
        return []


def _matches(e: Entry, action: str | None, since: float | None) -> bool:
    return (action is None or e.action.startswith(action)) and (since is None or e.at >= since)


class MemoryAuditLog(AuditLog):
    """The newest ``keep`` entries, in memory: lost with the process."""

    def __init__(self, wall: Callable[[], float] = time.time, keep: int = MAX_READ) -> None:
        super().__init__(wall)
        self._entries: collections.deque[Entry] = collections.deque(maxlen=keep)
        self._lock = threading.Lock()

    def _write(self, entry: Entry) -> None:
        with self._lock:
            self._entries.append(entry)

    def _read(self, limit: int, action: str | None, since: float | None) -> list[Entry]:
        with self._lock:
            found = [e for e in reversed(self._entries) if _matches(e, action, since)]
        return found[:limit]


class FileAuditLog(AuditLog):
    """JSON lines in ``path``. Nothing is deleted (Lior, 13 Dec): a file that reaches
    ``max_bytes`` is renamed with the next number (``audit.jsonl`` to ``audit_1.jsonl``,
    then ``audit_2.jsonl``...) and a new ``path`` begins."""

    def __init__(self, path: Path, wall: Callable[[], float] = time.time, *,
                 max_bytes: int = 10_000_000) -> None:  # fmt: skip
        super().__init__(wall)
        if max_bytes < 1:
            raise ValueError("an audit file's quota must be positive")
        self.path, self._max = path, max_bytes
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._closed = max((n for n, _ in self._numbered()), default=0)

    def _name(self, n: int) -> Path:
        return self.path.with_name(f"{self.path.stem}_{n}{self.path.suffix}")

    def _numbered(self) -> list[tuple[int, Path]]:
        """The full files kept so far, by their number."""
        stem, suffix = self.path.stem + "_", self.path.suffix
        found = []
        for p in self.path.parent.glob(f"{glob.escape(stem)}*{glob.escape(suffix)}"):
            n = p.name[len(stem) : len(p.name) - len(suffix)]
            if n.isdigit():
                found.append((int(n), p))
        return sorted(found)

    def _write(self, entry: Entry) -> None:
        line = json.dumps(asdict(entry), separators=(",", ":")) + "\n"
        with self._lock:
            if self.path.exists() and self.path.stat().st_size + len(line) > self._max:
                self._closed += 1
                os.replace(self.path, self._name(self._closed))
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)

    def _read(self, limit: int, action: str | None, since: float | None) -> list[Entry]:
        found: list[Entry] = []
        if not limit:
            return found
        with self._lock:  # the current file, then the full ones, newest first
            files = [self.path, *(p for _, p in reversed(self._numbered()))]
            for path in files:
                if not path.exists():
                    continue
                for line in reversed(path.read_text(encoding="utf-8").splitlines()):
                    try:
                        e = Entry(**json.loads(line))
                    except (ValueError, TypeError):  # a line cut short (a process killed)
                        continue
                    if since is not None and e.at < since:
                        return found  # older files hold older entries still
                    if _matches(e, action, None):
                        found.append(e)
                        if len(found) >= limit:
                            return found
        return found


_DDL = (
    """CREATE TABLE IF NOT EXISTS {t} (
        seq bigserial PRIMARY KEY,
        at double precision NOT NULL,
        action text NOT NULL,
        body jsonb NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS audit_log_at ON {t} (at)",
    "CREATE INDEX IF NOT EXISTS audit_log_action ON {t} (action text_pattern_ops, seq)",
)


class PostgresAuditLog(AuditLog):
    """Entries in ``<schema>.audit_log``, beside the queue."""

    def __init__(self, connect: Callable[[], pg8000.native.Connection], schema: str,
                 wall: Callable[[], float] = time.time) -> None:  # fmt: skip
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        super().__init__(wall)
        self._db = PgTable(connect, schema, "audit_log", _DDL)

    def _write(self, entry: Entry) -> None:
        self._db.run("INSERT INTO {t} (at, action, body) VALUES (:at, :a, CAST(:b AS jsonb))",
                     at=entry.at, a=entry.action, b=json.dumps(asdict(entry)))  # fmt: skip

    def _read(self, limit: int, action: str | None, since: float | None) -> list[Entry]:
        rows = self._db.run(
            "SELECT body FROM {t} WHERE (CAST(:p AS text) IS NULL OR action LIKE :p)"
            " AND (CAST(:s AS double precision) IS NULL OR at >= :s)"
            " ORDER BY seq DESC LIMIT :n",
            read=True,
            p=None if action is None else _like_prefix(action),
            s=since,
            n=limit,
        )
        return [Entry(**(json.loads(b) if isinstance(b, str) else b)) for (b,) in rows]

    def close(self) -> None:
        self._db.close()


def _like_prefix(text: str) -> str:
    """A LIKE pattern for the values starting with ``text``."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def worker_actor(name: str) -> str:
    """How a worker is named in the log: its resource, not the machine it runs on."""
    return "worker/" + name.rsplit("/", 1)[-1]
