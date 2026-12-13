"""A table the coordinator keeps beside the queue, in the queue's PostgreSQL database: the
settings, the GCP library.

Connections come from a small pool (:data:`POOL_SIZE` at most per table): the API's
thread pool has dozens of threads, and a connection per thread per table would pass the
server's connection limit (100 by default). A broken connection is dropped.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Final, Protocol

if TYPE_CHECKING:
    import pg8000.native

#: The most connections a table holds open.
POOL_SIZE: Final = 4


class Run(Protocol):
    def __call__(self, sql: str, **params: object) -> list[list[Any]]: ...


class PgTable:
    """``<schema>.<name>``, made with ``ddl`` (statements where ``{t}`` is the table) if it
    is not there yet. :meth:`run` and :meth:`transaction` put the table's name for ``{t}``
    in their SQL."""

    def __init__(
        self,
        connect: Callable[[], pg8000.native.Connection],
        schema: str,
        name: str,
        ddl: tuple[str, ...],
    ) -> None:
        from georeg.jobs.postgres import quoted_schema  # noqa: PLC0415 (server side only)

        self._connect = connect
        quoted = quoted_schema(schema)  # checked: the one name put into the SQL
        self.schema = schema
        self.table = f"{quoted}.{name}"
        self._free: list[pg8000.native.Connection] = []
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(POOL_SIZE)
        self.run(f"CREATE SCHEMA IF NOT EXISTS {quoted}")
        for sql in ddl:
            self.run(sql)

    @contextlib.contextmanager
    def _connection(self) -> Iterator[pg8000.native.Connection]:
        """A connection of the pool's (a new one if none is free); back to the pool after,
        unless the block failed on it (then it is closed: it may be broken or mid-way)."""
        from georeg.jobs.postgres import close_quietly  # noqa: PLC0415 (server side only)

        with self._slots:
            with self._lock:
                conn = self._free.pop() if self._free else None
            if conn is None:
                conn = self._connect()
            try:
                yield conn
            except BaseException:
                close_quietly(conn)
                raise
            with self._lock:
                self._free.append(conn)

    def _sql(self, sql: str) -> str:
        return sql.replace("{t}", self.table)

    def run(self, sql: str, *, read: bool = False, **params: object) -> list[list[Any]]:
        """Run ``sql`` on a connection of the pool. A read on a broken connection (the
        database restarted, say) is tried once more, on a new one."""
        from pg8000.exceptions import InterfaceError  # noqa: PLC0415 (server side only)

        for attempt in (1, 2):
            try:
                with self._connection() as conn:
                    return conn.run(self._sql(sql), **params) or []
            except InterfaceError:
                if not read or attempt == 2:
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    @contextlib.contextmanager
    def transaction(self) -> Iterator[Run]:
        """Statements on one connection, in one transaction: committed when the block ends,
        rolled back (and the connection dropped) if it raises."""
        with self._connection() as conn:

            def run(sql: str, **params: object) -> list[list[Any]]:
                return conn.run(self._sql(sql), **params) or []

            conn.run("BEGIN")
            yield run
            conn.run("COMMIT")

    def close(self) -> None:
        """Close the pool's free connections."""
        from georeg.jobs.postgres import close_quietly  # noqa: PLC0415 (server side only)

        with self._lock:
            free, self._free = self._free, []
        for conn in free:
            close_quietly(conn)
