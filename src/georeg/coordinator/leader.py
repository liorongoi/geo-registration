"""Which of a site's coordinators leads (SRS NFR-OPS-002, NFR-OPS-003; plan, Phase 5).

A site may run several coordinators on one database: each serves the web app, the API and
the workers' gRPC calls, since the queue, the libraries and the logs all live in
PostgreSQL. A few things must run in one place only: the watch-folder scans and the
deliveries to MCP targets. The coordinator that holds a PostgreSQL session lock
(:data:`LOCK_CLASS`, per schema) runs them; the others wait, trying for the lock every
:data:`CHECK_S` seconds, and the first to get it once the leader is gone takes over.

The leader's lock lasts while its database session does. A leader that stops or crashes
closes its session at once; one cut off from the database loses it once the server's
keepalives give up (:data:`KEEPALIVE`, about 11 s), and stops its loops sooner, when a
check of its own cannot reach the database in :data:`TIMEOUT_S`. A round of work already
under way when it steps down stops at its next item: a watch scan at its next file, and a
delivery is claimed in its store before it is sent, so two senders never send one. A new
leader's first scan of a folder takes nothing (a file must look the same in two scans),
which leaves the old leader's last file the time it needs.

Nothing about a job is held by a coordinator: a task's lease is in the database, renewed
through whichever coordinator a worker reaches (:class:`~georeg.jobs.remote.RemoteQueue`
takes several addresses), so queued and running jobs carry on through a failover.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    import pg8000.native

log = logging.getLogger(__name__)

#: The advisory lock class of the leader's lock (the others: 7307 to 7312).
LOCK_CLASS: Final = 7313
#: How often a standby tries for the lock, and the leader checks it still holds it.
CHECK_S: Final = 1.0
#: How long the leader's check may wait for the database before it steps down.
TIMEOUT_S: Final = 5.0
#: The server's keepalives on the leader's session: a leader cut off is let go of after
#: about idle + interval x count seconds.
KEEPALIVE: Final = {"tcp_keepalives_idle": 5, "tcp_keepalives_interval": 2,
                    "tcp_keepalives_count": 3}  # fmt: skip

_TRY = "SELECT pg_try_advisory_lock(:c, hashtext(:k))"
_HELD = ("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND granted "
         "AND pid = pg_backend_pid() AND classid = :c AND objsubid = 2 "
         "AND objid = CAST(hashtext(:k) AS oid)")  # fmt: skip


class Leader(Protocol):
    @property
    def leading(self) -> bool: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...


class Leadership:
    """Leads while it holds the lock: ``on_lead`` is called when it starts leading,
    ``on_follow`` when it stops (the lock lost, the database out of reach, or stopped).
    ``connect`` makes the session that holds the lock; it should time out a call after
    :data:`TIMEOUT_S`, so that a leader cut off from the database finds out."""

    def __init__(
        self,
        connect: Callable[[], pg8000.native.Connection],
        schema: str,
        on_lead: Callable[[], None],
        on_follow: Callable[[], None],
        *,
        every_s: float = CHECK_S,
    ) -> None:
        self._connect, self._key = connect, f"georeg.leader.{schema}"
        self._on_lead, self._on_follow, self._every = on_lead, on_follow, every_s
        self._conn: pg8000.native.Connection | None = None
        self._leading = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()  # one step or release at a time

    @property
    def leading(self) -> bool:
        return self._leading

    def step(self) -> bool:
        """One try for the lock, or one check that it is still held; whether this leads."""
        with self._lock:
            return self._step()

    def _step(self) -> bool:
        try:
            if self._conn is None:
                self._conn = self._connect()
                for name, value in KEEPALIVE.items():
                    self._conn.run(f"SET {name} = {int(value)}")
            if self._leading:
                [[held]] = self._conn.run(_HELD, c=LOCK_CLASS, k=self._key)
                if not held:
                    raise ConnectionError("the leader's lock is gone")
            else:
                [[got]] = self._conn.run(_TRY, c=LOCK_CLASS, k=self._key)
                if got:
                    log.info("this coordinator leads")
                    self._leading = True
                    self._on_lead()
        except Exception as exc:
            if self._leading:
                log.warning("this coordinator stops leading: %s", exc)
            self._release()
        return self._leading

    def _release(self) -> None:
        """Close the session (the lock goes with it) and stop leading."""
        from georeg.jobs.postgres import close_quietly  # noqa: PLC0415 (server side only)

        conn, self._conn = self._conn, None
        if conn is not None:
            close_quietly(conn)
        if self._leading:
            self._leading = False
            try:
                self._on_follow()
            except Exception:
                log.exception("stopping the leader's work failed")

    def start(self) -> None:
        """Try for the lock now, then every few seconds from a daemon thread."""
        if self._thread is not None:
            return
        self._stop.clear()
        self.step()

        def loop() -> None:
            while not self._stop.wait(self._every):
                self.step()

        self._thread = threading.Thread(target=loop, name="georeg-leader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop trying, and let another coordinator lead."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()  # each call it makes has its own time limit
            self._thread = None
        with self._lock:
            self._release()


class AlwaysLeads:
    """A coordinator with no database leads alone."""

    def __init__(self, on_lead: Callable[[], None], on_follow: Callable[[], None]) -> None:
        self._on_lead, self._on_follow = on_lead, on_follow

    @property
    def leading(self) -> bool:
        return True

    def start(self) -> None:
        self._on_lead()

    def stop(self) -> None:
        self._on_follow()


__all__ = ["CHECK_S", "LOCK_CLASS", "TIMEOUT_S", "AlwaysLeads", "Leader", "Leadership"]
