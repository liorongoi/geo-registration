"""The worker loop: claim a task, run it, keep its lease alive, report the outcome
(FR-JOB-003, FR-JOB-007; plan, Phase 2).

A worker runs tasks of one resource (GPU or CPU) through a handler per task kind. While a
handler runs, a heartbeat renews the task's lease every third of ``lease_s``, sending the
progress the handler last reported, so a long tile batch keeps its lease without the
handler having to think about time. When the queue says the lease is lost (the task was
stopped, deleted, or timed out and given to someone else) the context's ``cancelled`` flag
is set; the handler checks it with :meth:`TaskContext.check` between steps and drops its
work. A handler that raises fails the task: :class:`PermanentTaskError` fails it for good,
anything else is tried again up to the queue's ``max_attempts``.

The worker talks to the queue only through :class:`~georeg.jobs.orchestrator.Orchestrator`,
so it runs the same against the in-memory queue, PostgreSQL, or (from Phase 5) a remote one.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial

from georeg.jobs.model import Lease, Resource
from georeg.jobs.orchestrator import LeaseLostError, Orchestrator

log = logging.getLogger(__name__)

Handler = Callable[["TaskContext"], None]


class PermanentTaskError(Exception):
    """A task failure that another try cannot fix (bad input, unsupported data)."""


class TaskCancelledError(Exception):
    """Raised by :meth:`TaskContext.check` once the task's lease is lost."""


@dataclass
class TaskContext:
    """What a handler sees: its lease, a way to report progress, and the cancel flag."""

    lease: Lease
    cancelled: threading.Event = field(default_factory=threading.Event)
    _progress: float | None = None
    _message: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def report(self, progress: float, message: str = "") -> None:
        """Record progress (0 to 1) and the current step; the heartbeat sends it."""
        with self._lock:
            self._progress = min(max(progress, 0.0), 1.0)
            self._message = message

    def check(self) -> None:
        """Raise :class:`TaskCancelledError` if the task no longer belongs to this worker."""
        if self.cancelled.is_set():
            raise TaskCancelledError(self.lease.task_id)

    def _latest(self) -> tuple[float | None, str]:
        with self._lock:
            return self._progress, self._message


class Worker:
    """Runs tasks of ``resource`` from ``orchestrator`` with ``handlers`` (task kind →
    handler). ``name`` must be unique among the workers of a queue."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        name: str,
        resource: Resource,
        handlers: Mapping[str, Handler],
        *,
        poll_s: float = 1.0,
    ) -> None:
        if not name:
            raise ValueError("a worker needs a name")
        if poll_s <= 0:
            raise ValueError(f"poll_s must be positive, got {poll_s}")
        self.orchestrator = orchestrator
        self.name = name
        self.resource = Resource(resource)
        self.handlers = dict(handlers)
        self.poll_s = poll_s

    def run(self, stop: threading.Event) -> None:
        """Work until ``stop`` is set; sleeps ``poll_s`` when there is nothing to do. The
        task running when ``stop`` is set is finished first."""
        while not stop.is_set():
            if not self.run_once():
                stop.wait(self.poll_s)

    def run_once(self) -> bool:
        """Claim and run one task; False when none was ready."""
        lease = self.orchestrator.claim(self.name, self.resource)
        if lease is None:
            return False
        ctx = TaskContext(lease)
        handler = self.handlers.get(lease.kind)
        if handler is None:
            error = f"no handler for task kind {lease.kind!r} on worker {self.name}"
            self._settle(ctx, partial(self.orchestrator.fail, error=error, retry=False))
            return True
        done = threading.Event()
        beat = threading.Thread(
            target=self._heartbeat, args=(ctx, done), name=f"{self.name}-heartbeat", daemon=True
        )
        beat.start()
        outcome: Callable[[Lease], None] | None
        try:
            handler(ctx)
            outcome = self.orchestrator.complete
        except TaskCancelledError:
            outcome = None
        except PermanentTaskError as exc:
            error = str(exc) or type(exc).__name__
            outcome = partial(self.orchestrator.fail, error=error, retry=False)
        except Exception as exc:  # any other failure is tried again by the queue
            log.exception("task %s failed", lease.task_id)
            outcome = partial(self.orchestrator.fail, error=f"{type(exc).__name__}: {exc}")
        finally:
            done.set()
            beat.join()
        if outcome is None or ctx.cancelled.is_set():
            log.info("task %s dropped: its lease was lost", lease.task_id)
        else:
            self._settle(ctx, outcome)
        return True

    def _heartbeat(self, ctx: TaskContext, done: threading.Event) -> None:
        while not done.wait(ctx.lease.lease_s / 3):
            progress, message = ctx._latest()
            try:
                ctx.lease = self.orchestrator.renew(ctx.lease, progress, message)
            except LeaseLostError:
                ctx.cancelled.set()
                return
            except Exception:  # the queue is unreachable: try again on the next beat
                log.warning("could not renew task %s", ctx.lease.task_id, exc_info=True)

    @staticmethod
    def _settle(ctx: TaskContext, report: Callable[[Lease], None]) -> None:
        try:
            report(ctx.lease)
        except LeaseLostError:  # stopped or timed out meanwhile: someone else owns it now
            log.info("task %s was no longer ours to report", ctx.lease.task_id)
