"""The worker loop: claim a task, run it, keep its lease alive, report the outcome
(FR-JOB-003, FR-JOB-007; plan, Phase 2).

A worker runs tasks of one resource (GPU or CPU) through a handler per task kind. While a
handler runs, a heartbeat renews the task's lease every third of ``lease_s``, sending the
progress the handler last reported, so a long tile batch keeps its lease without the
handler having to think about time. When the queue says the lease is lost (the task was
stopped, deleted, or timed out and given to someone else) the context's ``cancelled`` flag
is set; the handler checks it with :meth:`TaskContext.check` between steps and drops its
work. A handler that raises fails the task: :class:`PermanentTaskError` fails it for good,
anything else is tried again up to the queue's ``max_attempts``, as is a task of a kind this
worker has no handler for.

The worker talks to the queue only through :class:`~georeg.jobs.orchestrator.Orchestrator`,
so it runs the same against the in-memory queue, PostgreSQL, or (from Phase 5) a remote one.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial

import georeg
from georeg.audit import AuditLog, MemoryAuditLog, worker_actor
from georeg.jobs.model import Lease, Resource, check_worker_resource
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
    #: What the worker runs on: a CPU worker runs a GPU-preferred task on the CPU.
    resource: Resource
    cancelled: threading.Event = field(default_factory=threading.Event)
    _progress: float | None = None
    _message: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def report(self, progress: float, message: str = "") -> None:
        """Record progress (0 to 1) and the current step; the heartbeat sends it."""
        if not math.isfinite(progress):
            raise ValueError(f"progress must be a finite number, got {progress}")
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
        audit: AuditLog | None = None,
    ) -> None:
        if not name:
            raise ValueError("a worker needs a name")
        if poll_s <= 0:
            raise ValueError(f"poll_s must be positive, got {poll_s}")
        self.orchestrator = orchestrator
        self.name = name
        self.resource = check_worker_resource(resource)
        self.handlers = dict(handlers)
        self.poll_s = poll_s
        self.audit: AuditLog = audit or MemoryAuditLog()
        self._cv = threading.Condition()
        self._ctx: TaskContext | None = None
        self._beat: threading.Thread | None = None
        self._closing = False

    def run(self, stop: threading.Event) -> None:
        """Work until ``stop`` is set; sleeps ``poll_s`` when there is nothing to do, or
        when the queue cannot be reached (a database restart must not end the worker). The
        task running when ``stop`` is set is finished first."""
        actor = worker_actor(self.name)
        started = {"resource": self.resource, "version": georeg.__version__}
        self.audit.record(actor, "worker.start", detail=started)
        try:
            while not stop.is_set():
                try:
                    busy = self.run_once()
                except Exception:
                    log.warning("worker %s: the queue cannot be reached", self.name,
                                exc_info=True)  # fmt: skip
                    busy = False
                if not busy:
                    stop.wait(self.poll_s)
        finally:
            self.close()
            self.audit.record(actor, "worker.stop", detail={"resource": self.resource})

    def close(self) -> None:
        """End the heartbeat thread (:meth:`run` does this when it stops)."""
        with self._cv:
            beat, self._beat, self._closing = self._beat, None, True
            self._cv.notify_all()
        if beat is not None:
            beat.join()
        self._closing = False

    def run_once(self) -> bool:
        """Claim and run one task; False when none was ready."""
        lease = self.orchestrator.claim(self.name, self.resource)
        if lease is None:
            return False
        ctx = TaskContext(lease, self.resource)
        handler = self.handlers.get(lease.kind)
        if handler is None:
            # Retried, not failed for good: another worker of this resource (a newer
            # version, during an upgrade) may have the handler.
            error = f"no handler for task kind {lease.kind!r} on worker {self.name}"
            self._settle(ctx, partial(self.orchestrator.fail, error=error))
            self._audit_failure(lease, error, retry=True)
            return True
        self._beat_for(ctx)
        outcome: Callable[[Lease], None]
        failed: tuple[str, bool] | None = None  # the error, and whether it is tried again
        try:
            handler(ctx)
            outcome = self.orchestrator.complete
        except TaskCancelledError:  # if the lease is still held, the handler gave up
            outcome = partial(self.orchestrator.fail, error="the handler cancelled the task")
        except PermanentTaskError as exc:
            failed = (str(exc) or type(exc).__name__, False)
            outcome = partial(self.orchestrator.fail, error=failed[0], retry=False)
        except Exception as exc:  # any other failure is tried again by the queue
            log.exception("task %s failed", lease.task_id)
            failed = (f"{type(exc).__name__}: {exc}", True)
            outcome = partial(self.orchestrator.fail, error=failed[0])
        finally:
            self._beat_for(None)
        if ctx.cancelled.is_set():
            log.info("task %s dropped: its lease was lost", lease.task_id)
        else:
            self._settle(ctx, outcome)
            if failed is not None:  # not a stop (the job's stop is recorded) nor a lost lease
                self._audit_failure(lease, *failed)
        return True

    def _audit_failure(self, lease: Lease, error: str, retry: bool) -> None:
        self.audit.record(worker_actor(self.name), "task.failed", "failed",
                          subject={"job_id": lease.job_id, "image": lease.image,
                                   "stage": lease.kind},
                          detail={"error": error, "retry": retry})  # fmt: skip

    # One heartbeat thread per worker, for its whole life, not one per task: with
    # PostgreSQL each thread holds its own connection, so a thread per task would open a
    # connection per task.

    def _beat_for(self, ctx: TaskContext | None) -> None:
        with self._cv:
            self._ctx = ctx
            if self._beat is None and ctx is not None:
                self._beat = threading.Thread(
                    target=self._heartbeat, name=f"{self.name}-heartbeat", daemon=True
                )
                self._beat.start()
            self._cv.notify_all()

    def _heartbeat(self) -> None:
        while True:
            with self._cv:
                while self._ctx is None and not self._closing:
                    self._cv.wait()
                ctx = self._ctx
                if ctx is None:  # closing
                    return
                self._cv.wait(ctx.lease.lease_s / 3)
                if self._ctx is not ctx or ctx.cancelled.is_set() or self._closing:
                    continue  # the task ended, or a new one started: time it afresh
            # Renewed outside the lock, so a slow database does not hold up the task's
            # report or the next claim; the queue checks the try, not the expiry, so a
            # report with the lease from before this renewal is still accepted.
            progress, message = ctx._latest()
            try:
                ctx.lease = self.orchestrator.renew(ctx.lease, progress, message)
            except LeaseLostError:
                ctx.cancelled.set()
            except Exception:  # the queue is unreachable: try again on the next beat
                log.warning("could not renew task %s", ctx.lease.task_id, exc_info=True)

    @staticmethod
    def _settle(ctx: TaskContext, report: Callable[[Lease], None]) -> None:
        try:
            report(ctx.lease)
        except LeaseLostError:  # stopped or timed out meanwhile: someone else owns it now
            log.info("task %s was no longer ours to report", ctx.lease.task_id)
        except Exception:  # the queue is unreachable: the lease runs out and it is retried
            log.warning("could not report task %s", ctx.lease.task_id, exc_info=True)
