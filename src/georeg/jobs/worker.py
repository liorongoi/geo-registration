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
worker has no handler for. A handler that cannot go on without the user raises
:class:`NeedsAnswerError`: the task goes back to the queue and its image waits for the
answer (FR-ASK-001), which the handler reads with :meth:`TaskContext.answer` when the task
runs again.

The worker talks to the queue only through :class:`~georeg.jobs.orchestrator.WorkerQueue`,
so it runs the same against the in-memory queue, PostgreSQL, or a coordinator on another
machine (:mod:`georeg.jobs.remote`).
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from functools import partial

import georeg
from georeg.audit import AuditLog, NullAuditLog, worker_actor
from georeg.jobs.model import Ask, Lease, Resource, check_worker_resource
from georeg.jobs.nodes import MAX_TEXT, Speeds, WorkerState
from georeg.jobs.orchestrator import LeaseLostError, WorkerQueue
from georeg.logs import in_task

log = logging.getLogger(__name__)

Handler = Callable[["TaskContext"], None]


class PermanentTaskError(Exception):
    """A task failure that another try cannot fix (bad input, unsupported data)."""


class TaskCancelledError(Exception):
    """Raised by :meth:`TaskContext.check` once the task's lease is lost."""


class NeedsAnswerError(Exception):
    """The task cannot go on without the user's answer to ``ask`` (FR-ASK-001)."""

    def __init__(self, ask: Ask) -> None:
        super().__init__(ask.text)
        self.ask = ask


@dataclass
class TaskContext:
    """What a handler sees: its lease, a way to report progress, and the cancel flag."""

    lease: Lease
    #: What the worker runs on: a CPU worker runs a GPU-preferred task on the CPU.
    resource: Resource
    #: The GPU a worker of a machine with several runs on (``cuda:1``); None for the best.
    device: str | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    #: Reads the answers given for the task's image (see :meth:`answer`).
    _answers: Callable[[], Mapping[str, str]] = dict
    _answered: Mapping[str, str] | None = None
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

    def answer(self, key: str) -> str | None:
        """The user's answer for ``key`` on this task's image, or None if not asked yet
        (raise :class:`NeedsAnswerError` to ask). Read once per task."""
        if self._answered is None:
            self._answered = self._answers()
        return self._answered.get(key)

    def check(self) -> None:
        """Raise :class:`TaskCancelledError` if the task no longer belongs to this worker."""
        if self.cancelled.is_set():
            raise TaskCancelledError(self.lease.task_id)

    def _latest(self) -> tuple[float | None, str]:
        with self._lock:
            return self._progress, self._message


class Worker:
    """Runs tasks of ``resource`` from ``orchestrator`` with ``handlers`` (task kind →
    handler). ``name`` must be unique among the workers of a queue. ``device`` pins a GPU
    worker to one GPU of several (``cuda:1``); ``hold`` gives a reason not to take a task
    now (its machine is short of memory: :class:`~georeg.jobs.nodes.Headroom`), or "";
    the workers of a machine share ``gate``, so that they check, and count each other as
    busy, one at a time: idle workers do not all pass a check together.
    ``beat_s``: the heartbeat's interval, if not a third of the lease."""

    def __init__(
        self,
        orchestrator: WorkerQueue,
        name: str,
        resource: Resource,
        handlers: Mapping[str, Handler],
        *,
        poll_s: float = 1.0,
        audit: AuditLog | None = None,
        speeds: Speeds | None = None,
        device: str | None = None,
        hold: Callable[[], str] = lambda: "",
        gate: AbstractContextManager[object] | None = None,
        beat_s: float | None = None,
    ) -> None:
        if not name:
            raise ValueError("a worker needs a name")
        if poll_s <= 0:
            raise ValueError(f"poll_s must be positive, got {poll_s}")
        self.orchestrator = orchestrator
        self.name = name
        self.resource = check_worker_resource(resource, coordinator=True)
        self.handlers = dict(handlers)
        self.poll_s = poll_s
        self.audit: AuditLog = audit or NullAuditLog()
        #: How long each kind of task took here, for the machine's report (Phase 5).
        self.speeds = speeds or Speeds()
        self.device = device
        self._hold = hold
        self._beat_s = beat_s
        self._gate = gate or contextlib.nullcontext()
        self._busy = False
        self._held = ""  # the reason last logged, so that a long hold is logged once
        self._started = 0.0  # when the running task started (monotonic)
        self.actor = worker_actor(name)
        self._cv = threading.Condition()
        self._ctx: TaskContext | None = None
        self._beat: threading.Thread | None = None
        self._closing = False

    def run(self, stop: threading.Event) -> None:
        """Work until ``stop`` is set; sleeps ``poll_s`` when there is nothing to do, or
        when the queue cannot be reached (a database restart must not end the worker). The
        task running when ``stop`` is set is finished first."""
        started = {"resource": self.resource, "version": georeg.__version__}
        self.audit.record(self.actor, "worker.start", detail=started)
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
            self.audit.record(self.actor, "worker.stop", detail={"resource": self.resource})

    def close(self) -> None:
        """End the heartbeat thread (:meth:`run` does this when it stops)."""
        with self._cv:
            beat, self._beat, self._closing = self._beat, None, True
            self._cv.notify_all()
        if beat is not None:
            beat.join()
        self._closing = False

    def state(self) -> WorkerState:
        """What this worker is doing now, for the machine's report."""
        with self._cv:
            ctx, started = self._ctx, self._started
        if ctx is None:
            return WorkerState(self.name[:MAX_TEXT], str(self.resource))
        lease = ctx.lease
        return WorkerState(self.name[:MAX_TEXT], str(self.resource), lease.kind[:MAX_TEXT],
                           lease.job_id[:MAX_TEXT], lease.image[-MAX_TEXT:],
                           round(time.monotonic() - started, 1))  # fmt: skip

    @property
    def busy(self) -> bool:
        """Whether this worker is claiming or running a task."""
        return self._busy

    def run_once(self) -> bool:
        """Claim and run one task; False when none was ready, or the worker holds back."""
        with self._gate:  # the machine's workers check their room one at a time
            if self._holds_back():
                return False
            self._busy = True  # before the claim: the next worker's check counts this one
        try:
            return self._claim_and_run()
        finally:
            self._busy = False

    def _claim_and_run(self) -> bool:
        lease = self.orchestrator.claim(self.name, self.resource)
        if lease is None:
            return False
        answers = partial(self.orchestrator.answers, lease.job_id, lease.image)
        ctx = TaskContext(lease, self.resource, self.device, _answers=answers)
        handler = self.handlers.get(lease.kind)
        if handler is None:
            # Retried, not failed for good: another worker of this resource (a newer
            # version, during an upgrade) may have the handler.
            missing = f"no handler for task kind {lease.kind!r} on worker {self.name}"
            self._settle(ctx, partial(self.orchestrator.fail, error=missing))
            self._audit_failure(lease, missing, retry=True)
            return True
        # Every line logged while the task runs and settles names it (georeg.logs).
        with in_task(lease.job_id, lease.image, lease.kind):
            self._run(lease, ctx, handler)
        return True

    def _run(self, lease: Lease, ctx: TaskContext, handler: Handler) -> None:
        """Run ``handler`` on the task and settle it with the queue."""
        self._beat_for(ctx)  # the task's start, for its time
        outcome: Callable[[Lease], object]
        error: str | None = None
        retry = True  # whether the queue tries the task again
        asked: str | None = None  # the key of a question the handler asked
        try:
            handler(ctx)
            outcome = self.orchestrator.complete
            self.speeds.add(lease.kind, time.monotonic() - self._started)
        except NeedsAnswerError as exc:  # not a failure: the image waits for the user
            outcome = partial(self.orchestrator.ask, ask=exc.ask)
            asked = exc.ask.key
        except TaskCancelledError:  # if the lease is still held, the handler gave up
            outcome = partial(self.orchestrator.fail, error="the handler cancelled the task")
        except PermanentTaskError as exc:
            error, retry = str(exc) or type(exc).__name__, False
            outcome = partial(self.orchestrator.fail, error=error, retry=False)
        except Exception as exc:  # any other failure is tried again by the queue
            log.exception("task %s failed", lease.task_id)
            error = f"{type(exc).__name__}: {exc}"
            outcome = partial(self.orchestrator.fail, error=error)
        finally:
            self._beat_for(None)
        if ctx.cancelled.is_set():
            log.info("task %s dropped: its lease was lost", lease.task_id)
        else:
            settled = self._settle(ctx, outcome)
            if error is not None:  # not a stop (the job's stop is recorded) nor a lost lease
                self._audit_failure(lease, error, retry)
            if asked is not None and settled:  # the question exists
                self.audit.record(self.actor, "task.ask",
                                  subject={"job_id": lease.job_id, "image": lease.image,
                                           "stage": lease.kind},
                                  detail={"key": asked})  # fmt: skip

    def _holds_back(self) -> bool:
        """Whether to take no task now; a hold's start and end are logged once each."""
        try:
            held = self._hold()
        except Exception:  # a check that cannot be made holds nothing back
            log.warning("worker %s: its memory cannot be checked", self.name, exc_info=True)
            held = ""
        if held != self._held:
            if held:
                log.info("worker %s holds back new tasks: %s", self.name, held)
            else:
                log.info("worker %s takes tasks again", self.name)
            self._held = held
        return bool(held)

    def _audit_failure(self, lease: Lease, error: str, retry: bool) -> None:
        self.audit.record(self.actor, "task.failed", "failed",
                          subject={"job_id": lease.job_id, "image": lease.image,
                                   "stage": lease.kind},
                          detail={"error": error, "retry": retry})  # fmt: skip

    # One heartbeat thread per worker, for its whole life, not one per task: with
    # PostgreSQL each thread holds its own connection, so a thread per task would open a
    # connection per task.

    def _beat_for(self, ctx: TaskContext | None) -> None:
        with self._cv:
            self._ctx, self._started = ctx, time.monotonic()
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
                self._cv.wait(self._beat_s or ctx.lease.lease_s / 3)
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
    def _settle(ctx: TaskContext, report: Callable[[Lease], object]) -> bool:
        """Report the task's outcome; whether the queue took it."""
        try:
            report(ctx.lease)
            return True
        except LeaseLostError:  # stopped or timed out meanwhile: someone else owns it now
            log.info("task %s was no longer ours to report", ctx.lease.task_id)
        except Exception:  # the queue is unreachable: the lease runs out and it is retried
            log.warning("could not report task %s", ctx.lease.task_id, exc_info=True)
        return False
