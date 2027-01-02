"""The orchestration interface: the one way the rest of the app drives the queue.

Every deployment implements it: the single-node and plain-container scheduler, and the
OpenShift-native layer of Phase 5 (Kueue admission, worker pods). The engine and the API
only see this interface, and every implementation must pass the same contract tests
(``tests/contract``), so all of them run jobs the same way (plan, Phase 2).

The rules every implementation keeps:

* **Order** (FR-JOB-005): jobs run strictly in submission order, with no priorities. At most
  ``max_admitted`` jobs are admitted at once; a worker is given a task of the earliest
  admitted job that has one ready for its resource, so later jobs only use what the head
  job cannot. The coordinator's own tasks (a mission's downloads) need no admission: a job
  runs them while it is queued, and is admitted once none is left, so jobs that only
  download hold none of the ``max_admitted`` places.
* **Leases** (FR-JOB-007, NFR on node failure): a task handed to a worker is leased for
  ``lease_s`` seconds, and the worker reports with that lease: a report from an earlier
  try of the task is refused. The worker renews the lease while it works (reporting its progress)
  and reports the outcome. A lease that runs out puts the task back in the queue, so a lost
  node costs only its running tasks; after ``max_attempts`` the task, and so its image,
  fails.
* **Control** (FR-JOB-006): jobs and single images can be paused, resumed, stopped and
  deleted; a stopped or done job can be re-run (it joins the end of the queue, and images
  that succeeded are kept). A worker whose task was stopped or deleted learns it when it
  next renews or reports (:class:`LeaseLostError`) and drops its work.
* **Independence** (FR-JOB-008): an image that fails ends only itself.
* **Ask, don't guess** (FR-ASK-001 to 005): a task that cannot go on without the user asks
  (:meth:`Orchestrator.ask`): it goes back to the queue, its try not counted, and its image
  waits (``needs-input``) while the rest of the job runs on. Once answered, the image runs
  again and the task reads the answer (:meth:`Orchestrator.answers`). Questions and
  answers go to the job's event log. An image that ends withdraws its open questions.

Users and permissions (who may stop what) belong to the API layer above this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from georeg.jobs.model import Ask, JobSpec, JobStatus, Lease, Question, QueueStats, Resource


class JobError(Exception):
    """A request the queue cannot carry out."""


class UnknownJobError(JobError, KeyError):
    """No such job (or image), or it was deleted."""

    def __str__(self) -> str:  # KeyError would quote the message
        return str(self.args[0]) if self.args else ""


class JobStateError(JobError):
    """The job or image is not in a state that allows the request."""


class LeaseLostError(JobError):
    """The worker no longer holds this task: its lease ran out, or the task was stopped,
    deleted or completed. The worker drops its work."""


class WorkerQueue(Protocol):
    """The part of the queue a worker and its task handlers use. An
    :class:`Orchestrator` is one; so is :class:`georeg.jobs.remote.RemoteQueue`, a worker's
    connection to a coordinator on another machine, which needs no database login (plan,
    Phase 5). See :class:`Orchestrator` for what each method does."""

    def claim(self, worker: str, resource: Resource) -> Lease | None: ...
    def renew(self, lease: Lease, progress: float | None = None, message: str = "") -> Lease: ...
    def complete(self, lease: Lease) -> None: ...
    def fail(self, lease: Lease, error: str, *, retry: bool = True) -> None: ...
    def ask(self, lease: Lease, ask: Ask) -> str: ...
    def answers(self, job_id: str, image: str) -> dict[str, str]: ...
    def log(self, job_id: str, event: str) -> None: ...
    def payload(self, job_id: str) -> str: ...
    def status(self, job_id: str) -> JobStatus: ...


class Orchestrator(Protocol):
    """Submit, admit, assign tasks and report progress. Times are seconds on the
    orchestrator's clock."""

    def submit(self, spec: JobSpec, job_id: str | None = None) -> str:
        """Queue a job; returns its id. ``job_id`` gives it (None: a new one); when there is
        a job of that id already, nothing is queued, so a request sent twice is one job."""
        ...

    def extend(self, job_id: str, more: Callable[[str], JobSpec]) -> None:
        """Add images to a job, whatever its state; its other images go on as they are.
        ``more`` is given the job's payload, in the same step, and returns the images to add
        and the payload with them (it may run more than once, and must not call the queue).
        An image the job already has is left alone, unless it failed or was stopped: then it
        starts over. A job that had ended is queued again, for these images only; that one and
        a running one go to the end of the queue, so that they take no other job's turn.
        Raises :class:`UnknownJobError` for no such job and
        :class:`georeg.jobs.model.JobFullError` when it would hold too much."""
        ...

    def claim(self, worker: str, resource: Resource) -> Lease | None:
        """The next task for ``worker``, which runs ``resource`` tasks (GPU or CPU, or the
        coordinator's own, which leave an image's machine to be chosen), leased
        to it; None when no admitted job has one ready. A GPU worker also takes
        GPU-preferred tasks; a CPU worker takes them only while no GPU worker is on line:
        none has claimed or renewed within ``lease_s``. Every claim and renewal counts as
        the worker being on line."""
        ...

    def renew(self, lease: Lease, progress: float | None = None, message: str = "") -> Lease:
        """Extend the lease and record the task's ``progress`` (0 to 1) and current step in
        plain words; returns the lease with its new expiry. Raises :class:`LeaseLostError`
        if this lease (this worker, this try) no longer holds the task."""
        ...

    def check(self, lease: Lease) -> Lease:
        """The task as the queue holds it, if ``lease`` (this worker, this try) still holds
        it; changes nothing. Its job, image and stage come from the queue, not from
        ``lease``, so a caller that only knows the task id and try (a remote worker) can be
        held to them. Raises :class:`LeaseLostError` as :meth:`renew` does."""
        ...

    def complete(self, lease: Lease) -> None:
        """The task is done. Raises :class:`LeaseLostError` as :meth:`renew` does."""
        ...

    def fail(self, lease: Lease, error: str, *, retry: bool = True) -> None:
        """The task failed with ``error``: it is tried again (unless ``retry`` is False or
        it has had ``max_attempts``), else its image fails. Raises
        :class:`LeaseLostError` as :meth:`renew` does."""
        ...

    def ask(self, lease: Lease, ask: Ask) -> str:
        """The task cannot go on without an answer to ``ask``; returns the question's id.
        The task goes back to the queue (this try not counted) and its image waits
        (``needs-input``) until :meth:`answer`. An open question of the image with the same
        key is replaced. Raises :class:`LeaseLostError` as :meth:`renew` does."""
        ...

    def answer(self, job_id: str, question_id: str, answer: str, by: str) -> None:
        """Answer an open question for ``by``; its image runs again once it has no other
        open question (unless it was paused). Raises :class:`UnknownJobError` for no such
        question, :class:`JobStateError` if it is no longer open, ``ValueError`` for an
        answer that is not one of its options."""
        ...

    def answers(self, job_id: str, image: str) -> dict[str, str]:
        """The answers given for ``image`` of the job, by key (the latest of each)."""
        ...

    def questions(self, job_id: str | None = None, *, open_only: bool = True) -> list[Question]:
        """The questions of one job, or of every job (the inbox; the API keeps each user
        to their own, FR-ASK-004), oldest first."""
        ...

    def expire(self) -> list[str]:
        """Put back every task whose lease ran out; returns their ids. Run periodically
        (and by :meth:`claim`)."""
        ...

    def pause(self, job_id: str, image: str | None = None) -> None:
        """Hand out no new task of the job (or of one image of it). Running tasks finish."""
        ...

    def resume(self, job_id: str, image: str | None = None) -> None: ...

    def stop(self, job_id: str, image: str | None = None) -> None:
        """End the job (or one image): its tasks are cancelled, running ones included."""
        ...

    def rerun(self, job_id: str) -> None:
        """Queue a stopped or done job again, at the end of the queue; images that
        succeeded are kept, the others start over."""
        ...

    def delete(self, job_id: str) -> None:
        """Remove the job; its running tasks are cancelled."""
        ...

    def log(self, job_id: str, event: str) -> None:
        """Add a line to the job's event log (FR-PRG-004)."""
        ...

    def payload(self, job_id: str) -> str:
        """The payload the job was submitted with (see :class:`JobSpec`)."""
        ...

    def change_payload(self, lease: Lease, change: Callable[[str], str]) -> None:
        """Replace the payload of ``lease``'s job by ``change`` of what it is now, in one
        step, for the stages after it (what a mission named is now downloaded). Raises
        :class:`LeaseLostError` as :meth:`renew` does."""
        ...

    def status(self, job_id: str) -> JobStatus: ...

    def jobs(self) -> list[JobStatus]:
        """Every job, in submission order."""
        ...

    def queue_stats(self) -> QueueStats:
        """Counts of jobs by state and of ready and leased tasks by resource, and the
        oldest queued job's submission: one read, for a metrics scrape."""
        ...
