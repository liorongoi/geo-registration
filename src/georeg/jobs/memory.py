"""The orchestrator in one process's memory: the reference implementation of
:class:`georeg.jobs.orchestrator.Orchestrator`, for tests and single-run tools.

It does not survive a restart; the persistent queue (FR-JOB-007) is a second
implementation held to the same contract tests.
"""

from __future__ import annotations

import heapq
import itertools
import math
import statistics
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

from georeg.jobs.model import (
    IMAGE_ENDED,
    JOB_ACTIVE,
    SPARE_AFTER,
    SPARE_MIN_DONE,
    SPARE_MIN_S,
    WAITING_FOR_JOB,
    Ask,
    ImageSpec,
    ImageState,
    ImageStatus,
    JobSpec,
    JobState,
    JobStatus,
    Lease,
    Question,
    QuestionState,
    QueueStats,
    Resource,
    TaskState,
    added,
    check_worker_resource,
    machine_of,
    takes,
)
from georeg.jobs.orchestrator import JobStateError, LeaseLostError, UnknownJobError

#: Defaults: jobs admitted at once (FR-JOB-005: "up to 10 concurrent jobs", which Lior
#: confirmed on 12 Dec means at most 10 running, more waiting in order, none refused),
#: lease length, tries per task.
MAX_ADMITTED = 10
LEASE_S = 60.0
MAX_ATTEMPTS = 3

_ACTIVE = JOB_ACTIVE
#: Image states whose ready tasks are handed out.
_CLAIMABLE = frozenset({ImageState.WAITING, ImageState.RUNNING})


@dataclass(slots=True)
class _Task:
    id: str
    stage: int
    index: int
    state: TaskState = TaskState.BLOCKED
    attempts: int = 0
    worker: str = ""
    expires_at: float = 0.0
    progress: float = 0.0
    started: float = 0.0  # when this try was leased
    #: A second copy, on another machine, of a task running far longer than expected
    #: (StageSpec.spare): its worker, when it started, and its lease's end ("": none).
    spare: str = ""
    spare_started: float = 0.0
    spare_until: float = 0.0


@dataclass(slots=True)
class _Image:
    spec: ImageSpec
    stages: list[list[_Task]]  # the tasks of each stage
    stage: int = 0  # the stage running or next to run
    state: ImageState = ImageState.WAITING
    message: str = ""
    #: The current stage's ready tasks, in order, and how many of its tasks are not done.
    ready: deque[_Task] = field(default_factory=deque)
    left: int = 0
    #: Waiting at a whole-job stage for the job's other images.
    held: bool = False
    #: The machine that took the image's first task: its other tasks prefer it.
    node: str | None = None
    #: How long each finished task of the current stage took (for spare copies).
    took: list[float] = field(default_factory=list)

    @property
    def tasks(self) -> list[_Task]:
        return [t for stage in self.stages for t in stage]


@dataclass(slots=True)
class _Question:
    id: str
    image: str
    ask: Ask
    asked_at: float
    state: QuestionState = QuestionState.OPEN
    answer: str = ""
    answered_by: str = ""


@dataclass(slots=True)
class _Job:
    id: str
    spec: JobSpec
    order: int
    submitted_at: float
    images: list[_Image]
    state: JobState = JobState.QUEUED
    paused: bool = False
    events: list[str] = field(default_factory=list)
    #: Whether any image has a whole-job stage.
    whole_job: bool = False
    questions: list[_Question] = field(default_factory=list)
    #: When it was last queued, and whether images were added to it.
    queued_at: float = 0.0
    grown: bool = False

    def open_questions(self, image: str) -> list[_Question]:
        return [q for q in self.questions
                if q.image == image and q.state is QuestionState.OPEN]  # fmt: skip


def _waits(job: _Job) -> bool:
    """Whether the job waits only on the user's answers: every image not ended asks."""
    left = [i.state for i in job.images if i.state not in IMAGE_ENDED]
    return bool(left) and all(s is ImageState.ASKING for s in left)


def _early(job: _Job) -> bool:
    """Whether the job, though queued, runs the coordinator's tasks."""
    return job.state is JobState.QUEUED and not job.paused


def _downloads(job: _Job) -> bool:
    """Whether the queued job waits for the coordinator's tasks: some are left to run, or
    only paused ones are and no other image could use a place. One that images were added
    to waits for none of theirs once any image is past its own."""
    if job.grown and any(i.state in _CLAIMABLE and i.ready and i.spec.stages[i.stage].resource
                         is not Resource.COORDINATOR for i in job.images):  # fmt: skip
        return False
    left = [i for i in job.images if i.state not in IMAGE_ENDED
            and i.spec.stages[i.stage].resource is Resource.COORDINATOR]  # fmt: skip
    if any(i.state in _CLAIMABLE for i in left):
        return True
    return bool(left) and all(i.state in IMAGE_ENDED or i.state is ImageState.PAUSED
                              for i in job.images)  # fmt: skip


class MemoryOrchestrator:
    """See :class:`georeg.jobs.orchestrator.Orchestrator`. Thread-safe."""

    def __init__(
        self,
        *,
        max_admitted: int = MAX_ADMITTED,
        lease_s: float = LEASE_S,
        max_attempts: int = MAX_ATTEMPTS,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        spare_min_s: float = SPARE_MIN_S,
    ) -> None:
        if max_admitted < 1 or lease_s <= 0 or max_attempts < 1:
            raise ValueError("max_admitted, lease_s and max_attempts must be positive")
        self.max_admitted, self.lease_s, self.max_attempts = max_admitted, lease_s, max_attempts
        self.spare_min_s = spare_min_s
        # Leases are timed on a monotonic clock, so a step of the wall clock (NTP) does not
        # expire them all at once; submission times are wall times, for users.
        self._clock, self._wall = clock, wall
        self._jobs: dict[str, _Job] = {}
        self._tasks: dict[str, tuple[_Job, _Image, _Task]] = {}
        #: (expires_at, task id, try) of every lease given or renewed; stale entries are
        #: skipped when they come up, so a sweep looks only at leases that ran out.
        self._expiry: list[tuple[float, str, int]] = []
        self._active: list[_Job] = []  # the jobs not done or stopped, in submission order
        self._order = itertools.count()
        self._lock = threading.Lock()
        #: The GPU workers, and when any of them last claimed or renewed (CPU workers need
        #: no record: only "is a GPU on line?" is asked).
        self._gpus: set[str] = set()
        self._gpu_seen = -math.inf

    # ------------------------------------------------------------------ submit and admit

    def submit(self, spec: JobSpec, job_id: str | None = None) -> str:
        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id].id
            job = _Job(
                job_id or uuid.uuid4().hex,
                spec,
                next(self._order),
                self._wall(),
                [],
                whole_job=any(s.whole_job for i in spec.images for s in i.stages),
                queued_at=self._wall(),
            )
            self._append(job, spec.images, 0)
            self._jobs[job.id] = job
            self._active.append(job)
            job.events.append(spec.submitted())
            self._admit()
            return job.id

    def _append(self, job: _Job, images: Iterable[ImageSpec], first: int) -> None:
        """Add ``images`` to the job, their tasks numbered from ``first``, and open them."""
        ids = itertools.count(first)
        for ispec in images:
            image = _Image(ispec, [[_Task(f"{job.id}.{next(ids)}", s, i)
                                    for i in range(st.tasks)]
                                   for s, st in enumerate(ispec.stages)])  # fmt: skip
            for task in image.tasks:
                self._tasks[task.id] = (job, image, task)
            self._open_stage(image, 0)
            job.images.append(image)

    def extend(self, job_id: str, more: Callable[[str], JobSpec]) -> None:
        with self._lock:
            job = self._job(job_id)
            spec = more(job.spec.payload)
            spec.check_added()
            there = {i.spec.name: i for i in job.images}
            fresh = tuple(i for i in spec.images if i.name not in there)
            again = [i for s in spec.images if (i := there.get(s.name)) is not None
                     and i.state in (ImageState.STOPPED, ImageState.FAILED)]  # fmt: skip
            if not fresh and not again:
                return
            tasks = job.spec.tasks
            # JobSpec's own checks: how much one job holds
            job.spec = JobSpec(job.spec.owner, job.spec.images + fresh, spec.payload)
            self._append(job, fresh, tasks)
            for image in again:
                self._start_over(image)
            job.events.append(added(len(fresh), len(again)))
            job.grown = True
            if job.state not in _ACTIVE:
                self._requeue_job(job)
            elif job.state is not JobState.QUEUED:
                # It goes behind the others: its new images take no one's turn.
                job.order = next(self._order)
                self._active.remove(job)
                self._active.append(job)
            self._admit()

    def _requeue_job(self, job: _Job) -> None:
        """An ended job again, at the end of the queue."""
        job.state, job.paused, job.order = JobState.QUEUED, False, next(self._order)
        job.queued_at = self._wall()
        self._active.append(job)

    def _admit(self) -> None:
        """Admits queued jobs, in order, while fewer than max_admitted admitted jobs hold a
        slot. A job waiting only on the user's answers holds none (Lior, 13 Dec): an
        answered one carries on at once, even if that briefly runs one job more. Nor is a
        job admitted while the coordinator still has tasks of it to run."""
        queued = [j for j in self._active if j.state is JobState.QUEUED and not _downloads(j)]
        if not queued:
            return
        held = sum(1 for j in self._active if j.state is not JobState.QUEUED and not _waits(j))
        for job in queued[: max(self.max_admitted - held, 0)]:
            job.state = JobState.PAUSED if job.paused else JobState.RUNNING
            job.events.append("admitted")

    # ------------------------------------------------------------------------- workers

    def claim(self, worker: str, resource: Resource) -> Lease | None:
        resource = check_worker_resource(resource, coordinator=True)
        with self._lock:
            self._expire()
            now = self._clock()
            if resource is Resource.GPU:
                self._gpus.add(worker)
                self._gpu_seen = now
            wanted = takes(resource, self._gpu_seen >= now - self.lease_s)
            # The coordinator's tasks settle no machine: a worker's first one does.
            node = None if resource is Resource.COORDINATOR else machine_of(worker)
            jobs = [j for j in self._active if j.state is JobState.RUNNING]
            if resource is Resource.COORDINATOR:
                # Queued jobs too; first those with one behind them, whose files are here.
                jobs = [j for j in self._active if j.state is JobState.RUNNING or _early(j)]
                # (not so once images were added).
                jobs.sort(key=lambda j: j.grown or not any(i.stage for i in j.images))
            for job in jobs:
                # As the PostgreSQL claim's order: the machine's own image, a fresh one,
                # then another machine's; the first of the best rank.
                best: _Image | None = None
                rank = 3
                for image in job.images:
                    if image.state not in _CLAIMABLE:
                        continue
                    if image.ready and image.spec.stages[image.stage].resource in wanted:
                        r = 0 if image.node == node else 1 if image.node is None else 2
                        if r < rank:
                            best, rank = image, r
                            if r == 0:
                                break
                if best is not None:
                    task = best.ready.popleft()
                    task.state, task.worker = TaskState.LEASED, worker
                    task.attempts += 1
                    task.progress, task.started, task.spare = 0.0, now, ""
                    self._lease_until(task, now + self.lease_s)
                    best.state = ImageState.RUNNING
                    if best.node is None:
                        best.node = node
                    return self._lease(job, best, task)
            return None if node is None else self._spare(worker, node, wanted, now)

    def _spare(
        self, worker: str, node: str, wanted: frozenset[Resource], now: float
    ) -> Lease | None:
        """With nothing ready for it: a second copy of a task of a spare stage that has run
        SPARE_AFTER times its stage's median, on another machine, in job order."""
        for job in self._active:
            if job.state is not JobState.RUNNING:
                continue
            for image in job.images:
                stage = image.spec.stages[image.stage]
                if (
                    image.state not in _CLAIMABLE
                    or not stage.spare
                    or stage.resource not in wanted
                    or len(image.took) < SPARE_MIN_DONE
                ):
                    continue  # fmt: skip
                median = statistics.median(image.took)
                due = max(SPARE_AFTER * median, self.spare_min_s)
                for task in image.stages[image.stage]:
                    if (task.state is TaskState.LEASED and now - task.started > due
                            and machine_of(task.worker) != node
                            and not (task.spare and task.spare_until >= now)):  # fmt: skip
                        task.spare, task.spare_started = worker, now
                        task.spare_until = now + self.lease_s
                        job.events.append(
                            f"{image.spec.name}: {stage.kind} task {task.index + 1} also run "
                            f"on {worker} (running {now - task.started:.0f} s, the stage's "
                            f"median {median:.0f} s)"
                        )
                        return self._lease(job, image, task, spare=True)
        return None

    def _lease(self, job: _Job, image: _Image, task: _Task, *, spare: bool = False) -> Lease:
        stage = image.spec.stages[task.stage]
        worker, until = (task.spare, task.spare_until) if spare else (task.worker, task.expires_at)
        return Lease(task.id, job.id, image.spec.name, task.stage, stage.kind, task.index,
                     stage.resource, worker, until, task.attempts, self.lease_s)  # fmt: skip

    @staticmethod
    def _is_spare(task: _Task, lease: Lease) -> bool:
        return bool(task.spare) and lease.worker == task.spare != task.worker

    def _held(self, lease: Lease) -> tuple[_Job, _Image, _Task]:
        found = self._tasks.get(lease.task_id)
        if found is None:
            raise LeaseLostError(f"task {lease.task_id} no longer exists (its job was deleted)")
        job, image, task = found
        spare = task.state is TaskState.LEASED and self._is_spare(task, lease)
        if (task.state is not TaskState.LEASED or task.attempts != lease.attempt
                or (task.worker != lease.worker and not spare)):  # fmt: skip
            raise LeaseLostError(f"task {lease.task_id} is no longer leased to {lease.worker} "
                                 f"for try {lease.attempt} (it is {task.state.value})")  # fmt: skip
        if spare:
            if task.spare_until < self._clock():
                task.spare = ""
                raise LeaseLostError(f"task {lease.task_id}: the lease of {lease.worker} ran out")
            return job, image, task
        if task.expires_at < self._clock():
            self._requeue(job, image, task, f"the lease of {lease.worker} ran out")
            raise LeaseLostError(f"task {lease.task_id}: the lease of {lease.worker} ran out")
        return job, image, task

    def check(self, lease: Lease) -> Lease:
        with self._lock:
            job, image, task = self._held(lease)
            return self._lease(job, image, task, spare=self._is_spare(task, lease))

    def renew(self, lease: Lease, progress: float | None = None, message: str = "") -> Lease:
        with self._lock:
            job, image, task = self._held(lease)
            if progress is not None:
                if not 0.0 <= progress <= 1.0:
                    raise ValueError(f"progress is 0 to 1, got {progress}")
                task.progress = max(task.progress, progress)  # either copy: only forward
            if message and not self._is_spare(task, lease):  # the first copy speaks
                image.message = message
            if lease.worker in self._gpus:
                self._gpu_seen = self._clock()
            if self._is_spare(task, lease):
                task.spare_until = self._clock() + self.lease_s
                return self._lease(job, image, task, spare=True)
            self._lease_until(task, self._clock() + self.lease_s)
            return self._lease(job, image, task)

    def complete(self, lease: Lease) -> None:
        with self._lock:
            job, image, task = self._held(lease)
            started = task.spare_started if self._is_spare(task, lease) else task.started
            image.took.append(self._clock() - started)
            task.state, task.progress, task.spare = TaskState.DONE, 1.0, ""
            image.left -= 1
            if image.left == 0:
                if task.stage + 1 < len(image.spec.stages):
                    self._next_stage(job, image, task.stage + 1)
                    if job.state is JobState.QUEUED:  # its downloads may all be there
                        self._admit()
                else:
                    self._end_image(job, image, ImageState.SUCCEEDED, "succeeded")

    def fail(self, lease: Lease, error: str, *, retry: bool = True) -> None:
        with self._lock:
            job, image, task = self._held(lease)
            if self._is_spare(task, lease):  # the first copy runs on: not a try, nor the end
                task.spare = ""
                job.events.append(f"{image.spec.name}: the copy on {lease.worker} failed "
                                  f"({error}); the first runs on")  # fmt: skip
                return
            if retry and self._promote(job, image, task, error):
                return
            if retry and task.attempts < self.max_attempts:
                self._requeue(job, image, task, error)
            else:
                task.state = TaskState.FAILED
                kind = image.spec.stages[task.stage].kind
                self._end_image(job, image, ImageState.FAILED, f"{kind} failed: {error}")

    def expire(self) -> list[str]:
        with self._lock:
            return self._expire()

    # ------------------------------------------------------------------- questions

    def ask(self, lease: Lease, ask: Ask) -> str:
        with self._lock:
            job, image, task = self._held(lease)
            if self._is_spare(task, lease):  # the first copy asks, if it must
                task.spare = ""
                raise LeaseLostError(f"task {lease.task_id}: a copy does not ask; dropped")
            name = image.spec.name
            for old in job.open_questions(name):
                if old.ask.key == ask.key:
                    old.state = QuestionState.WITHDRAWN
            question = _Question(uuid.uuid4().hex, name, ask, self._wall())
            job.questions.append(question)
            # Back to the front of the queue, this try not counted: nothing went wrong.
            task.state, task.worker, task.progress = TaskState.READY, "", 0.0
            task.attempts -= 1
            image.ready.appendleft(task)
            if image.state is not ImageState.PAUSED:  # a user's pause stands
                image.state = ImageState.ASKING
            image.message = f"needs your input: {ask.text}"
            job.events.append(f"{name}: asked ({ask.key}): {ask.text}")
            if _waits(job):
                self._admit()
            return question.id

    def answer(self, job_id: str, question_id: str, answer: str, by: str) -> None:
        with self._lock:
            job = self._job(job_id)
            q = next((q for q in job.questions if q.id == question_id), None)
            if q is None:
                raise UnknownJobError(f"job {job_id} has no question {question_id}")
            if q.state is not QuestionState.OPEN:
                raise JobStateError(f"question {question_id} is {q.state.value}")
            q.ask.check_answer(answer)
            q.state, q.answer, q.answered_by = QuestionState.ANSWERED, answer, by
            job.events.append(f"{q.image}: {q.ask.key} answered {answer!r} by {by}")
            image = self._image(job, q.image)
            if image.state is ImageState.ASKING and not job.open_questions(q.image):
                image.state, image.message = self._unpaused(image), ""

    def answers(self, job_id: str, image: str) -> dict[str, str]:
        with self._lock:
            job = self._job(job_id)
            self._image(job, image)
            return {q.ask.key: q.answer for q in job.questions
                    if q.image == image and q.state is QuestionState.ANSWERED}  # fmt: skip

    def questions(self, job_id: str | None = None, *, open_only: bool = True) -> list[Question]:
        with self._lock:
            if job_id is not None:
                jobs = [self._job(job_id)]
            else:
                jobs = sorted(self._jobs.values(), key=lambda j: j.order)
            found = [(j, q) for j in jobs for q in j.questions
                     if not open_only or q.state is QuestionState.OPEN]  # fmt: skip
            found.sort(key=lambda jq: jq[1].asked_at)  # stable: ties keep submission order
            return [Question(q.id, j.id, j.spec.owner, q.image, q.ask, q.asked_at, q.state,
                             q.answer, q.answered_by) for j, q in found]  # fmt: skip

    @staticmethod
    def _unpaused(image: _Image) -> ImageState:
        """An image's state once it may run again."""
        running = any(t.state in (TaskState.LEASED, TaskState.DONE) for t in image.tasks)
        return ImageState.RUNNING if running else ImageState.WAITING

    def _lease_until(self, task: _Task, until: float) -> None:
        task.expires_at = until
        heapq.heappush(self._expiry, (until, task.id, task.attempts))

    def _expire(self) -> list[str]:
        now, out = self._clock(), []
        while self._expiry and self._expiry[0][0] < now:
            until, task_id, attempt = heapq.heappop(self._expiry)
            found = self._tasks.get(task_id)
            if found is None:
                continue  # deleted
            job, image, task = found
            # Skip entries that a renewal, a report, a cancellation (a sibling's failure in
            # this sweep included) or a later try replaced.
            if (task.state is TaskState.LEASED and task.attempts == attempt
                    and task.expires_at == until):  # fmt: skip
                self._requeue(job, image, task, f"the lease of {task.worker} ran out")
                out.append(task.id)
        return out

    def _promote(self, job: _Job, image: _Image, task: _Task, why: str) -> bool:
        """Whether a live copy of ``task`` takes its place, its first copy ended by ``why``."""
        if not task.spare or task.spare_until < self._clock():
            return False
        _forget_node(image, task.worker)
        job.events.append(f"{image.spec.name}: {image.spec.stages[task.stage].kind} task "
                          f"{task.index + 1} goes on on {task.spare} ({why})")  # fmt: skip
        task.worker, task.started, task.spare = task.spare, task.spare_started, ""
        self._lease_until(task, task.spare_until)
        return True

    def _requeue(self, job: _Job, image: _Image, task: _Task, why: str) -> None:
        """Hand the task to its live copy, or queue it again, or fail its image on its
        last try."""
        if self._promote(job, image, task, why):
            return
        kind = image.spec.stages[task.stage].kind
        name = f"{image.spec.name}: {kind} task {task.index + 1}"
        if task.attempts >= self.max_attempts:
            task.state = TaskState.FAILED
            self._end_image(job, image, ImageState.FAILED,
                            f"{kind} failed after {task.attempts} tries: {why}")  # fmt: skip
            return
        _forget_node(image, task.worker)
        task.state, task.worker, task.progress, task.spare = TaskState.READY, "", 0.0, ""
        image.ready.append(task)
        job.events.append(f"{name} queued again ({why})")

    def _next_stage(self, job: _Job, image: _Image, stage: int) -> None:
        if not image.spec.stages[stage].whole_job:
            self._open_stage(image, stage)
            return
        image.stage, image.message, image.held = stage, WAITING_FOR_JOB, True
        image.ready.clear()
        image.left = len(image.stages[stage])
        self._release(job)

    def _release(self, job: _Job) -> None:
        """Open the whole-job stages that every image of ``job`` has reached or ended."""
        if not job.whole_job:
            return  # most jobs: nothing to look at
        held = [i for i in job.images if i.held and i.state not in IMAGE_ENDED]
        if not held:
            return
        behind = min(i.stage for i in job.images if i.state not in IMAGE_ENDED)
        for image in held:
            if image.stage <= behind:
                self._open_stage(image, image.stage)

    def _open_stage(self, image: _Image, stage: int) -> None:
        image.stage, image.message, image.held = (
            stage,
            "",
            False,
        )  # the last stage's step no longer applies
        image.ready = deque(image.stages[stage])
        image.left = len(image.ready)
        image.took = []
        for t in image.ready:
            t.state = TaskState.READY

    def _end_image(self, job: _Job, image: _Image, state: ImageState, why: str) -> None:
        image.state, image.message = state, why
        image.ready.clear()
        if state is not ImageState.SUCCEEDED:  # a succeeding image has no open question
            for q in job.open_questions(image.spec.name):
                q.state = QuestionState.WITHDRAWN
        for t in image.tasks:
            if t.state in (TaskState.BLOCKED, TaskState.READY, TaskState.LEASED):
                t.state = TaskState.CANCELLED
        if state is not ImageState.SUCCEEDED:
            job.events.append(f"{image.spec.name}: {why}")
        self._release(job)  # an image that ends no longer holds the others back
        if job.state in _ACTIVE and all(i.state in IMAGE_ENDED for i in job.images):
            job.state = JobState.DONE
            job.events.append("done")
            self._active.remove(job)
            self._admit()
        elif _waits(job) or job.state is JobState.QUEUED:
            # The rest only wait for the user (the job frees its slot), or have downloaded.
            self._admit()

    # ------------------------------------------------------------------------- control

    def _job(self, job_id: str) -> _Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise UnknownJobError(f"no job {job_id}")
        return job

    @staticmethod
    def _image(job: _Job, name: str) -> _Image:
        found = next((i for i in job.images if i.spec.name == name), None)
        if found is None:
            raise UnknownJobError(f"job {job.id} has no image {name}")
        return found

    def pause(self, job_id: str, image: str | None = None) -> None:
        self._set_paused(job_id, image, paused=True)

    def resume(self, job_id: str, image: str | None = None) -> None:
        self._set_paused(job_id, image, paused=False)

    def _set_paused(self, job_id: str, name: str | None, *, paused: bool) -> None:
        verb = "paused" if paused else "resumed"
        with self._lock:
            job = self._job(job_id)
            if job.state not in _ACTIVE:
                raise JobStateError(f"job {job_id} is {job.state.value}: it cannot be {verb}")
            if name is not None:
                image = self._image(job, name)
                if image.state in IMAGE_ENDED:
                    raise JobStateError(f"image {name} is {image.state.value}: it cannot be "
                                        f"{verb}")  # fmt: skip
                if paused:
                    image.state = ImageState.PAUSED
                elif job.open_questions(name):  # still waiting for the user
                    image.state = ImageState.ASKING
                    if _waits(job):
                        self._admit()
                else:
                    image.state = self._unpaused(image)
                job.events.append(f"{name}: {verb}")
                if job.state is JobState.QUEUED:  # a paused download holds the rest no longer
                    self._admit()
                return
            job.paused = paused
            if job.state is not JobState.QUEUED:
                job.state = JobState.PAUSED if paused else JobState.RUNNING
            job.events.append(verb)

    def stop(self, job_id: str, image: str | None = None) -> None:
        with self._lock:
            job = self._job(job_id)
            if job.state not in _ACTIVE:
                raise JobStateError(f"job {job_id} is {job.state.value}: it cannot be stopped")
            if image is not None:
                found = self._image(job, image)
                if found.state in IMAGE_ENDED:
                    raise JobStateError(f"image {image} is {found.state.value}: it cannot be "
                                        "stopped")  # fmt: skip
                self._end_image(job, found, ImageState.STOPPED, "stopped")
                return
            job.state = JobState.STOPPED
            self._active.remove(job)
            for i in job.images:
                if i.state not in IMAGE_ENDED:
                    self._end_image(job, i, ImageState.STOPPED, "stopped")
            job.events.append("stopped")
            self._admit()

    def rerun(self, job_id: str) -> None:
        with self._lock:
            job = self._job(job_id)
            if job.state in _ACTIVE:
                raise JobStateError(f"job {job_id} is {job.state.value}: stop it first")
            for image in job.images:
                if image.state is ImageState.SUCCEEDED:
                    continue
                self._start_over(image)
            job.events.append("queued again (re-run)")
            if all(i.state in IMAGE_ENDED for i in job.images):  # every image had succeeded
                job.state, job.paused, job.order = JobState.DONE, False, next(self._order)
                job.events.append("done")
            else:
                self._requeue_job(job)
                self._admit()

    def _start_over(self, image: _Image) -> None:
        image.state, image.message, image.node = ImageState.WAITING, "", None
        for t in image.tasks:
            t.state, t.attempts, t.worker, t.progress = TaskState.BLOCKED, 0, "", 0.0
        self._open_stage(image, 0)

    def delete(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is None:
                raise UnknownJobError(f"no job {job_id}")
            if job in self._active:
                self._active.remove(job)
            for image in job.images:
                for t in image.tasks:
                    del self._tasks[t.id]
            self._admit()

    def log(self, job_id: str, event: str) -> None:
        with self._lock:
            self._job(job_id).events.append(event)

    # -------------------------------------------------------------------------- status

    def payload(self, job_id: str) -> str:
        with self._lock:
            return self._job(job_id).spec.payload

    def change_payload(self, lease: Lease, change: Callable[[str], str]) -> None:
        with self._lock:
            job, _, _ = self._held(lease)
            job.spec = replace(job.spec, payload=change(job.spec.payload))

    def status(self, job_id: str) -> JobStatus:
        with self._lock:
            return self._status(self._job(job_id))

    def jobs(self) -> list[JobStatus]:
        with self._lock:
            positions = {j.id: n for n, j in enumerate(self._active)}
            return [self._status(j, positions)
                    for j in sorted(self._jobs.values(), key=lambda j: j.order)]  # fmt: skip

    def queue_stats(self) -> QueueStats:
        with self._lock:
            # The jobs in play only: a scrape's time under the lock does not grow with
            # the jobs already ended.
            jobs = Counter(j.state.value for j in self._active)
            tasks = Counter((t.state.value, image.spec.stages[t.stage].resource.value)
                            for job in self._active if job.state is JobState.RUNNING or _early(job)
                            for image in job.images for stage in image.stages for t in stage
                            if t.state in (TaskState.READY, TaskState.LEASED)
                            and (job.state is JobState.RUNNING or image.spec.stages[t.stage]
                                 .resource is Resource.COORDINATOR))  # fmt: skip
            waiting = [j.queued_at for j in self._active if _early(j) and not _downloads(j)]
            wait = self._wall() - min(waiting) if waiting else 0.0
            return QueueStats(dict(jobs), dict(tasks), max(wait, 0.0))

    def _status(self, job: _Job, positions: dict[str, int] | None = None) -> JobStatus:
        if positions is None:
            positions = {j.id: n for n, j in enumerate(self._active)}
        position = positions.get(job.id)
        return JobStatus(job.id, job.spec.owner, job.state, job.submitted_at, position,
                         tuple(_image_status(i) for i in job.images),
                         tuple(job.events), job.paused)  # fmt: skip


def _image_status(image: _Image) -> ImageStatus:
    tasks = image.tasks
    done = sum(t.state is TaskState.DONE for t in tasks)
    running = sum(t.progress for t in tasks if t.state is TaskState.LEASED)
    total = len(tasks)
    stage, message = image.stage, image.message
    if image.state in IMAGE_ENDED:
        stage = len(image.spec.stages)
    elif not message:
        spec = image.spec.stages[stage]
        message = f"{spec.kind}: {spec.tasks - image.left} of {spec.tasks} done"
    progress = 1.0 if image.state is ImageState.SUCCEEDED else (done + running) / total
    return ImageStatus(image.spec.name, image.state, stage, done, total, progress, message)


def _forget_node(image: _Image, worker: str) -> None:
    """A task of ``worker``'s left it (its machine may be gone): if the image kept to that
    machine, it is anyone's again."""
    if image.node == machine_of(worker):
        image.node = None
