"""The orchestrator in one process's memory: the reference implementation of
:class:`georeg.jobs.orchestrator.Orchestrator`, for tests and single-run tools.

It does not survive a restart; the persistent queue (FR-JOB-007) is a second
implementation held to the same contract tests.
"""

from __future__ import annotations

import heapq
import itertools
import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from georeg.jobs.model import (
    IMAGE_ENDED,
    JOB_ACTIVE,
    WAITING_FOR_JOB,
    ImageSpec,
    ImageState,
    ImageStatus,
    JobSpec,
    JobState,
    JobStatus,
    Lease,
    Resource,
    TaskState,
    check_worker_resource,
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

    @property
    def tasks(self) -> list[_Task]:
        return [t for stage in self.stages for t in stage]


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
    ) -> None:
        if max_admitted < 1 or lease_s <= 0 or max_attempts < 1:
            raise ValueError("max_admitted, lease_s and max_attempts must be positive")
        self.max_admitted, self.lease_s, self.max_attempts = max_admitted, lease_s, max_attempts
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

    def submit(self, spec: JobSpec) -> str:
        with self._lock:
            job = _Job(
                uuid.uuid4().hex,
                spec,
                next(self._order),
                self._wall(),
                [],
                whole_job=any(s.whole_job for i in spec.images for s in i.stages),
            )
            ids = itertools.count()
            for ispec in spec.images:
                image = _Image(ispec, [[_Task(f"{job.id}.{next(ids)}", s, i)
                                        for i in range(st.tasks)]
                                       for s, st in enumerate(ispec.stages)])  # fmt: skip
                for task in image.tasks:
                    self._tasks[task.id] = (job, image, task)
                self._open_stage(image, 0)
                job.images.append(image)
            self._jobs[job.id] = job
            self._active.append(job)
            job.events.append(f"submitted by {spec.owner} with {len(spec.images)} images")
            self._admit()
            return job.id

    def _admit(self) -> None:
        for job in self._active[: self.max_admitted]:
            if job.state is JobState.QUEUED:
                job.state = JobState.PAUSED if job.paused else JobState.RUNNING
                job.events.append("admitted")

    # ------------------------------------------------------------------------- workers

    def claim(self, worker: str, resource: Resource) -> Lease | None:
        resource = check_worker_resource(resource)
        with self._lock:
            self._expire()
            now = self._clock()
            if resource is Resource.GPU:
                self._gpus.add(worker)
                self._gpu_seen = now
            wanted = takes(resource, self._gpu_seen >= now - self.lease_s)
            for job in self._active[: self.max_admitted]:
                if job.state is not JobState.RUNNING:
                    continue
                for image in job.images:
                    if image.state is ImageState.PAUSED or image.state in IMAGE_ENDED:
                        continue
                    if image.ready and image.spec.stages[image.stage].resource in wanted:
                        task = image.ready.popleft()
                        task.state, task.worker = TaskState.LEASED, worker
                        task.attempts += 1
                        task.progress = 0.0
                        self._lease_until(task, now + self.lease_s)
                        image.state = ImageState.RUNNING
                        return self._lease(job, image, task)
            return None

    def _lease(self, job: _Job, image: _Image, task: _Task) -> Lease:
        stage = image.spec.stages[task.stage]
        return Lease(task.id, job.id, image.spec.name, task.stage, stage.kind, task.index,
                     stage.resource, task.worker, task.expires_at, task.attempts,
                     self.lease_s)  # fmt: skip

    def _held(self, lease: Lease) -> tuple[_Job, _Image, _Task]:
        found = self._tasks.get(lease.task_id)
        if found is None:
            raise LeaseLostError(f"task {lease.task_id} no longer exists (its job was deleted)")
        job, image, task = found
        if (task.state is not TaskState.LEASED or task.worker != lease.worker
                or task.attempts != lease.attempt):  # fmt: skip
            raise LeaseLostError(f"task {lease.task_id} is no longer leased to {lease.worker} "
                                 f"for try {lease.attempt} (it is {task.state.value})")  # fmt: skip
        if task.expires_at < self._clock():
            self._requeue(job, image, task, f"the lease of {lease.worker} ran out")
            raise LeaseLostError(f"task {lease.task_id}: the lease of {lease.worker} ran out")
        return job, image, task

    def renew(self, lease: Lease, progress: float | None = None, message: str = "") -> Lease:
        with self._lock:
            job, image, task = self._held(lease)
            if progress is not None:
                if not 0.0 <= progress <= 1.0:
                    raise ValueError(f"progress is 0 to 1, got {progress}")
                task.progress = progress
            if message:
                image.message = message
            if lease.worker in self._gpus:
                self._gpu_seen = self._clock()
            self._lease_until(task, self._clock() + self.lease_s)
            return self._lease(job, image, task)

    def complete(self, lease: Lease) -> None:
        with self._lock:
            job, image, task = self._held(lease)
            task.state, task.progress = TaskState.DONE, 1.0
            image.left -= 1
            if image.left == 0:
                if task.stage + 1 < len(image.spec.stages):
                    self._next_stage(job, image, task.stage + 1)
                else:
                    self._end_image(job, image, ImageState.SUCCEEDED, "succeeded")

    def fail(self, lease: Lease, error: str, *, retry: bool = True) -> None:
        with self._lock:
            job, image, task = self._held(lease)
            if retry and task.attempts < self.max_attempts:
                self._requeue(job, image, task, error)
            else:
                task.state = TaskState.FAILED
                kind = image.spec.stages[task.stage].kind
                self._end_image(job, image, ImageState.FAILED, f"{kind} failed: {error}")

    def expire(self) -> list[str]:
        with self._lock:
            return self._expire()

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

    def _requeue(self, job: _Job, image: _Image, task: _Task, why: str) -> None:
        kind = image.spec.stages[task.stage].kind
        name = f"{image.spec.name}: {kind} task {task.index + 1}"
        if task.attempts >= self.max_attempts:
            task.state = TaskState.FAILED
            self._end_image(job, image, ImageState.FAILED,
                            f"{kind} failed after {task.attempts} tries: {why}")  # fmt: skip
            return
        task.state, task.worker, task.progress = TaskState.READY, "", 0.0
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
        for t in image.ready:
            t.state = TaskState.READY

    def _end_image(self, job: _Job, image: _Image, state: ImageState, why: str) -> None:
        image.state, image.message = state, why
        image.ready.clear()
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
                running = any(t.state in (TaskState.LEASED, TaskState.DONE) for t in image.tasks)
                image.state = ImageState.PAUSED if paused else (
                    ImageState.RUNNING if running else ImageState.WAITING)  # fmt: skip
                job.events.append(f"{name}: {verb}")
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
                image.state, image.message = ImageState.WAITING, ""
                for t in image.tasks:
                    t.state, t.attempts, t.worker, t.progress = TaskState.BLOCKED, 0, "", 0.0
                self._open_stage(image, 0)
            job.state, job.paused, job.order = JobState.QUEUED, False, next(self._order)
            job.events.append("queued again (re-run)")
            if all(i.state in IMAGE_ENDED for i in job.images):  # every image had succeeded
                job.state = JobState.DONE
                job.events.append("done")
            else:
                self._active.append(job)
                self._admit()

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

    def events(self, prefix: str) -> list[tuple[str, str]]:
        with self._lock:
            return [(j.id, e) for j in self._jobs.values() for e in j.events
                    if e.startswith(prefix)]  # fmt: skip

    def payload(self, job_id: str) -> str:
        with self._lock:
            return self._job(job_id).spec.payload

    def status(self, job_id: str) -> JobStatus:
        with self._lock:
            return self._status(self._job(job_id))

    def jobs(self) -> list[JobStatus]:
        with self._lock:
            positions = {j.id: n for n, j in enumerate(self._active)}
            return [self._status(j, positions)
                    for j in sorted(self._jobs.values(), key=lambda j: j.order)]  # fmt: skip

    def _status(self, job: _Job, positions: dict[str, int] | None = None) -> JobStatus:
        if positions is None:
            positions = {j.id: n for n, j in enumerate(self._active)}
        position = positions.get(job.id)
        return JobStatus(job.id, job.spec.owner, job.state, job.submitted_at, position,
                         tuple(_image_status(i) for i in job.images),
                         tuple(job.events))  # fmt: skip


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
