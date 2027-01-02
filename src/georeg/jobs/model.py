"""The job model the queue works on (SRS section 7; plan, Phase 2).

A job is a list of images. Each image runs its stages in order (ingest, orthorectify,
mask, match, adjust, verify, export, report: FR-JOB-002); a stage is one or more tasks that
may run in parallel (one per tile batch when matching), each on a GPU or a CPU worker. A
stage's tasks become ready when every task of the stage before it is done. Each image
succeeds or fails on its own (FR-JOB-008).

These are plain values: an orchestrator (:mod:`georeg.jobs.orchestrator`) owns their state
and hands out copies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

#: Upper bounds on one job, so a single submission cannot flood the queue.
MAX_IMAGES = 10_000
MAX_STAGES = 32
MAX_TASKS = 100_000
#: Largest payload a job carries, in bytes of UTF-8 (a 10,000-image mission is about 3 MB).
MAX_PAYLOAD_BYTES = 8 * 1024 * 1024
#: A joint mission's early export of an image (its provisional RPC and QA JSON), in the
#: image's output folder until its final export replaces it.
PROVISIONAL = "provisional"


class Resource(StrEnum):
    """What a task runs on. GPU and CPU tasks are scheduled separately (FR-JOB-002).

    A worker runs ``GPU`` or ``CPU`` tasks. A ``GPU_PREFERRED`` task goes to a GPU worker
    when any is on line, and to a CPU worker when none is (Lior, 12 Dec: the run adapts to
    the hardware there is at the time, and to GPU machines that join later). A
    ``COORDINATOR`` task runs in the coordinator itself, never on a worker: a mission's
    downloads, which need the map services' passwords and a way out to them."""

    GPU = "gpu"
    CPU = "cpu"
    GPU_PREFERRED = "gpu-preferred"
    COORDINATOR = "coordinator"


def check_worker_resource(resource: Resource | str, *, coordinator: bool = False) -> Resource:
    """``resource`` as a worker's: GPU or CPU, or (``coordinator``: the caller is within the
    coordinator) the coordinator's own."""
    if resource is Resource.GPU or resource is Resource.CPU:
        return resource  # the usual case, without a lookup
    r = Resource(resource)
    if r is Resource.COORDINATOR and not coordinator:
        raise ValueError("a worker runs gpu or cpu tasks; the coordinator runs its own")
    if r is Resource.GPU_PREFERRED:
        raise ValueError("a worker runs gpu or cpu tasks; gpu-preferred is for tasks")
    return r


#: A task of a ``spare`` stage is run again once it has run this many times the median of
#: its stage's finished tasks, and at least SPARE_MIN_S seconds...
SPARE_AFTER = 3.0
SPARE_MIN_S = 30.0
#: ... and once this many of the stage's tasks have finished, to know what to expect.
SPARE_MIN_DONE = 2


def machine_of(worker: str) -> str:
    """The machine a worker runs on: workers are named ``<machine>/<resource>`` (a name
    without ``/`` is a machine of its own)."""
    return worker.partition("/")[0]


_GPU_TAKES = frozenset((Resource.GPU, Resource.GPU_PREFERRED))
_CPU_TAKES = frozenset((Resource.CPU,))
_CPU_TAKES_ALONE = frozenset((Resource.CPU, Resource.GPU_PREFERRED))
_COORDINATOR_TAKES = frozenset((Resource.COORDINATOR,))


def takes(worker: Resource, gpu_on_line: bool) -> frozenset[Resource]:
    """The task resources a ``worker`` of this resource claims (a set: one lookup per task)."""
    if worker is Resource.GPU:
        return _GPU_TAKES
    if worker is Resource.COORDINATOR:
        return _COORDINATOR_TAKES
    return _CPU_TAKES if gpu_on_line else _CPU_TAKES_ALONE


class JobState(StrEnum):
    QUEUED = "queued"  # submitted, waiting for a place among the admitted jobs
    RUNNING = "running"  # admitted: its ready tasks are handed out
    PAUSED = "paused"  # admitted, but no new task is handed out
    STOPPED = "stopped"  # ended by a user; can be re-run (FR-JOB-006)
    DONE = "done"  # every image succeeded or failed


#: Job states that hold a place in the queue (the rest have ended, until a re-run).
JOB_ACTIVE: frozenset[JobState] = frozenset({JobState.QUEUED, JobState.RUNNING, JobState.PAUSED})


class ImageState(StrEnum):
    WAITING = "waiting"
    RUNNING = "running"
    PAUSED = "paused"
    ASKING = "needs-input"  # a task asked the user a question (FR-ASK-001) and waits for it
    STOPPED = "stopped"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


#: Image states that end it (until a re-run).
IMAGE_ENDED: frozenset[ImageState] = frozenset(
    {ImageState.STOPPED, ImageState.SUCCEEDED, ImageState.FAILED}
)


#: An image's step while its next stage waits for the job's other images.
WAITING_FOR_JOB = "waiting for the job's other images"


class TaskState(StrEnum):
    BLOCKED = "blocked"  # an earlier stage of its image (or, whole_job, of the job) is not done
    READY = "ready"
    LEASED = "leased"  # handed to a worker, which must report before its lease runs out
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"  # its image was stopped or failed


@dataclass(frozen=True, slots=True)
class StageSpec:
    """One stage of an image: ``tasks`` parallel tasks of ``kind`` on ``resource``.

    ``spare``: a task may run twice at once, its output the same whichever copy writes it
    (a tile batch's tie points): one running far longer than the stage's others is run
    again, on another machine, and the first copy to finish counts (Phase 5).

    A ``whole_job`` stage of an image opens only once every image of the job has finished
    the stages before it or ended: for work across images, such as the joint adjustment of
    a block, which needs every image's matches. The job's images should then share their
    stages up to it (stages are compared by their place in each image's list)."""

    kind: str
    resource: Resource
    tasks: int = 1
    whole_job: bool = False
    spare: bool = False

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("a stage needs a kind (for example 'match')")
        if not isinstance(self.tasks, int) or isinstance(self.tasks, bool):
            raise ValueError(f"stage {self.kind}: a whole number of tasks, got {self.tasks!r}")
        if self.tasks < 1:
            raise ValueError(f"stage {self.kind}: at least one task, got {self.tasks}")
        # A spec read from JSON carries "gpu", not Resource.GPU: check and convert it.
        object.__setattr__(self, "resource", Resource(self.resource))


@dataclass(frozen=True, slots=True)
class ImageSpec:
    """An image of a job: its name (unique in the job) and its stages, in order."""

    name: str
    stages: tuple[StageSpec, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("an image needs a name")
        if not self.stages:
            raise ValueError(f"image {self.name}: no stages")
        if len(self.stages) > MAX_STAGES:
            raise ValueError(f"image {self.name}: at most {MAX_STAGES} stages")
        if self.stages[0].whole_job:
            raise ValueError(f"image {self.name}: the first stage cannot wait for the job")


class JobFullError(ValueError):
    """More images, tasks or payload than one job holds."""


def check_payload(payload: str) -> None:
    if len(payload.encode()) > MAX_PAYLOAD_BYTES:
        raise JobFullError(f"a job's payload may hold at most {MAX_PAYLOAD_BYTES} bytes")


def check_size(images: int, tasks: int) -> None:
    if images > MAX_IMAGES:
        raise JobFullError(f"a job may hold at most {MAX_IMAGES} images")
    if tasks > MAX_TASKS:
        raise JobFullError(f"a job may hold at most {MAX_TASKS} tasks")


@dataclass(frozen=True, slots=True)
class JobSpec:
    """What a user (or the MCP connector, as the user who authorized it) submits.

    ``payload`` is what the job's workers need to run its tasks, as text the queue stores
    and hands back unread (:meth:`Orchestrator.payload`): for a registration job, its
    mission in JSON (:mod:`georeg.jobs.mission`)."""

    owner: str
    images: tuple[ImageSpec, ...]
    payload: str = ""

    def __post_init__(self) -> None:
        if not self.owner:
            raise ValueError("a job needs an owner")
        if not self.images:
            raise ValueError("a job needs at least one image")
        check_size(len(self.images), self.tasks)
        check_payload(self.payload)
        names = [i.name for i in self.images]
        if len(set(names)) < len(names):
            raise ValueError("image names must be unique within a job")

    @property
    def tasks(self) -> int:
        return sum(s.tasks for i in self.images for s in i.stages)

    def submitted(self) -> str:
        """The job's first processing-log entry."""
        return f"submitted by {self.owner} with {_images(len(self.images))}"

    def check_added(self) -> None:
        """Refuse images that cannot join a job whose others may be done."""
        if any(s.whole_job for i in self.images for s in i.stages):
            raise ValueError("an image added to a job cannot wait for its other images")


def _images(n: int) -> str:
    return f"{n} image{'' if n == 1 else 's'}"


def added(fresh: int, again: int) -> str:
    """The processing-log entry of images added to a job, or started over in it."""
    parts = ([f"{_images(fresh)} added"] if fresh else []) + (
        [f"{_images(again)} started over"] if again else [])  # fmt: skip
    return ", ".join(parts)


#: Bounds on a question, so that one cannot flood the queue or the inbox.
MAX_QUESTION_TEXT = 2000
MAX_OPTIONS = 20
MAX_OPTION = 300
MAX_EVIDENCE_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class Ask:
    """A question a task cannot go on without (FR-ASK-001: never choose silently).

    ``key`` names what the answer settles for its image (for example ``"bands"``), so the
    task reads the answer back when it runs again; ``options`` are the choices (none, or
    ``free``: any text as well, the options being the usual ones), ``suggestion`` the
    app's own pick, and ``evidence`` what the user needs to decide, as text or JSON the UI
    shows with the card (FR-ASK-003). The task checks a free answer itself, and asks again
    if it cannot use it."""

    key: str
    text: str
    options: tuple[str, ...] = ()
    suggestion: str = ""
    evidence: str = ""
    free: bool = False

    def __post_init__(self) -> None:
        if not self.key or len(self.key) > MAX_OPTION:
            raise ValueError(f"a question needs a key of 1 to {MAX_OPTION} characters")
        if not self.text or len(self.text) > MAX_QUESTION_TEXT:
            raise ValueError(f"a question needs a text of 1 to {MAX_QUESTION_TEXT} characters")
        object.__setattr__(self, "options", tuple(self.options))
        if len(self.options) > MAX_OPTIONS:
            raise ValueError(f"a question has at most {MAX_OPTIONS} options")
        if any(not o or len(o) > MAX_OPTION for o in self.options):
            raise ValueError(f"each option has 1 to {MAX_OPTION} characters")
        if len(set(self.options)) < len(self.options):
            raise ValueError("a question's options must differ")
        if (
            self.suggestion
            and self.options
            and not self.free
            and (self.suggestion not in self.options)
        ):
            raise ValueError("the suggestion must be one of the options")
        if len(self.suggestion) > MAX_OPTION:
            raise ValueError(f"a suggestion has at most {MAX_OPTION} characters")
        if len(self.evidence.encode()) > MAX_EVIDENCE_BYTES:
            raise ValueError(f"a question's evidence may hold at most {MAX_EVIDENCE_BYTES} bytes")

    def check_answer(self, answer: str) -> None:
        """Raise ``ValueError`` unless ``answer`` is one of the options (or, with none or
        ``free``, a text of 1 to MAX_OPTION characters)."""
        if self.options and not self.free and answer not in self.options:
            raise ValueError(f"the answer must be one of: {', '.join(self.options)}")
        if not answer or len(answer) > MAX_OPTION:
            raise ValueError(f"an answer has 1 to {MAX_OPTION} characters")


class QuestionState(StrEnum):
    OPEN = "open"
    ANSWERED = "answered"
    WITHDRAWN = "withdrawn"  # its image ended (stopped, failed) or was re-run before an answer


@dataclass(frozen=True, slots=True)
class Question:
    """An :class:`Ask` put to a job's owner (FR-ASK-004), and its answer once given."""

    id: str
    job_id: str
    owner: str
    image: str
    ask: Ask
    asked_at: float  # wall time
    state: QuestionState
    answer: str = ""
    answered_by: str = ""


@dataclass(frozen=True, slots=True)
class Lease:
    """A task handed to a worker: its id, which image and stage it belongs to, and which
    try. The worker reports or renews within ``lease_s`` seconds of being given (or
    renewing) it; ``expires_at`` is that moment on the orchestrator's own clock, which
    need not be the worker's."""

    task_id: str
    job_id: str
    image: str
    stage: int
    kind: str
    index: int  # the task's place within its stage (the tile batch)
    resource: Resource
    worker: str
    expires_at: float
    attempt: int
    lease_s: float


@dataclass(frozen=True, slots=True)
class ImageStatus:
    name: str
    state: ImageState
    stage: int  # the stage running or next to run; len(stages) once ended
    tasks_done: int
    tasks_total: int
    progress: float  # 0 to 1, the done tasks plus the running tasks' reported fractions
    message: str  # the current step in plain words (FR-PRG-001), or why it ended


@dataclass(frozen=True, slots=True)
class JobStatus:
    job_id: str
    owner: str
    state: JobState
    submitted_at: float
    #: Place among the jobs not yet done or stopped, 0 for the head (FR-PRG-003).
    position: int | None
    images: tuple[ImageStatus, ...]
    #: The decisions and warnings logged for the job, oldest first (FR-PRG-004).
    events: tuple[str, ...]
    #: Whether a user paused it: a queued job so paused stays queued, and downloads nothing.
    paused: bool = False

    @property
    def progress(self) -> float:
        """0 to 1, weighted by task count."""
        total = sum(i.tasks_total for i in self.images)
        return sum(i.progress * i.tasks_total for i in self.images) / total


@dataclass(frozen=True, slots=True)
class QueueStats:
    """What the queue holds now, for the metrics and the autoscaler (plan, Phase 5).

    ``jobs``: how many jobs not yet ended are in each :class:`JobState` (its value).
    ``tasks``: how many tasks of the admitted (running) jobs are ready or leased, by
    (:class:`TaskState` value, :class:`Resource` value): the work workers can take now;
    with the coordinator's own, which queued jobs run too.
    ``wait_s``: how long the longest-waiting queued job has waited, by the queue's own
    clock (0 when none waits); one that is paused, or still downloads, waits for no place.
    """

    jobs: dict[str, int]
    tasks: dict[tuple[str, str], int]
    wait_s: float
