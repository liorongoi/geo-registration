"""Contract tests of the orchestration interface: every implementation of
:class:`georeg.jobs.Orchestrator` must pass them (plan, Phase 2). A new implementation is
added to ``IMPLEMENTATIONS``."""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from georeg.audit import NullAuditLog
from georeg.jobs import (
    Ask,
    ImageSpec,
    ImageState,
    JobSpec,
    JobState,
    JobStateError,
    Lease,
    LeaseLostError,
    MemoryOrchestrator,
    NeedsAnswerError,
    Orchestrator,
    QuestionState,
    Resource,
    StageSpec,
    TaskContext,
    UnknownJobError,
    Worker,
)
from georeg.jobs.model import (
    IMAGE_ENDED,
    MAX_IMAGES,
    MAX_PAYLOAD_BYTES,
    MAX_TASKS,
    JobFullError,
    machine_of,
)
from georeg.jobs.postgres import PostgresOrchestrator
from georeg.jobs.remote import RemoteQueue, WorkerService, serve_workers

GPU, CPU = Resource.GPU, Resource.CPU
LEASE_S = 10.0


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


Factory = Callable[..., Orchestrator]
IMPLEMENTATIONS = ("memory", "postgres", "remote")


@pytest.fixture(params=IMPLEMENTATIONS)
def make(request: pytest.FixtureRequest) -> Iterator[Factory]:
    """Makes orchestrators of one implementation, each on fresh state."""
    if request.param == "memory":
        yield MemoryOrchestrator
        return
    if request.param == "remote":
        servers: list[_RemoteWorkers] = []

        def remote(**kw: Any) -> Orchestrator:
            for old in servers:
                old.close()
            servers.append(_RemoteWorkers(MemoryOrchestrator(**kw)))
            return servers[-1]  # type: ignore[return-value]  # an Orchestrator by delegation

        yield remote
        for old in servers:
            old.close()
        return
    connect, prefix = request.getfixturevalue("pg_schema")
    made: list[PostgresOrchestrator] = []

    def factory(**kw: Any) -> Orchestrator:
        for old in made:  # one open at a time (Hypothesis makes many)
            old.close()
        made.append(PostgresOrchestrator(connect, schema=f"{prefix}_{len(made)}", **kw))
        return made[-1]

    yield factory
    for old in made:
        old.close()


class _RemoteWorkers:
    """An orchestrator whose workers' calls go through the gRPC service (one client per
    worker, its token naming it) and whose users' calls go to the queue behind it."""

    _WORKER_CALLS = frozenset({"renew", "complete", "fail", "ask"})

    def __init__(self, queue: MemoryOrchestrator) -> None:
        self._queue = queue
        service = WorkerService(queue, machine_of, NullAuditLog())  # the token: a worker
        self._server, port = serve_workers(service, "127.0.0.1:0", threads=8)
        self._url = f"http://127.0.0.1:{port}"
        self._clients: dict[str, RemoteQueue] = {}

    def _client(self, worker: str) -> RemoteQueue:
        if worker not in self._clients:
            self._clients[worker] = RemoteQueue(self._url, worker)
        return self._clients[worker]

    def claim(self, worker: str, resource: Resource) -> Lease | None:
        return self._client(worker).claim(worker, resource)

    def __getattr__(self, name: str) -> Any:
        if name in self._WORKER_CALLS:

            def call(lease: Lease, *args: Any, **kw: Any) -> Any:
                return getattr(self._client(lease.worker), name)(lease, *args, **kw)

            return call
        return getattr(self._queue, name)

    def close(self) -> None:
        for c in self._clients.values():
            c.close()
        self._server.stop(None)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def q(make: Factory, clock: Clock) -> Orchestrator:
    return make(lease_s=LEASE_S, clock=clock)


def image(name: str, *stages: tuple[str, Resource, int]) -> ImageSpec:
    return ImageSpec(name, tuple(StageSpec(k, r, n) for k, r, n in stages))


def job(*images: ImageSpec, owner: str = "ana") -> JobSpec:
    return JobSpec(owner, images)


#: An image's usual shape: ingest on a CPU, matching in parallel on GPUs, adjust on a CPU.
def scene(name: str, tiles: int = 2) -> ImageSpec:
    return image(name, ("ingest", CPU, 1), ("match", GPU, tiles), ("adjust", CPU, 1))


def take(q: Orchestrator, worker: str, resource: Resource) -> Lease:
    """Claim a task, which there must be."""
    lease = q.claim(worker, resource)
    assert lease is not None
    return lease


def run(q: Orchestrator, worker: str, resource: Resource) -> str:
    """Claim and complete one task; its kind."""
    lease = q.claim(worker, resource)
    assert lease is not None
    q.complete(lease)
    return lease.kind


# ---------------------------------------------------------------------------- the model


def test_specs_are_checked() -> None:
    with pytest.raises(ValueError, match="kind"):
        StageSpec("", CPU)
    with pytest.raises(ValueError, match="at least one task"):
        StageSpec("match", GPU, 0)
    with pytest.raises(ValueError, match="whole number"):
        StageSpec("match", GPU, 2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a valid Resource"):
        StageSpec("match", "tpu")  # type: ignore[arg-type]
    assert StageSpec("match", "gpu").resource is GPU  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="name"):
        ImageSpec("", (StageSpec("a", CPU),))
    with pytest.raises(ValueError, match="no stages"):
        ImageSpec("a", ())
    with pytest.raises(ValueError, match="owner"):
        JobSpec("", (scene("a"),))
    with pytest.raises(ValueError, match="at least one image"):
        JobSpec("ana", ())
    with pytest.raises(ValueError, match="unique"):
        job(scene("a"), scene("a"))
    with pytest.raises(ValueError, match="payload"):
        JobSpec("ana", (scene("a"),), "x" * (MAX_PAYLOAD_BYTES + 1))


def test_settings_are_checked(make: Factory) -> None:
    for bad in ({"max_admitted": 0}, {"lease_s": 0.0}, {"max_attempts": 0}):
        with pytest.raises(ValueError, match="positive"):
            make(**bad)


# ------------------------------------------------------------------------------- stages


def test_a_job_runs_its_stages_in_order(q: Orchestrator) -> None:
    jid = q.submit(job(scene("a", tiles=3)))
    s = q.status(jid)
    assert (s.state, s.position, s.progress, s.owner) == (JobState.RUNNING, 0, 0.0, "ana")
    assert s.images[0].message == "ingest: 0 of 1 done"
    assert q.claim("g1", GPU) is None  # matching waits for ingest
    assert run(q, "c1", CPU) == "ingest"
    assert q.claim("c1", CPU) is None  # adjusting waits for matching
    leases = [q.claim(f"g{i}", GPU) for i in range(4)]
    assert [ls.index for ls in leases if ls] == [0, 1, 2]  # the tiles run in parallel
    assert leases[3] is None
    assert q.status(jid).images[0].state is ImageState.RUNNING
    for ls in leases[:3]:
        assert ls is not None
        q.complete(ls)
    assert run(q, "c1", CPU) == "adjust"
    s = q.status(jid)
    assert (s.state, s.position, s.progress) == (JobState.DONE, None, 1.0)
    img = s.images[0]
    assert (img.state, img.stage, img.tasks_done, img.tasks_total) == (
        ImageState.SUCCEEDED, 3, 5, 5)  # fmt: skip
    assert s.events[0] == "submitted by ana with 1 image"
    assert s.events[-1] == "done"


def test_progress_and_the_current_step(q: Orchestrator, clock: Clock) -> None:
    jid = q.submit(job(image("a", ("match", GPU, 4))))
    lease = q.claim("g1", GPU)
    assert lease is not None
    clock.now += LEASE_S - 1
    renewed = q.renew(lease, 0.5, "Matching tile 2 of 4 with SuperPoint")
    assert renewed.expires_at == clock.now + LEASE_S
    assert renewed.lease_s == LEASE_S
    img = q.status(jid).images[0]
    assert img.progress == pytest.approx(0.5 / 4)
    assert img.message == "Matching tile 2 of 4 with SuperPoint"
    with pytest.raises(ValueError, match="0 to 1"):
        q.renew(lease, 1.5)
    clock.now += LEASE_S - 1  # within the renewed lease
    q.complete(lease)
    assert q.status(jid).images[0].progress == pytest.approx(1 / 4)


# -------------------------------------------------------------------- whole-job stages


#: An image whose "solve" stage waits for every image of the job to finish matching.
def joint(name: str, tiles: int = 1) -> ImageSpec:
    return ImageSpec(name, (StageSpec("match", GPU, tiles), StageSpec("solve", CPU, whole_job=True),
                            StageSpec("export", CPU)))  # fmt: skip


def test_a_whole_job_stage_waits_for_every_image(q: Orchestrator) -> None:
    jid = q.submit(job(joint("a"), joint("b", tiles=2)))
    assert run(q, "g1", GPU) == "match"  # a's
    assert q.claim("c1", CPU) is None  # a's solve waits for b
    a = q.status(jid).images[0]
    assert (a.state, a.stage, a.message) == (ImageState.RUNNING, 1, "waiting for the job's "
                                             "other images")  # fmt: skip
    assert run(q, "g1", GPU) == "match"
    assert q.claim("c1", CPU) is None  # b has one more tile
    assert run(q, "g1", GPU) == "match"
    solves = [take(q, f"c{i}", CPU) for i in range(2)]
    assert sorted((ls.image, ls.kind) for ls in solves) == [("a", "solve"), ("b", "solve")]
    assert q.status(jid).images[0].message == "solve: 0 of 1 done"
    for ls in solves:
        q.complete(ls)
    assert run(q, "c1", CPU) == "export"
    assert run(q, "c1", CPU) == "export"
    assert q.status(jid).state is JobState.DONE


@pytest.mark.parametrize("end", ["fail", "stop"])
def test_an_image_that_ends_releases_the_others(q: Orchestrator, end: str) -> None:
    jid = q.submit(job(joint("a"), joint("b")))
    first = take(q, "g1", GPU)
    other = take(q, "g2", GPU)
    q.complete(first)
    assert q.claim("c1", CPU) is None
    if end == "fail":
        q.fail(other, "no texture", retry=False)
    else:
        q.stop(jid, other.image)
    solve = take(q, "c1", CPU)
    assert (solve.image, solve.kind) == (first.image, "solve")


def test_a_whole_job_stage_after_a_rerun(q: Orchestrator) -> None:
    jid = q.submit(job(joint("a"), joint("b")))
    a = take(q, "g1", GPU)
    q.fail(take(q, "g2", GPU), "boom", retry=False)
    q.complete(a)
    q.complete(take(q, "c1", CPU))  # a's solve, b having failed
    q.complete(take(q, "c1", CPU))  # a's export
    assert q.status(jid).state is JobState.DONE
    q.rerun(jid)  # b again; a succeeded and stays done
    assert run(q, "g1", GPU) == "match"
    assert run(q, "c1", CPU) == "solve"  # nothing to wait for: a has ended
    assert run(q, "c1", CPU) == "export"
    assert [i.state for i in q.status(jid).images] == [ImageState.SUCCEEDED] * 2


def test_the_first_stage_cannot_wait_for_the_job() -> None:
    with pytest.raises(ValueError, match="first stage"):
        ImageSpec("a", (StageSpec("solve", CPU, whole_job=True),))


# --------------------------------------------------------------------- order (FR-JOB-005)


def test_jobs_run_in_submission_order(q: Orchestrator) -> None:
    a = q.submit(job(scene("a")))
    b = q.submit(job(scene("b"), owner="ben"))
    assert [s.position for s in q.jobs()] == [0, 1]
    first = take(q, "c1", CPU)
    assert first.job_id == a
    # The head job has no CPU task ready now (its ingest is running), so a CPU worker
    # takes the next job's: later jobs use only what the head cannot.
    second = take(q, "c2", CPU)
    assert second.job_id == b
    assert q.claim("g1", GPU) is None
    q.complete(first)
    gpu = take(q, "g1", GPU)
    assert gpu.job_id == a


def test_an_images_tasks_keep_to_the_machine_that_started_it(q: Orchestrator) -> None:
    """Phase 5: an image's tile batches prefer the machine that took its first, a machine
    starts an image no one has before helping another's, and job order still comes first."""
    first = q.submit(job(image("x", ("match", CPU, 3)), image("y", ("match", CPU, 3))))
    later = q.submit(job(image("z", ("match", CPU, 1)), owner="ben"))

    def image_of(worker: str) -> str:
        return take(q, worker, CPU).image

    assert image_of("a/cpu") == "x"
    assert image_of("b/cpu") == "y"  # not x's: y is fresh
    assert image_of("a/cpu") == "x"
    assert image_of("b/cpu") == "y"
    assert image_of("b/cpu") == "y"
    assert image_of("b/cpu") == "x"  # y has no task left: helps with x, before the later job
    z = take(q, "c/cpu", CPU)
    assert (z.job_id, z.image) == (later, "z")
    assert q.claim("c/cpu", CPU) is None
    assert {i.name: i.state for i in q.status(first).images} == {
        "x": ImageState.RUNNING,
        "y": ImageState.RUNNING,
    }


def test_a_lost_or_rerun_machines_images_are_anyones_again(q: Orchestrator, clock: Clock) -> None:
    j = q.submit(job(image("x", ("match", CPU, 2)), image("y", ("match", CPU, 2))))
    take(q, "a/cpu", CPU)  # a starts x, then is lost
    clock.now += LEASE_S + 1
    assert take(q, "b/cpu", CPU).image == "x"  # x is fresh again: first in order
    assert take(q, "b/cpu", CPU).image == "x"
    q.stop(j)
    q.rerun(j)
    assert take(q, "c/cpu", CPU).image == "x"  # a re-run starts fresh
    assert take(q, "d/cpu", CPU).image == "y"


def _spares(make: Factory, clock: Clock, *, spare: bool = True) -> tuple[Orchestrator, list[Lease]]:
    """A queue with one image of 4 tile batches that may run twice, all taken by machine a,
    two finished in 1 and 2 s (median 1.5 s); 5 s on, the other two are due a copy."""
    q = make(lease_s=LEASE_S, clock=clock, spare_min_s=0.0)
    q.submit(JobSpec("ana", (ImageSpec("x", (StageSpec("match", CPU, 4, spare=spare),)),)))
    leases = [take(q, "a/cpu", CPU) for _ in range(4)]
    for lease in leases[:2]:
        clock.now += 1
        q.complete(lease)
    clock.now += 3  # the others have run 5 s: over 3 times the median
    return q, leases[2:]


def test_a_straggler_is_run_again_on_another_machine_and_the_first_copy_wins(
    make: Factory, clock: Clock
) -> None:
    q, (slow, slower) = _spares(make, clock)
    assert q.claim("a/cpu", CPU) is None  # not on its own machine
    copy = take(q, "b/cpu", CPU)
    assert (copy.task_id, copy.worker, copy.attempt) == (slow.task_id, "b/cpu", slow.attempt)
    copy2 = take(q, "b/cpu", CPU)
    assert copy2.task_id == slower.task_id
    assert q.claim("c/cpu", CPU) is None  # one copy a task
    assert q.check(copy).worker == "b/cpu"
    copy = q.renew(copy, 0.5)
    q.complete(copy)  # the copy wins ...
    with pytest.raises(LeaseLostError):
        q.complete(slow)  # ... and the first is told
    q.complete(slower)  # the first wins ...
    with pytest.raises(LeaseLostError):
        q.renew(copy2)  # ... and the copy is told
    (job_status,) = q.jobs()
    assert job_status.images[0].state is ImageState.SUCCEEDED
    assert any("match task 3 also run on b/cpu" in e for e in job_status.events)


def test_a_copy_goes_on_when_the_first_is_lost_or_fails(make: Factory, clock: Clock) -> None:
    q, (slow, slower) = _spares(make, clock)
    copy, copy2 = take(q, "b/cpu", CPU), take(q, "b/cpu", CPU)
    q.fail(slower, "out of memory")  # a failed first copy: the second goes on, no try lost
    clock.now += LEASE_S - 4  # a's lease on the other runs out; b's does not
    q.expire()
    with pytest.raises(LeaseLostError):
        q.complete(slow)
    q.complete(copy)
    q.complete(copy2)
    (job_status,) = q.jobs()
    assert job_status.images[0].state is ImageState.SUCCEEDED
    assert sum("goes on on b/cpu" in e for e in job_status.events) == 2


def test_a_copy_that_fails_or_asks_is_dropped(make: Factory, clock: Clock) -> None:
    q, (slow, slower) = _spares(make, clock)
    copy, copy2 = take(q, "b/cpu", CPU), take(q, "b/cpu", CPU)
    q.renew(slow, 0.25, "matching")
    q.renew(copy, 0.75, "the copy's word")  # progress counts; the first copy speaks
    q.fail(copy, "bad bands", retry=False)  # not a try of the task, nor its end
    with pytest.raises(LeaseLostError):
        q.ask(copy2, Ask("bands", "Which bands?"))
    (img,) = q.jobs()[0].images
    assert (img.state, img.message) == (ImageState.RUNNING, "matching")
    assert img.progress == pytest.approx((2 + 0.75) / 4)
    q.complete(slow)
    q.complete(slower)
    (job_status,) = q.jobs()
    assert job_status.images[0].state is ImageState.SUCCEEDED


def test_progress_does_not_go_back_when_a_copy_goes_on(make: Factory, clock: Clock) -> None:
    q, (slow, _) = _spares(make, clock)
    copy = take(q, "b/cpu", CPU)
    q.renew(slow, 0.5)
    q.fail(slow, "out of memory")
    q.renew(copy, 0.25)
    (img,) = q.jobs()[0].images
    assert img.progress == pytest.approx((2 + 0.5) / 4)


def test_only_spare_stages_are_run_twice(make: Factory, clock: Clock) -> None:
    q, _ = _spares(make, clock, spare=False)
    assert q.claim("b/cpu", CPU) is None


def test_only_max_admitted_jobs_run(make: Factory, clock: Clock) -> None:
    q = make(max_admitted=2, clock=clock)
    ids = [q.submit(job(image(n, ("ingest", CPU, 1)))) for n in "abc"]
    assert [s.state for s in q.jobs()] == [JobState.RUNNING, JobState.RUNNING, JobState.QUEUED]
    assert q.status(ids[2]).position == 2
    got = {ls.job_id for ls in (q.claim(f"c{i}", CPU) for i in range(3)) if ls is not None}
    assert got == set(ids[:2])  # the third job waits for a place
    # When the head ends, the third job is admitted.
    q.stop(ids[0])
    assert q.status(ids[2]).state is JobState.RUNNING
    third = take(q, "c3", CPU)
    assert third.job_id == ids[2]


def test_the_queue_counts_what_waits_and_what_runs(make: Factory, clock: Clock) -> None:
    """The metrics' and the autoscaler's view (plan, Phase 5): jobs by state, ready and
    leased tasks by resource, and how long the oldest queued job has waited."""
    q = make(max_admitted=1, clock=clock)
    assert q.queue_stats().tasks == {}
    assert q.queue_stats().wait_s == 0
    first = q.submit(job(scene("a", tiles=3)))
    q.submit(job(image("b", ("ingest", CPU, 1))))
    stats = q.queue_stats()
    assert stats.jobs == {"running": 1, "queued": 1}
    # Only the admitted job's tasks: the queued job's are not yet for any worker.
    assert stats.tasks == {("ready", "cpu"): 1}
    assert 0 <= stats.wait_s < 60  # the second job waits, by the wall clock
    q.complete(take(q, "c1", CPU))  # ingest done: three tile batches ready
    take(q, "g1", GPU)
    assert q.queue_stats().tasks == {("ready", "gpu"): 2, ("leased", "gpu"): 1}
    q.stop(first)
    stats = q.queue_stats()
    assert stats.jobs == {"running": 1}
    assert stats.wait_s == 0
    assert stats.tasks == {("ready", "cpu"): 1}


def test_a_job_waiting_only_on_answers_frees_its_slot(make: Factory, clock: Clock) -> None:
    """Lior, 13 Dec: a job whose every image left asks the user gives its slot to the next
    job; once answered it carries on at once."""
    q = make(max_admitted=1, clock=clock)
    two, other = q.submit(job(scene("a"), scene("b"))), q.submit(job(scene("c")))
    a = take(q, "c1", CPU)
    qa = q.ask(a, BANDS)
    assert q.status(other).state is JobState.QUEUED  # b can still run: the slot is held
    b = take(q, "c1", CPU)
    assert b.image == "b"
    q.ask(b, BANDS)
    assert q.status(other).state is JobState.RUNNING  # both ask: the slot is free
    assert take(q, "c2", CPU).job_id == other
    q.answer(two, qa, "3,2,1", "ana")
    assert q.status(two).state is JobState.RUNNING
    assert take(q, "c3", CPU).image == "a"  # answered, it runs beside the other job


def test_a_job_whose_last_running_image_ends_while_one_asks_frees_its_slot(
    make: Factory, clock: Clock
) -> None:
    q = make(max_admitted=1, clock=clock)
    first = q.submit(job(scene("a"), image("b", ("ingest", CPU, 1))))
    other = q.submit(job(scene("c")))
    q.ask(take(q, "c1", CPU), BANDS)
    q.complete(take(q, "c1", CPU))  # b succeeds: only a, asking, is left
    assert q.status(first).images[1].state is ImageState.SUCCEEDED
    assert q.status(other).state is JobState.RUNNING


def test_resuming_an_asking_image_frees_the_slot(make: Factory, clock: Clock) -> None:
    q = make(max_admitted=1, clock=clock)
    first, other = q.submit(job(scene("a"))), q.submit(job(scene("c")))
    lease = take(q, "c1", CPU)
    q.pause(first, "a")
    q.ask(lease, BANDS)  # a user's pause stands: the slot is held
    assert q.status(other).state is JobState.QUEUED
    q.resume(first, "a")
    assert q.status(other).state is JobState.RUNNING


# ------------------------------------------------------------------- leases (FR-JOB-007)


def test_a_lost_worker_costs_only_its_task(q: Orchestrator, clock: Clock) -> None:
    jid = q.submit(job(image("a", ("match", GPU, 2))))
    lost, other = take(q, "g1", GPU), take(q, "g2", GPU)
    clock.now += LEASE_S / 2
    q.renew(other)
    clock.now += LEASE_S / 2 + 1  # g1's lease has run out, g2's has not
    assert q.expire() == [lost.task_id]
    again = q.claim("g3", GPU)
    assert again is not None
    assert (again.task_id, again.attempt) == (lost.task_id, 2)
    with pytest.raises(LeaseLostError):
        q.complete(lost)  # the lost worker comes back too late
    q.complete(other)
    q.complete(again)
    s = q.status(jid)
    assert s.state is JobState.DONE
    assert "a: match task 1 queued again (the lease of g1 ran out)" in s.events


def test_a_late_report_finds_its_lease_gone(q: Orchestrator, clock: Clock) -> None:
    q.submit(job(image("a", ("match", GPU, 1))))
    lease = q.claim("g1", GPU)
    assert lease is not None
    clock.now += LEASE_S + 1
    with pytest.raises(LeaseLostError, match="ran out"):
        q.renew(lease)  # noticed on report, before any sweep
    again = take(q, "g2", GPU)
    assert again.task_id == lease.task_id


def test_only_the_holder_reports(q: Orchestrator) -> None:
    q.submit(job(image("a", ("match", GPU, 1))))
    lease = q.claim("g1", GPU)
    assert lease is not None
    other = dataclasses.replace(lease, worker="g2")
    calls = (
        lambda: q.renew(other),
        lambda: q.complete(other),
        lambda: q.fail(other, "x"),
        lambda: q.complete(dataclasses.replace(lease, task_id="nope")),
    )
    for call in calls:
        with pytest.raises(LeaseLostError):
            call()
    q.complete(lease)
    with pytest.raises(LeaseLostError, match="done"):
        q.complete(lease)


def test_a_report_from_an_earlier_try_is_refused(q: Orchestrator, clock: Clock) -> None:
    # One node runs two slots under one name; the first slot's lease ran out and the
    # second took the task again.
    q.submit(job(image("a", ("match", GPU, 1), ("adjust", CPU, 1))))
    first = take(q, "n1", GPU)
    clock.now += LEASE_S + 1
    second = take(q, "n1", GPU)
    assert (second.task_id, second.attempt) == (first.task_id, 2)
    with pytest.raises(LeaseLostError, match="try 1"):
        q.complete(first)
    assert q.claim("c1", CPU) is None  # the next stage waits for the running try
    q.complete(second)
    assert take(q, "c1", CPU).kind == "adjust"


def test_retries_then_the_image_fails_alone(make: Factory, clock: Clock) -> None:
    q = make(max_attempts=2, lease_s=LEASE_S, clock=clock)
    jid = q.submit(job(image("bad", ("match", GPU, 1)), image("good", ("match", GPU, 1))))
    first = take(q, "g1", GPU)
    assert first.image == "bad"
    q.fail(first, "CUDA out of memory")
    retry = take(q, "g1", GPU)
    assert (retry.task_id, retry.attempt) == (first.task_id, 2)
    good = take(q, "g2", GPU)
    assert good.image == "good"
    q.fail(retry, "CUDA out of memory")  # its last try
    q.complete(good)  # FR-JOB-008: the other image goes on
    s = q.status(jid)
    assert s.state is JobState.DONE
    assert [i.state for i in s.images] == [ImageState.FAILED, ImageState.SUCCEEDED]
    assert s.images[0].message == "match failed: CUDA out of memory"
    assert "bad: match failed: CUDA out of memory" in s.events


def test_a_task_failed_without_retry(q: Orchestrator) -> None:
    jid = q.submit(job(scene("a"), scene("b")))
    lease = q.claim("c1", CPU)
    assert lease is not None
    q.fail(lease, "not an image", retry=False)
    s = q.status(jid)
    assert s.images[0].state is ImageState.FAILED
    assert s.images[1].state is ImageState.WAITING


def test_expiry_counts_as_a_try(make: Factory, clock: Clock) -> None:
    q = make(max_attempts=1, lease_s=LEASE_S, clock=clock)
    jid = q.submit(job(image("a", ("match", GPU, 1))))
    assert q.claim("g1", GPU) is not None
    clock.now += LEASE_S + 1
    assert q.claim("g2", GPU) is None  # its one try was used
    img = q.status(jid).images[0]
    assert img.state is ImageState.FAILED
    assert img.message == "match failed after 1 tries: the lease of g1 ran out"


def test_a_failed_image_is_not_brought_back_by_the_same_sweep(make: Factory, clock: Clock) -> None:
    q = make(max_attempts=2, lease_s=LEASE_S, clock=clock)
    jid = q.submit(job(image("a", ("match", GPU, 2))))
    first = take(q, "g1", GPU)
    q.fail(first, "boom")  # its first try
    take(q, "g1", GPU), take(q, "g2", GPU)  # the first task is on its last try
    clock.now += LEASE_S + 1
    q.expire()  # both leases ran out in one sweep, whichever is looked at first
    s = q.status(jid)
    assert s.images[0].state is ImageState.FAILED
    assert s.events[-1] == "done"  # nothing is queued again after the image failed
    assert q.claim("g3", GPU) is None


def test_a_resource_given_as_a_string(q: Orchestrator) -> None:
    q.submit(job(image("a", ("match", GPU, 1))))
    lease = q.claim("g1", "gpu")  # type: ignore[arg-type]
    assert lease is not None


# ------------------------------------------------------------------ control (FR-JOB-006)


def test_pause_and_resume_a_job(q: Orchestrator) -> None:
    jid = q.submit(job(image("a", ("match", GPU, 2))))
    running = q.claim("g1", GPU)
    assert running is not None
    q.pause(jid)
    assert q.status(jid).state is JobState.PAUSED
    assert q.claim("g2", GPU) is None
    q.complete(running)  # a running task still finishes
    q.resume(jid)
    assert q.status(jid).state is JobState.RUNNING
    assert q.claim("g2", GPU) is not None
    assert q.status(jid).events[-2:] == ("paused", "resumed")


def test_a_paused_job_lets_the_next_run(q: Orchestrator) -> None:
    a = q.submit(job(image("a", ("match", GPU, 1))))
    b = q.submit(job(image("b", ("match", GPU, 1))))
    q.pause(a)
    lease = take(q, "g1", GPU)
    assert lease.job_id == b
    assert q.status(a).position == 0  # it keeps its place


def test_pause_a_queued_job(make: Factory, clock: Clock) -> None:
    q = make(max_admitted=1, clock=clock)
    a = q.submit(job(image("a", ("ingest", CPU, 1))))
    b = q.submit(job(image("b", ("ingest", CPU, 1))))
    q.pause(b)
    assert q.status(b).state is JobState.QUEUED
    q.stop(a)
    assert q.status(b).state is JobState.PAUSED  # admitted, but paused
    q.resume(b)
    assert q.status(b).state is JobState.RUNNING


def test_pause_resume_and_stop_one_image(q: Orchestrator) -> None:
    jid = q.submit(job(image("a", ("match", GPU, 1)), image("b", ("match", GPU, 2))))
    q.pause(jid, "a")
    assert q.status(jid).images[0].state is ImageState.PAUSED
    lease = take(q, "g1", GPU)
    assert lease.image == "b"
    q.resume(jid, "a")
    assert q.status(jid).images[0].state is ImageState.WAITING
    q.pause(jid, "b")
    assert q.status(jid).images[1].state is ImageState.PAUSED
    q.resume(jid, "b")
    assert q.status(jid).images[1].state is ImageState.RUNNING  # a task of it runs
    q.stop(jid, "b")
    with pytest.raises(LeaseLostError):
        q.complete(lease)  # the stopped image's worker drops its work
    assert run(q, "g2", GPU) == "match"
    s = q.status(jid)
    assert s.state is JobState.DONE
    assert [i.state for i in s.images] == [ImageState.SUCCEEDED, ImageState.STOPPED]
    with pytest.raises(JobStateError, match="done"):
        q.pause(jid)
    q.rerun(jid)  # re-runs the stopped image
    assert [i.state for i in q.status(jid).images] == [ImageState.SUCCEEDED, ImageState.WAITING]
    with pytest.raises(UnknownJobError, match="no image c"):
        q.pause(jid, "c")


def test_an_ended_image_cannot_be_controlled(q: Orchestrator) -> None:
    jid = q.submit(job(image("a", ("ingest", CPU, 1)), image("b", ("ingest", CPU, 1))))
    run(q, "c1", CPU)
    for call in (q.pause, q.resume, q.stop):
        with pytest.raises(JobStateError, match="succeeded"):
            call(jid, "a")


def test_stop_and_rerun(q: Orchestrator) -> None:
    jid = q.submit(job(image("a", ("ingest", CPU, 1)), image("b", ("ingest", CPU, 1))))
    other = q.submit(job(image("c", ("ingest", CPU, 1))))
    run(q, "c1", CPU)  # image a succeeds
    lease = take(q, "c2", CPU)
    assert lease.image == "b"
    with pytest.raises(JobStateError, match="stop it first"):
        q.rerun(jid)
    q.stop(jid)
    s = q.status(jid)
    assert (s.state, s.position) == (JobState.STOPPED, None)
    assert [i.state for i in s.images] == [ImageState.SUCCEEDED, ImageState.STOPPED]
    with pytest.raises(LeaseLostError):
        q.renew(lease)
    with pytest.raises(JobStateError, match="stopped"):
        q.stop(jid)
    q.rerun(jid)
    s = q.status(jid)
    # A re-run joins the end of the queue and keeps what succeeded.
    assert (s.state, s.position) == (JobState.RUNNING, 1)
    assert [i.state for i in s.images] == [ImageState.SUCCEEDED, ImageState.WAITING]
    take(q, "c3", CPU)
    assert q.status(other).images[0].state is ImageState.RUNNING
    again = take(q, "c4", CPU)
    assert (again.image, again.attempt) == ("b", 1)
    q.complete(again)
    assert q.status(jid).state is JobState.DONE


def test_rerun_of_a_job_that_succeeded(q: Orchestrator) -> None:
    jid = q.submit(job(image("a", ("ingest", CPU, 1))))
    run(q, "c1", CPU)
    q.rerun(jid)
    assert q.status(jid).state is JobState.DONE  # nothing left to do
    q.delete(jid)  # a finished job can be deleted too
    assert q.jobs() == []


def test_delete(q: Orchestrator, clock: Clock) -> None:
    jid = q.submit(job(image("a", ("match", GPU, 1))))
    lease = q.claim("g1", GPU)
    assert lease is not None
    q.delete(jid)
    with pytest.raises(UnknownJobError, match=f"no job {jid}"):
        q.status(jid)
    with pytest.raises(LeaseLostError, match="deleted"):
        q.complete(lease)
    assert q.jobs() == []
    clock.now += LEASE_S + 1
    assert q.expire() == []  # the deleted job's lease is gone with it
    for call in (q.delete, q.pause, q.resume, q.stop, q.rerun):
        with pytest.raises(UnknownJobError):
            call(jid)
    with pytest.raises(UnknownJobError):
        q.log(jid, "x")


PREFER = Resource.GPU_PREFERRED


def test_cpu_workers_run_gpu_preferred_tasks_while_no_gpu_is_on_line(
    q: Orchestrator, clock: Clock
) -> None:
    """Lior, 12 Dec: the run adapts to the hardware there is, and to GPU machines that join
    later. Plain GPU tasks still wait for a GPU."""
    q.submit(job(image("a", ("register", PREFER, 1)), image("b", ("register", PREFER, 1)),
                 image("c", ("register", PREFER, 1)), image("d", ("match", GPU, 1))))  # fmt: skip
    first = take(q, "cpu1", CPU)  # no GPU worker: the CPU runs it
    assert (first.image, first.resource) == ("a", PREFER)
    q.complete(first)
    gpu = take(q, "gpu1", GPU)  # a GPU machine joins
    assert gpu.image == "b"
    assert q.claim("cpu1", CPU) is None  # c waits for the GPU now; d is GPU only
    clock.now += LEASE_S / 2
    q.renew(gpu)  # busy on a long task, but on line
    clock.now += LEASE_S / 2 + 0.5
    assert q.claim("cpu1", CPU) is None
    q.complete(q.renew(gpu))
    clock.now += LEASE_S + 1  # the GPU machine has gone quiet: c falls back to the CPU
    left = take(q, "cpu1", CPU)
    assert (left.image, left.resource) == ("c", PREFER)
    assert q.claim("cpu1", CPU) is None  # d (GPU only) never goes to a CPU
    assert take(q, "gpu1", GPU).image == "d"  # it waits for a GPU to come back


def test_workers_run_gpu_or_cpu_tasks(q: Orchestrator) -> None:
    with pytest.raises(ValueError, match="gpu-preferred is for tasks"):
        q.claim("w", PREFER)
    with pytest.raises(ValueError, match="gpu-preferred is for tasks"):
        Worker(q, "w", PREFER, {})


def test_the_payload_comes_back_unread(q: Orchestrator) -> None:
    text = '{"mission": "dead sea", "note": "\u05e9\u05dc\u05d5\u05dd \'quoted\'"}'
    jid = q.submit(dataclasses.replace(job(scene("a")), payload=text))
    plain = q.submit(job(scene("b")))
    assert (q.payload(jid), q.payload(plain)) == (text, "")
    q.delete(jid)
    with pytest.raises(UnknownJobError, match=f"no job {jid}"):
        q.payload(jid)


def test_the_event_log(q: Orchestrator) -> None:
    jid = q.submit(job(scene("a")))
    q.log(jid, "matcher escalated to RoMa on tile 7")
    assert q.status(jid).events[-1] == "matcher escalated to RoMa on tile 7"
    assert "admitted" in q.status(jid).events


# ------------------------------------------------------------------------- concurrency


def test_no_task_is_leased_twice(q: Orchestrator) -> None:
    q.submit(job(*(image(f"i{n}", ("match", GPU, 25)) for n in range(4))))
    got: list[str] = []
    lock = threading.Lock()

    def worker(name: str) -> None:
        while (lease := q.claim(name, GPU)) is not None:
            with lock:
                got.append(lease.task_id)

    threads = [threading.Thread(target=worker, args=(f"g{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(got) == len(set(got)) == 100


OPS = st.lists(
    st.tuples(
        st.sampled_from(["claim", "complete", "fail", "tick", "pause", "resume", "stop", "rerun"]),
        st.integers(0, 3),
    ),
    max_size=60,
)


def _step(
    q: Orchestrator, clock: Clock, held: dict[str, Lease], *, op: str, n: int, jid: str
) -> None:
    """One random operation; ``held`` maps each task to its last lease."""
    if op == "claim":
        lease = q.claim(f"w{n}", GPU if n % 2 else CPU)
        if lease is not None:
            old = held.get(lease.task_id)
            assert old is None or old.expires_at < clock.now  # never leased twice at once
            held[lease.task_id] = lease
            if lease.kind == "solve":  # a whole-job stage: no open image is behind it
                images = q.status(lease.job_id).images
                assert all(i.stage >= lease.stage for i in images if i.state not in IMAGE_ENDED)
    elif op in ("complete", "fail") and held:
        lease = held.pop(sorted(held)[n % len(held)])
        if op == "complete":
            q.complete(lease)
        else:
            q.fail(lease, "boom")
    elif op == "tick":
        clock.now += LEASE_S * n / 2
        q.expire()
    elif op in ("pause", "resume", "stop", "rerun"):
        getattr(q, op)(jid)
        for tid in [t for t, ls in held.items() if ls.job_id == jid and op in ("stop", "rerun")]:
            del held[tid]


@settings(max_examples=60, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])  # fmt: skip
@given(ops=OPS)
def test_invariants_under_any_sequence(make: Factory, ops: list[tuple[str, int]]) -> None:
    ended = IMAGE_ENDED
    clock = Clock()
    q = make(max_admitted=2, lease_s=LEASE_S, max_attempts=2, clock=clock)
    ids = [q.submit(job(scene("a"), scene("b"))) for _ in range(2)]
    ids.append(q.submit(job(joint("a"), joint("b", tiles=2), joint("c"))))
    held: dict[str, Lease] = {}
    for op, n in ops:
        with contextlib.suppress(LeaseLostError, JobStateError):
            _step(q, clock, held, op=op, n=n, jid=ids[n % 3])
        statuses = q.jobs()
        assert sum(s.state in (JobState.RUNNING, JobState.PAUSED) for s in statuses) <= 2
        for s in statuses:
            if s.state is JobState.DONE:
                assert all(i.state in ended for i in s.images)
            assert 0.0 <= s.progress <= 1.0


# ------------------------------------------------------------ ask, don't guess

BANDS = Ask("bands", "Which bands are red, green and blue?", ("3,2,1", "1,2,3"), "3,2,1",
            evidence='{"bands": 4}')  # fmt: skip


def test_a_question_holds_only_its_image(q: Orchestrator) -> None:
    """FR-ASK-001/002: the asking image waits; the job's other images run on."""
    jid = q.submit(job(scene("a"), scene("b")))
    lease = take(q, "c1", CPU)
    qid = q.ask(lease, BANDS)
    a, b = q.status(jid).images
    assert (a.state, a.message) == (ImageState.ASKING, f"needs your input: {BANDS.text}")
    assert b.state is ImageState.WAITING
    assert take(q, "c1", CPU).image == "b"  # a's ingest is not handed out
    assert q.claim("c2", CPU) is None
    (asked,) = q.questions()
    assert (asked.id, asked.job_id, asked.owner, asked.image) == (qid, jid, "ana", "a")
    assert (asked.ask, asked.state) == (BANDS, QuestionState.OPEN)
    assert q.questions(jid) == [asked]
    assert q.answers(jid, "a") == {}

    q.answer(jid, qid, "3,2,1", "ana")
    again = take(q, "c2", CPU)
    assert (again.image, again.kind, again.attempt) == ("a", "ingest", 1)  # try not counted
    assert q.answers(jid, "a") == {"bands": "3,2,1"}
    assert q.questions() == []
    (done,) = q.questions(open_only=False)
    assert (done.state, done.answer, done.answered_by) == (QuestionState.ANSWERED, "3,2,1", "ana")
    events = q.status(jid).events
    assert f"a: asked (bands): {BANDS.text}" in events
    assert "a: bands answered '3,2,1' by ana" in events


def test_answers_are_checked(q: Orchestrator) -> None:
    jid = q.submit(job(scene("a")))
    qid = q.ask(take(q, "c1", CPU), BANDS)
    with pytest.raises(ValueError, match="one of"):
        q.answer(jid, qid, "4,3,2", "ana")
    with pytest.raises(UnknownJobError):
        q.answer(jid, "no-such-question", "3,2,1", "ana")
    with pytest.raises(UnknownJobError):
        q.answer("no-such-job", qid, "3,2,1", "ana")
    with pytest.raises(UnknownJobError):
        q.questions("no-such-job")
    with pytest.raises(UnknownJobError):
        q.answers(jid, "no-such-image")
    q.answer(jid, qid, "1,2,3", "ben")
    with pytest.raises(JobStateError, match="answered"):
        q.answer(jid, qid, "3,2,1", "ana")
    free = q.ask(take(q, "c1", CPU), Ask("crs", "Which CRS?"))  # no options: any text
    q.answer(jid, free, "EPSG:2039", "ana")
    usual = dataclasses.replace(BANDS, key="rgb", free=True)  # the options, or any text
    other = q.ask(take(q, "c1", CPU), usual)
    assert q.questions(jid)[0].ask == usual
    q.answer(jid, other, "5,3,2", "ana")
    assert q.answers(jid, "a") == {"bands": "1,2,3", "crs": "EPSG:2039", "rgb": "5,3,2"}


def test_asking_again_replaces_the_open_question(q: Orchestrator) -> None:
    jid = q.submit(job(scene("a", tiles=2)))
    q.complete(take(q, "c1", CPU))
    m1, m2 = take(q, "g1", GPU), take(q, "g2", GPU)
    first = q.ask(m1, BANDS)
    second = q.ask(m2, dataclasses.replace(BANDS, text="And now?"))  # a sibling, same key
    states = {x.id: x.state for x in q.questions(jid, open_only=False)}
    assert states == {first: QuestionState.WITHDRAWN, second: QuestionState.OPEN}
    q.answer(jid, second, "1,2,3", "ana")
    assert q.status(jid).images[0].state is ImageState.RUNNING
    third = q.ask(take(q, "g1", GPU), BANDS)  # the answer did not do: asked once more
    q.answer(jid, third, "3,2,1", "ana")
    assert q.answers(jid, "a") == {"bands": "3,2,1"}  # the latest answer


def test_an_image_that_ends_withdraws_its_questions(q: Orchestrator) -> None:
    jid = q.submit(job(scene("a"), scene("b")))
    qa = q.ask(take(q, "c1", CPU), BANDS)
    qb = q.ask(take(q, "c1", CPU), BANDS)
    q.stop(jid, "a")
    assert [x.id for x in q.questions()] == [qb]
    with pytest.raises(JobStateError, match="withdrawn"):
        q.answer(jid, qa, "3,2,1", "ana")
    q.stop(jid)
    assert q.questions() == []
    q.rerun(jid)
    assert q.status(jid).images[0].state is ImageState.WAITING
    q.delete(jid)
    assert q.questions(open_only=False) == []


def test_a_pause_while_asking_stands(q: Orchestrator) -> None:
    jid = q.submit(job(scene("a")))
    qid = q.ask(take(q, "c1", CPU), BANDS)
    q.pause(jid, "a")
    q.resume(jid, "a")
    assert q.status(jid).images[0].state is ImageState.ASKING  # still waiting for the user
    q.pause(jid, "a")
    q.answer(jid, qid, "3,2,1", "ana")
    assert q.status(jid).images[0].state is ImageState.PAUSED  # the user's pause stands
    assert q.claim("c1", CPU) is None
    q.resume(jid, "a")
    assert q.status(jid).images[0].state is ImageState.WAITING
    assert take(q, "c1", CPU).image == "a"


def test_a_task_asked_while_paused_waits_for_both(q: Orchestrator) -> None:
    jid = q.submit(job(scene("a", tiles=2)))
    q.complete(take(q, "c1", CPU))
    m1, m2 = take(q, "g1", GPU), take(q, "g2", GPU)
    q.pause(jid, "a")
    qid = q.ask(m1, BANDS)
    assert q.status(jid).images[0].state is ImageState.PAUSED
    q.complete(m2)  # its sibling finishes
    q.resume(jid, "a")
    assert q.status(jid).images[0].state is ImageState.ASKING
    q.answer(jid, qid, "3,2,1", "ana")
    assert q.status(jid).images[0].state is ImageState.RUNNING  # it has done tasks
    assert take(q, "g1", GPU).index == m1.index


def test_only_the_holder_asks(q: Orchestrator, clock: Clock) -> None:
    q.submit(job(scene("a")))
    lease = take(q, "c1", CPU)
    with pytest.raises(LeaseLostError):
        q.ask(dataclasses.replace(lease, worker="c2"), BANDS)
    clock.now += LEASE_S + 1
    with pytest.raises(LeaseLostError):
        q.ask(lease, BANDS)


def test_questions_are_bounded() -> None:
    with pytest.raises(ValueError, match="key"):
        Ask("", "Which?")
    with pytest.raises(ValueError, match="text"):
        Ask("k", "")
    with pytest.raises(ValueError, match="suggestion"):
        Ask("k", "Which?", ("a", "b"), "c")
    with pytest.raises(ValueError, match="differ"):
        Ask("k", "Which?", ("a", "a"))
    with pytest.raises(ValueError, match="evidence"):
        Ask("k", "Which?", evidence="x" * (64 * 1024 + 1))
    with pytest.raises(ValueError, match="options"):
        Ask("k", "Which?", tuple(str(i) for i in range(21)))
    with pytest.raises(ValueError, match="option"):
        Ask("k", "Which?", ("",))
    with pytest.raises(ValueError, match="suggestion"):
        Ask("k", "Which?", (), "x" * 301)
    with pytest.raises(ValueError, match="answer"):
        Ask("k", "Which?").check_answer("")


# ------------------------------------------------------------------- the worker loop


def test_workers_run_a_job_and_keep_a_long_task_alive(make: Factory) -> None:
    """The worker on each queue, on real time: heartbeats keep a task past its lease."""
    q = make(lease_s=0.3)
    jid = q.submit(job(scene("s1"), scene("s2")))
    seen: list[str] = []

    def handler(ctx: TaskContext) -> None:
        if ctx.lease.kind == "match":
            ctx.report(0.5, "matching")
            time.sleep(0.4)  # past the first lease
            assert q.expire() == []
        seen.append(ctx.lease.kind)

    cpu = Worker(q, "cpu1", CPU, {"ingest": handler, "adjust": handler})
    gpu = Worker(q, "gpu1", GPU, {"match": handler})
    while cpu.run_once() | gpu.run_once():
        pass
    cpu.close()
    gpu.close()
    assert sorted(seen) == ["adjust"] * 2 + ["ingest"] * 2 + ["match"] * 4
    assert q.status(jid).state is JobState.DONE


def test_a_worker_drops_a_stopped_task(make: Factory) -> None:
    q = make(lease_s=0.15)
    jid = q.submit(job(image("x", ("match", GPU, 1))))

    def handler(ctx: TaskContext) -> None:
        q.stop(jid)
        assert ctx.cancelled.wait(2.0)
        ctx.check()

    w = Worker(q, "gpu1", GPU, {"match": handler})
    assert w.run_once()
    w.close()
    assert q.status(jid).state is JobState.STOPPED


def test_a_worker_asks_and_reads_the_answer(make: Factory) -> None:
    """FR-ASK-001: a handler that cannot go on asks; once answered, it reads the answer."""
    q = make()
    jid = q.submit(job(image("x", ("ingest", CPU, 1))))
    seen: list[str | None] = []

    def handler(ctx: TaskContext) -> None:
        bands = ctx.answer("bands")
        seen.append(bands)
        if bands is None:
            raise NeedsAnswerError(BANDS)

    w = Worker(q, "cpu1", CPU, {"ingest": handler})
    assert w.run_once()
    assert not w.run_once()  # the image waits for the user
    (asked,) = q.questions(jid)
    q.answer(jid, asked.id, "3,2,1", "ana")
    assert w.run_once()
    w.close()
    assert seen == [None, "3,2,1"]
    assert q.status(jid).state is JobState.DONE


def test_a_given_id_is_one_job(make: Factory) -> None:
    q = make()
    first = q.submit(job(scene("a")), "a" * 32)
    assert first == "a" * 32
    assert q.submit(job(scene("a")), "a" * 32) == first
    assert len(q.jobs()) == 1
    assert q.submit(job(scene("a"))) != first


def test_the_coordinators_tasks_go_to_it_alone(make: Factory) -> None:
    q = make()
    stages = (StageSpec("fetch", Resource.COORDINATOR), StageSpec("register", Resource.CPU))
    job_id = q.submit(JobSpec("dana", (ImageSpec("a", stages), ImageSpec("b", stages)), "before"))
    if isinstance(q, _RemoteWorkers):  # another machine never gets them
        with pytest.raises(Exception, match="coordinator runs its own"):
            q.claim("m1/cpu", Resource.COORDINATOR)
        return
    assert q.claim("m1/cpu", Resource.CPU) is None
    assert q.claim("m1/gpu", Resource.GPU) is None
    lease = q.claim("server/coordinator", Resource.COORDINATOR)
    assert lease is not None
    assert lease.kind == "fetch"
    q.change_payload(lease, lambda was: was + ", after")
    q.complete(lease)
    assert q.payload(job_id) == "before, after"
    with pytest.raises(LeaseLostError):
        q.change_payload(lease, lambda _: "late")
    second = q.claim("server/coordinator", Resource.COORDINATOR)
    assert second is not None
    q.complete(second)
    assert q.claim("server/coordinator", Resource.COORDINATOR) is None
    # The images are not the coordinator's machine's: two machines take one each, in order.
    got = [q.claim(w, Resource.CPU) for w in ("m1/cpu", "server/cpu")]
    assert [lease.image for lease in got if lease] == ["a", "b"]


def test_a_job_that_downloads_holds_no_place(make: Factory) -> None:
    q = make(max_admitted=1)
    if isinstance(q, _RemoteWorkers):
        return  # the coordinator's tasks are not another machine's
    fetched = (StageSpec("fetch", Resource.COORDINATOR), StageSpec("register", CPU))
    first = q.submit(JobSpec("ana", (ImageSpec("a", fetched), ImageSpec("b", fetched))))
    ready = q.submit(job(image("c", ("register", CPU, 1))))
    state = lambda j: q.status(j).state  # noqa: E731
    assert (state(first), state(ready)) == (JobState.QUEUED, JobState.RUNNING)
    assert q.queue_stats().tasks[("ready", "coordinator")] == 2
    assert q.queue_stats().wait_s == 0  # it waits for no place
    q.pause(first)
    assert q.claim("server/coordinator", Resource.COORDINATOR) is None
    assert ("ready", "coordinator") not in q.queue_stats().tasks
    assert (state(first), q.status(first).paused) == (JobState.QUEUED, True)
    assert [s.paused for s in q.jobs()] == [True, False]
    q.resume(first)
    assert not q.status(first).paused
    a = q.claim("server/coordinator", Resource.COORDINATOR)
    assert a is not None
    assert a.job_id == first
    q.complete(a)
    b = q.claim("server/coordinator", Resource.COORDINATOR)
    assert b is not None
    c = q.claim("m/cpu", CPU)
    assert c is not None
    assert c.job_id == ready
    assert q.claim("n/cpu", CPU) is None  # a's download is here, but not all of its job's
    q.complete(c)
    assert state(first) == JobState.QUEUED
    q.complete(b)
    assert state(first) == JobState.RUNNING
    later = q.submit(JobSpec("ana", (ImageSpec("d", fetched),)))
    d = q.claim("server/coordinator", Resource.COORDINATOR)
    assert d is not None
    q.complete(d)
    assert state(later) == JobState.QUEUED  # never more than max_admitted run
    q.stop(first)
    assert state(later) == JobState.RUNNING


def test_a_job_whose_only_download_is_paused_takes_no_place(make: Factory) -> None:
    q = make(max_admitted=1)
    if isinstance(q, _RemoteWorkers):
        return  # the coordinator's tasks are not another machine's
    fetched = (StageSpec("fetch", Resource.COORDINATOR), StageSpec("register", CPU))
    first = q.submit(JobSpec("ana", (ImageSpec("a", fetched),)))
    q.pause(first, "a")
    assert q.status(first).state == JobState.QUEUED
    other = q.submit(job(image("c", ("register", CPU, 1))))
    assert q.status(other).state == JobState.RUNNING
    assert q.queue_stats().wait_s == 0
    q.resume(first, "a")
    a = q.claim("server/coordinator", Resource.COORDINATOR)
    assert a is not None
    q.complete(a)
    assert q.status(first).state == JobState.QUEUED  # its files are here: for a place now
    q.stop(other)
    assert q.status(first).state == JobState.RUNNING


def test_a_job_whose_files_are_here_fetches_before_an_earlier_one(make: Factory) -> None:
    q = make()
    if isinstance(q, _RemoteWorkers):
        return  # the coordinator's tasks are not another machine's
    fetched = (StageSpec("fetch", Resource.COORDINATOR), StageSpec("register", CPU))
    early = q.submit(JobSpec("ana", (ImageSpec("a", fetched),)))
    q.pause(early)
    begun = q.submit(JobSpec("ana", (ImageSpec("b", fetched), ImageSpec("c", fetched))))
    b = q.claim("server/coordinator", Resource.COORDINATOR)
    assert b is not None
    q.resume(early)
    q.complete(b)
    got = [q.claim("server/coordinator", Resource.COORDINATOR) for _ in range(2)]
    assert [lease.job_id for lease in got if lease] == [begun, early]


@pytest.mark.parametrize("how", ["pause", "stop", "fail"])
def test_an_image_whose_download_ends_or_waits_does_not_hold_the_rest(
    make: Factory, how: str
) -> None:
    q = make()
    if isinstance(q, _RemoteWorkers):
        return  # the coordinator's tasks are not another machine's
    fetched = (StageSpec("fetch", Resource.COORDINATOR), StageSpec("register", CPU))
    job_id = q.submit(JobSpec("ana", (ImageSpec("a", fetched), ImageSpec("b", fetched))))
    a = q.claim("server/coordinator", Resource.COORDINATOR)
    assert a is not None
    q.complete(a)
    assert q.status(job_id).state == JobState.QUEUED
    if how == "fail":
        b = q.claim("server/coordinator", Resource.COORDINATOR)
        assert b is not None
        q.fail(b, "no such map", retry=False)
    else:
        getattr(q, how)(job_id, "b")
    assert q.status(job_id).state == JobState.RUNNING
    if how == "pause":  # once resumed, it downloads in the running job
        q.resume(job_id, "b")
        assert q.claim("server/coordinator", Resource.COORDINATOR) is not None


# ------------------------------------------------------------- images added to a job


def more(*images: ImageSpec, payload: str = "") -> Callable[[str], JobSpec]:
    return lambda was: JobSpec("ana", images, was + payload)


def states(q: Orchestrator, job_id: str) -> dict[str, ImageState]:
    return {i.name: i.state for i in q.status(job_id).images}


def test_an_image_joins_a_running_job(q: Orchestrator) -> None:
    one = image("a", ("match", CPU, 2), ("export", CPU, 1))
    job_id = q.submit(JobSpec("ana", (one,), "1"))
    first = take(q, "m1/cpu", CPU)
    q.extend(job_id, more(dataclasses.replace(one, name="b"), payload="2"))
    assert q.payload(job_id) == "12"
    status = q.status(job_id)
    assert [(i.name, i.state, i.tasks_total) for i in status.images] == [
        ("a", ImageState.RUNNING, 3), ("b", ImageState.WAITING, 3)]  # fmt: skip
    assert status.events[-1] == "1 image added"
    q.complete(first)
    ids = {first.task_id}
    for _ in range(5):  # every other task of both, each once
        lease = take(q, "m1/cpu", CPU)
        assert lease.task_id not in ids
        ids.add(lease.task_id)
        assert q.status(job_id).state is JobState.RUNNING
        q.complete(lease)
    assert q.status(job_id).state is JobState.DONE
    assert set(states(q, job_id).values()) == {ImageState.SUCCEEDED}


def test_an_ended_job_runs_again_for_the_added_image_only(make: Factory) -> None:
    q = make(max_admitted=1)
    one = image("a", ("match", CPU, 1))
    job_id = q.submit(job(one))
    run(q, "w", CPU)
    assert q.status(job_id).state is JobState.DONE
    other = q.submit(job(one))
    q.extend(job_id, more(image("b", ("match", CPU, 1))))
    assert q.status(job_id).state is JobState.QUEUED  # behind the job submitted meanwhile
    assert (q.status(other).position, q.status(job_id).position) == (0, 1)
    assert states(q, job_id) == {"a": ImageState.SUCCEEDED, "b": ImageState.WAITING}
    assert take(q, "w", CPU).job_id == other
    q.stop(other)
    lease = take(q, "w", CPU)
    assert (lease.job_id, lease.image) == (job_id, "b")
    q.complete(lease)
    assert q.status(job_id).state is JobState.DONE
    assert q.status(job_id).events[-1] == "done"


def test_an_image_already_there_starts_over_only_if_it_did_not_succeed(q: Orchestrator) -> None:
    a, b, c = (image(n, ("match", CPU, 1)) for n in "abc")
    job_id = q.submit(job(a, b, c))
    q.complete(take(q, "w", CPU))
    q.fail(take(q, "w", CPU), "no", retry=False)
    before = q.status(job_id)
    q.extend(job_id, more(a, c, payload="unused"))  # done, and waiting: nothing to do
    assert (q.status(job_id), q.payload(job_id)) == (before, "")
    q.extend(job_id, more(a, b))
    assert states(q, job_id)["b"] is ImageState.WAITING
    assert q.status(job_id).events[-1] == "1 image started over"
    left = [take(q, "w", CPU), take(q, "w", CPU)]
    assert {lease.image for lease in left} == {"b", "c"}
    for lease in left:
        q.complete(lease)
    assert q.status(job_id).state is JobState.DONE
    assert q.claim("w", CPU) is None


def test_an_image_added_to_a_paused_job_waits_with_it(q: Orchestrator) -> None:
    job_id = q.submit(job(image("a", ("match", CPU, 1))))
    q.pause(job_id)
    q.extend(job_id, more(image("b", ("match", CPU, 1))))
    assert q.claim("w", CPU) is None
    q.resume(job_id)
    assert {take(q, "w", CPU).image for _ in range(2)} == {"a", "b"}
    q.stop(job_id)
    q.extend(job_id, more(image("c", ("match", CPU, 1))))  # the stopped ones stay stopped
    assert states(q, job_id)["a"] is ImageState.STOPPED
    assert take(q, "w", CPU).image == "c"


def test_what_cannot_join_a_job_changes_nothing(q: Orchestrator) -> None:
    one = image("a", ("match", CPU, 1))
    job_id = q.submit(job(one))
    before = q.status(job_id)

    def broken(_: str) -> JobSpec:
        raise RuntimeError("no")

    whole = ImageSpec("b", (StageSpec("match", CPU), StageSpec("adjust", CPU, whole_job=True)))
    big = image("b", ("match", CPU, MAX_TASKS))
    many = tuple(image(f"i{n}", ("match", CPU, 1)) for n in range(MAX_IMAGES))
    for change, error in (
        (broken, RuntimeError), (more(whole), ValueError), (more(big), JobFullError),
        (more(*many), JobFullError),
        (more(image("b", ("m", CPU, 1)), payload="x" * (MAX_PAYLOAD_BYTES + 1)), JobFullError),
    ):  # fmt: skip
        with pytest.raises(error):
            q.extend(job_id, change)
    assert (q.status(job_id), q.payload(job_id)) == (before, "")
    with pytest.raises(UnknownJobError):
        q.extend("0" * 32, more(one))


def test_a_job_that_grows_takes_no_other_jobs_turn(make: Factory) -> None:
    now = [100.0]
    q = make(max_admitted=2, wall=lambda: now[0])
    one = image("a", ("match", CPU, 1))
    grows, other = q.submit(job(one)), q.submit(job(one))
    q.extend(grows, more(dataclasses.replace(one, name="b")))
    assert [take(q, "w", CPU).job_id for _ in range(3)] == [other, grows, grows]
    # Ended, then queued again behind two running jobs: it has waited since then only.
    q.stop(grows)
    q.submit(job(one))
    now[0] = 1000.0
    q.extend(grows, more(dataclasses.replace(one, name="c")))
    now[0] = 1005.0
    assert q.queue_stats().wait_s == 5.0


def test_an_added_images_download_holds_no_image_that_has_its_own(make: Factory) -> None:
    q = make(max_admitted=1)
    if isinstance(q, _RemoteWorkers):
        return  # the coordinator's tasks are not another machine's
    fetched = (StageSpec("fetch", Resource.COORDINATOR), StageSpec("register", CPU))
    job_id = q.submit(JobSpec("ana", (ImageSpec("a", fetched),)))
    q.extend(job_id, more(ImageSpec("b", fetched)))
    assert q.status(job_id).state is JobState.QUEUED
    assert q.queue_stats().wait_s == 0
    other = q.submit(JobSpec("ana", (ImageSpec("c", fetched),)))
    q.complete(take(q, "server/coordinator", Resource.COORDINATOR))
    assert take(q, "w", CPU).image == "a"  # b's download is still to come
    # Its next download is no sooner than another job's for it.
    q.extend(job_id, more(ImageSpec("d", fetched)))
    assert take(q, "server/coordinator", Resource.COORDINATOR).job_id == other
