"""The worker loop (georeg.jobs.worker): it runs tasks through handlers, keeps their
leases alive, and reports the outcome to the queue."""

from __future__ import annotations

import math
import threading
import time

import pytest

from georeg.jobs import (
    ImageSpec,
    ImageState,
    JobSpec,
    JobState,
    Lease,
    MemoryOrchestrator,
    PermanentTaskError,
    Resource,
    StageSpec,
    TaskCancelledError,
    TaskContext,
    Worker,
)

GPU, CPU = Resource.GPU, Resource.CPU


def job(*stages: StageSpec, images: int = 1) -> JobSpec:
    return JobSpec("lior", tuple(ImageSpec(f"img{i}", stages) for i in range(images)))


def drain(worker: Worker) -> int:
    n = 0
    while worker.run_once():
        n += 1
    return n


def test_handlers_know_what_their_worker_runs_on() -> None:
    q = MemoryOrchestrator()
    q.submit(job(StageSpec("k", CPU)))
    seen: list[Resource] = []
    Worker(q, "w", CPU, {"k": lambda ctx: seen.append(ctx.resource)}).run_once()
    assert seen == [CPU]


def test_tasks_run_in_stage_order_and_the_job_ends_done() -> None:
    q = MemoryOrchestrator()
    seen: list[tuple[str, int]] = []
    handlers = {k: (lambda ctx: seen.append((ctx.lease.kind, ctx.lease.index))) for k in "ab"}
    jid = q.submit(job(StageSpec("a", CPU, 2), StageSpec("b", CPU)))
    assert drain(Worker(q, "w1", CPU, handlers)) == 3
    assert seen == [("a", 0), ("a", 1), ("b", 0)]
    assert q.status(jid).state is JobState.DONE
    assert q.status(jid).images[0].state is ImageState.SUCCEEDED


def test_a_worker_takes_only_its_resource() -> None:
    q = MemoryOrchestrator()
    q.submit(job(StageSpec("m", GPU)))
    assert not Worker(q, "cpu", CPU, {"m": lambda ctx: None}).run_once()
    assert Worker(q, "gpu", "gpu", {"m": lambda ctx: None}).run_once()  # type: ignore[arg-type]


def test_a_permanent_error_fails_the_image_at_once() -> None:
    q = MemoryOrchestrator(max_attempts=3)
    calls: list[int] = []

    def bad(ctx: TaskContext) -> None:
        calls.append(ctx.lease.attempt)
        raise PermanentTaskError("no RPC in the image")

    jid = q.submit(job(StageSpec("ingest", CPU)))
    drain(Worker(q, "w", CPU, {"ingest": bad}))
    assert len(calls) == 1
    image = q.status(jid).images[0]
    assert image.state is ImageState.FAILED
    assert "no RPC in the image" in image.message


def test_other_errors_are_tried_again_up_to_max_attempts() -> None:
    q = MemoryOrchestrator(max_attempts=3)
    calls: list[int] = []

    def flaky(ctx: TaskContext) -> None:
        calls.append(ctx.lease.attempt)
        raise OSError("share not mounted")

    jid = q.submit(job(StageSpec("ingest", CPU)))
    drain(Worker(q, "w", CPU, {"ingest": flaky}))
    assert len(calls) == 3
    assert q.status(jid).images[0].state is ImageState.FAILED
    assert "OSError: share not mounted" in q.status(jid).images[0].message


def test_a_retry_that_succeeds_completes_the_task() -> None:
    q = MemoryOrchestrator(max_attempts=3)
    tries = iter([OSError("busy"), None])

    def once_flaky(ctx: TaskContext) -> None:
        err = next(tries)
        if err:
            raise err

    jid = q.submit(job(StageSpec("ingest", CPU)))
    drain(Worker(q, "w", CPU, {"ingest": once_flaky}))
    assert q.status(jid).images[0].state is ImageState.SUCCEEDED


def test_a_task_kind_without_a_handler_is_left_to_other_workers() -> None:
    q = MemoryOrchestrator(max_attempts=3)
    jid = q.submit(job(StageSpec("export", CPU)))
    assert Worker(q, "old", CPU, {}).run_once()  # an older worker without the handler
    assert q.status(jid).images[0].state is ImageState.RUNNING  # tried again, not failed
    assert drain(Worker(q, "new", CPU, {"export": lambda ctx: None})) == 1
    assert q.status(jid).images[0].state is ImageState.SUCCEEDED


def test_a_task_no_worker_can_run_fails_after_max_attempts() -> None:
    q = MemoryOrchestrator(max_attempts=3)
    jid = q.submit(job(StageSpec("export", CPU)))
    assert drain(Worker(q, "w", CPU, {})) == 3
    image = q.status(jid).images[0]
    assert image.state is ImageState.FAILED
    assert "no handler for task kind 'export'" in image.message


def test_the_heartbeat_keeps_a_long_task_and_sends_its_progress() -> None:
    q = MemoryOrchestrator(lease_s=0.3)
    jid = q.submit(job(StageSpec("match", GPU)))
    seen: list[float] = []

    def slow(ctx: TaskContext) -> None:
        ctx.report(0.5, "matching tile batch")
        time.sleep(0.35)  # past the first lease: only renewals keep it
        seen.append(q.status(jid).images[0].progress)
        assert q.expire() == []
        time.sleep(0.4)
        ctx.check()

    drain(Worker(q, "w", GPU, {"match": slow}))
    assert seen
    assert seen[0] == pytest.approx(0.5)
    assert q.status(jid).images[0].state is ImageState.SUCCEEDED


def test_a_stopped_task_is_dropped_and_not_reported() -> None:
    q = MemoryOrchestrator(lease_s=0.15)
    jid = q.submit(job(StageSpec("match", GPU)))
    checked = threading.Event()

    def long(ctx: TaskContext) -> None:
        q.stop(jid)
        assert ctx.cancelled.wait(2.0)  # the next renewal learns the task is gone
        checked.set()
        ctx.check()  # raises: the worker drops the task

    drain(Worker(q, "w", GPU, {"match": long}))
    assert checked.is_set()
    assert q.status(jid).state is JobState.STOPPED


def test_a_failure_after_the_lease_was_lost_is_not_reported() -> None:
    q = MemoryOrchestrator(lease_s=0.15)
    jid = q.submit(job(StageSpec("match", GPU)))

    def doomed(ctx: TaskContext) -> None:
        q.stop(jid)
        ctx.cancelled.wait(2.0)
        raise RuntimeError("would be a stale report")

    drain(Worker(q, "w", GPU, {"match": doomed}))
    assert q.status(jid).state is JobState.STOPPED
    assert not any("stale" in e for e in q.status(jid).events)


def test_a_completion_the_queue_refuses_is_ignored() -> None:
    q = MemoryOrchestrator()
    jid = q.submit(job(StageSpec("a", CPU)))
    # stopped while running, before any renewal could tell the worker
    drain(Worker(q, "w", CPU, {"a": lambda ctx: q.stop(jid)}))
    assert q.status(jid).state is JobState.STOPPED


def test_a_handler_that_cancels_itself_fails_and_is_retried() -> None:
    q = MemoryOrchestrator(max_attempts=2)
    tries: list[int] = []

    def gives_up(ctx: TaskContext) -> None:
        tries.append(ctx.lease.attempt)
        raise TaskCancelledError("sub-step cancelled")

    jid = q.submit(job(StageSpec("a", CPU)))
    drain(Worker(q, "w", CPU, {"a": gives_up}))
    assert len(tries) == 2
    image = q.status(jid).images[0]
    assert image.state is ImageState.FAILED
    assert "the handler cancelled the task" in image.message


def test_progress_must_be_finite() -> None:
    q = MemoryOrchestrator()
    q.submit(job(StageSpec("a", CPU)))
    lease = q.claim("w", CPU)
    assert lease is not None
    with pytest.raises(ValueError, match="finite"):
        TaskContext(lease, lease.resource).report(math.nan)


def test_one_heartbeat_thread_serves_every_task() -> None:
    # Leases long enough that a busy CI runner's thread scheduling (tenths of a second on
    # the hosted macOS runners) cannot let one run out; beats come every lease_s / 3.
    q = MemoryOrchestrator(lease_s=1.2)
    q.submit(job(StageSpec("a", CPU, 3)))
    threads: set[str] = set()

    def slow(ctx: TaskContext) -> None:
        time.sleep(0.45)  # past a beat
        threads.update(t.name for t in threading.enumerate() if "heartbeat" in t.name)

    w = Worker(q, "solo", CPU, {"a": slow})
    assert drain(w) == 3
    assert threads >= {"solo-heartbeat"}
    assert sum(t.name == "solo-heartbeat" for t in threading.enumerate()) == 1


def test_close_ends_the_heartbeat_thread() -> None:
    q = MemoryOrchestrator(lease_s=0.15)
    q.submit(job(StageSpec("a", CPU, 2)))
    w = Worker(q, "closing", CPU, {"a": lambda ctx: time.sleep(0.06)})
    assert w.run_once()
    assert any(t.name == "closing-heartbeat" for t in threading.enumerate())
    w.close()
    assert not any(t.name == "closing-heartbeat" for t in threading.enumerate())
    assert w.run_once()  # a new task starts a new heartbeat
    w.close()
    w.close()  # closing twice is harmless


def test_a_report_the_queue_cannot_take_is_left_to_the_lease() -> None:
    q = MemoryOrchestrator(lease_s=0.2)
    jid = q.submit(job(StageSpec("a", CPU)))
    real_complete = q.complete
    calls = iter([ConnectionError("database restarting")])

    def complete(lease: Lease) -> None:
        err = next(calls, None)
        if err:
            raise err
        real_complete(lease)

    q.complete = complete  # type: ignore[method-assign]
    w = Worker(q, "w", CPU, {"a": lambda ctx: None})
    assert w.run_once()  # the report is lost, the worker goes on
    time.sleep(0.25)
    assert q.expire()  # the lease ran out: the task is ready again
    assert drain(w) == 1
    assert q.status(jid).images[0].state is ImageState.SUCCEEDED


def test_run_survives_a_queue_that_cannot_be_reached() -> None:
    q = MemoryOrchestrator()
    real_claim = q.claim
    fails = iter([ConnectionError("down"), ConnectionError("down")])

    def claim(worker: str, resource: Resource) -> Lease | None:
        err = next(fails, None)
        if err:
            raise err
        return real_claim(worker, resource)

    q.claim = claim  # type: ignore[method-assign]
    done = threading.Event()
    stop = threading.Event()
    q.submit(job(StageSpec("a", CPU)))
    w = Worker(q, "w", CPU, {"a": lambda ctx: done.set()}, poll_s=0.01)
    t = threading.Thread(target=w.run, args=(stop,))
    t.start()
    assert done.wait(2.0)
    stop.set()
    t.join(2.0)
    assert not t.is_alive()


def test_report_clamps_progress() -> None:
    q = MemoryOrchestrator()
    q.submit(job(StageSpec("a", CPU)))
    lease = q.claim("w", CPU)
    assert lease is not None
    ctx = TaskContext(lease, lease.resource)
    ctx.report(1.7, "x")
    assert ctx._latest() == (1.0, "x")
    ctx.report(-1)
    assert ctx._latest() == (0.0, "")


def test_an_unreachable_queue_does_not_end_the_heartbeat() -> None:
    # Beats at 0.4 s (fails), 0.8 and 1.2 s; the task outlives its first lease.
    q = MemoryOrchestrator(lease_s=1.2)
    jid = q.submit(job(StageSpec("a", CPU)))
    real_renew = q.renew
    fails = iter([True])

    def renew(*args: object, **kw: object):  # type: ignore[no-untyped-def]
        if next(fails, False):
            raise ConnectionError("database restarting")
        return real_renew(*args, **kw)  # type: ignore[arg-type]

    q.renew = renew  # type: ignore[method-assign]
    drain(Worker(q, "w", CPU, {"a": lambda ctx: time.sleep(1.5)}))
    assert q.status(jid).images[0].state is ImageState.SUCCEEDED


def test_run_works_until_stopped() -> None:
    q = MemoryOrchestrator()
    done = threading.Event()
    stop = threading.Event()
    w = Worker(q, "w", CPU, {"a": lambda ctx: done.set()}, poll_s=0.01)
    t = threading.Thread(target=w.run, args=(stop,))
    t.start()
    q.submit(job(StageSpec("a", CPU)))
    assert done.wait(2.0)
    stop.set()
    t.join(2.0)
    assert not t.is_alive()


@pytest.mark.parametrize(("name", "poll_s"), [("", 1.0), ("w", 0.0)])
def test_worker_settings_are_checked(name: str, poll_s: float) -> None:
    with pytest.raises(ValueError, match=r"name|poll_s"):
        Worker(MemoryOrchestrator(), name, CPU, {}, poll_s=poll_s)
