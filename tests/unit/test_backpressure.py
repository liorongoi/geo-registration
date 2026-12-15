"""Memory back-pressure and one worker per GPU (plan, Phase 5)."""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from georeg import cli
from georeg.audit import MemoryAuditLog
from georeg.compute import device as device_module
from georeg.jobs import (
    ImageSpec,
    JobSpec,
    MemoryOrchestrator,
    Resource,
    StageSpec,
    TaskContext,
    Worker,
)
from georeg.jobs import nodes as nodes_module
from georeg.jobs.nodes import Headroom, NodeReport, device_used_mb, rss_mb
from georeg.jobs.registration import _device
from georeg.jobs.storage import StorageRoots

GPU, CPU = Resource.GPU, Resource.CPU


def headroom(*, busy: bool = True, ram: tuple[int | None, int | None] = (1000, 500),
             rss: int | None = 100, gpu: tuple[int, int] | None = (1000, 100),
             budget_mb: int | None = 1000, device: int | None = 0) -> Headroom:  # fmt: skip
    return Headroom(lambda: busy, budget_mb=budget_mb, device=device, ram=lambda: ram,
                    rss=lambda: rss, gpu=lambda i: gpu, trim=lambda: None)  # fmt: skip


def test_a_worker_with_room_goes_ahead() -> None:
    assert headroom()() == ""


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [({"ram": (1000, 99)}, "99 MiB of 1000 MiB RAM available"),
     ({"rss": 901}, "901 MiB of its 1000 MiB budget"),
     ({"gpu": (1000, 901)}, "GPU 0 has 901 MiB of 1000 MiB in use")],
)  # fmt: skip
def test_a_worker_near_its_memory_holds_back(kwargs: dict[str, object], reason: str) -> None:
    assert reason in headroom(**kwargs)()  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [{"ram": (None, None), "rss": None, "gpu": None},  # nothing can be told
     {"rss": 5000, "budget_mb": None},  # no budget
     {"gpu": (1000, 999), "device": None},  # a CPU worker
     {"busy": False, "ram": (1000, 1), "rss": 5000, "gpu": (1000, 999)}],  # nothing running
)  # fmt: skip
def test_what_cannot_be_told_or_freed_does_not_hold_a_worker(kwargs: dict[str, object]) -> None:
    assert headroom(**kwargs)() == ""  # type: ignore[arg-type]


def test_memory_kept_after_a_task_is_given_back_before_a_worker_is_held() -> None:
    sizes = iter([950, 400])  # over the budget's share until the allocator gives back
    trimmed: list[bool] = []
    room = Headroom(lambda: True, budget_mb=1000, ram=lambda: (1000, 500),
                    rss=lambda: next(sizes), trim=lambda: trimmed.append(True))  # fmt: skip
    assert room() == ""
    assert trimmed == [True]


def test_idle_workers_short_of_memory_take_one_task_between_them() -> None:
    q = MemoryOrchestrator()
    q.submit(JobSpec("lior", tuple(ImageSpec(f"i{i}", (StageSpec("k", CPU),)) for i in range(4))))
    workers: list[Worker] = []
    gate = threading.Lock()
    started, release = threading.Barrier(2), threading.Event()

    def work(ctx: TaskContext) -> None:
        started.wait(5)
        release.wait(5)

    def busy() -> bool:
        return any(w.busy for w in workers)

    room = Headroom(busy, ram=lambda: (1000, 1), rss=lambda: None)  # 0.1% free
    workers += [Worker(q, f"m/cpu{i}", CPU, {"k": work}, hold=room, gate=gate)
                for i in range(2)]  # fmt: skip
    first = threading.Thread(target=workers[0].run_once)
    first.start()
    started.wait(5)  # the first runs its task
    assert not workers[1].run_once()  # held: the first is busy and memory is short
    release.set()
    first.join()
    assert workers[1].run_once()  # nothing runs now: it goes ahead


def test_a_check_that_fails_holds_nothing_back(caplog: pytest.LogCaptureFixture) -> None:
    q = MemoryOrchestrator()
    q.submit(JobSpec("lior", (ImageSpec("a", (StageSpec("k", CPU),)),)))

    def broken() -> str:
        raise OSError("no /proc")

    assert Worker(q, "m/cpu", CPU, {"k": lambda ctx: None}, hold=broken).run_once()
    assert "its memory cannot be checked" in caplog.text


@pytest.mark.parametrize(("ram_free", "gpu_used"), [(0, 0.5), (1, 0.5), (0.1, 0), (0.1, 1)])
def test_the_shares_are_checked(ram_free: float, gpu_used: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        Headroom(lambda: True, ram_free=ram_free, gpu_used=gpu_used)


def test_this_process_and_gpu_memory_are_read() -> None:
    rss = rss_mb()
    assert rss is None or rss > 0
    assert device_used_mb(0) is None  # CUDA not started here: asking starts nothing


def test_a_held_worker_claims_nothing_until_there_is_room(
    caplog: pytest.LogCaptureFixture,
) -> None:
    q = MemoryOrchestrator()
    q.submit(JobSpec("lior", (ImageSpec("a", (StageSpec("k", CPU),)),)))
    reason = ["short of RAM"]
    ran: list[str] = []
    w = Worker(q, "m/cpu", CPU, {"k": lambda ctx: ran.append("k")}, hold=lambda: reason[0])
    with caplog.at_level(logging.INFO, "georeg.jobs.worker"):
        assert not w.run_once()
        assert not w.run_once()  # logged once, not at every poll
        reason[0] = ""
        assert w.run_once()
    assert ran == ["k"]
    assert [r.getMessage() for r in caplog.records] == [
        "worker m/cpu holds back new tasks: short of RAM",
        "worker m/cpu takes tasks again",
    ]


def test_a_held_worker_leaves_the_task_to_others() -> None:
    q = MemoryOrchestrator()
    q.submit(JobSpec("lior", (ImageSpec("a", (StageSpec("k", CPU),)),)))
    ran: list[str] = []
    held = Worker(q, "m/cpu", CPU, {"k": lambda ctx: ran.append("m")}, hold=lambda: "full")
    free = Worker(q, "n/cpu", CPU, {"k": lambda ctx: ran.append("n")})
    assert not held.run_once()
    assert free.run_once()
    assert ran == ["n"]


def test_a_worker_is_busy_while_its_task_runs() -> None:
    q = MemoryOrchestrator()
    q.submit(JobSpec("lior", (ImageSpec("a", (StageSpec("k", GPU),)),)))
    seen: list[tuple[bool, str | None]] = []
    w = Worker(q, "m/gpu1", GPU, {"k": lambda ctx: seen.append((w.busy, ctx.device))},
               device="cuda:1")  # fmt: skip
    assert not w.busy
    assert w.run_once()
    assert seen == [(True, "cuda:1")]
    assert not w.busy


def test_a_task_runs_on_its_workers_device() -> None:
    lease: Any = None  # _device reads the resource and the device only
    assert _device(TaskContext(lease, CPU, "cuda:3")).kind.value == "cpu"
    assert _device(TaskContext(lease, GPU, "cpu")).kind.value == "cpu"  # the worker's own
    with pytest.raises(RuntimeError, match=r"out of range|not available"):
        _device(TaskContext(lease, GPU, "cuda:7"))


@pytest.mark.parametrize(
    ("gpus", "slots"),
    [(0, [(GPU, "gpu", None), (CPU, "cpu", None)]),
     (1, [(GPU, "gpu", 0), (CPU, "cpu", None)]),
     (3, [(GPU, "gpu0", 0), (GPU, "gpu1", 1), (GPU, "gpu2", 2), (CPU, "cpu", None)])],
)  # fmt: skip
def test_a_machine_runs_a_gpu_worker_per_gpu(
    monkeypatch: pytest.MonkeyPatch, gpus: int, slots: list[object]
) -> None:
    monkeypatch.setattr(device_module, "cuda_count", lambda: gpus)
    monkeypatch.delenv("GEOREG_DEVICE", raising=False)
    assert cli._slots([GPU, CPU]) == slots
    assert cli._slots([CPU]) == [(CPU, "cpu", None)]


@pytest.mark.parametrize(
    ("chosen", "slots"),
    [("cuda:2", [(GPU, "gpu", 2)]), ("cuda", [(GPU, "gpu", 0)]), ("cpu", [(GPU, "gpu", None)]),
     ("auto", [(GPU, "gpu0", 0), (GPU, "gpu1", 1), (GPU, "gpu2", 2)])],
)  # fmt: skip
def test_georeg_device_names_the_one_gpu_to_use(
    monkeypatch: pytest.MonkeyPatch, chosen: str, slots: list[object]
) -> None:
    import torch  # noqa: PLC0415

    monkeypatch.setattr(device_module, "cuda_count", lambda: 3)
    monkeypatch.setenv("GEOREG_DEVICE", chosen)
    if chosen != "auto":  # what select_device makes of it, on a machine with 3 GPUs
        named = torch.device("cuda:0" if chosen == "cuda" else chosen)
        monkeypatch.setattr(device_module, "select_device",
                            lambda: SimpleNamespace(torch_device=named))  # fmt: skip
    assert cli._slots([GPU]) == slots


def test_the_workers_of_a_machine_with_two_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_module, "cuda_count", lambda: 2)
    monkeypatch.setattr(nodes_module, "budget_mb", lambda: 4096)
    sent: list[NodeReport] = []
    got = threading.Event()

    def send(report: NodeReport) -> None:
        sent.append(report)
        got.set()

    stop, threads = cli._start_workers(MemoryOrchestrator(), StorageRoots({}), [GPU, CPU], "m",
                                       MemoryAuditLog(), send=send)  # fmt: skip
    try:
        assert got.wait(30)
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert [w.name for w in sent[0].workers] == ["m/gpu0", "m/gpu1", "m/cpu"]
