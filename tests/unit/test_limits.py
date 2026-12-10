from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numba
import pytest
import torch

from georeg.compute import limits as limits_mod
from georeg.compute.limits import (
    WorkerLimits,
    apply_limits,
    detect_limits,
    limit_this_thread,
    thread_env,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(limits_mod.THREADS_VAR, raising=False)
    monkeypatch.delenv(limits_mod.MEMORY_VAR, raising=False)
    # Pin the mode: its default is "hard" on Windows, which the cgroup tests do not expect.
    monkeypatch.setenv(limits_mod.MODE_VAR, "budget")
    monkeypatch.setattr(limits_mod, "_affinity_cpus", lambda: 64)


def detect(root: Path, proc: str = "") -> WorkerLimits:
    """detect_limits on a fake cgroup tree, with /proc/self/cgroup holding ``proc``."""
    _write(root, "proc-self-cgroup", proc)
    return detect_limits(root, root / "proc-self-cgroup")


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="ascii")


def test_cgroup_v2_quota_and_memory(tmp_path: Path) -> None:
    _write(tmp_path, "cpu.max", "250000 100000")  # 2.5 CPUs rounds up to 3
    _write(tmp_path, "memory.max", str(8 << 30))
    assert detect(tmp_path) == WorkerLimits(3, 8 << 30)


def test_cgroup_v2_without_limits(tmp_path: Path) -> None:
    _write(tmp_path, "cpu.max", "max 100000")
    _write(tmp_path, "memory.max", "max")
    assert detect(tmp_path) == WorkerLimits(64, None)


def test_cgroup_v1(tmp_path: Path) -> None:
    _write(tmp_path, "cpu/cpu.cfs_quota_us", "400000")
    _write(tmp_path, "cpu/cpu.cfs_period_us", "100000")
    _write(tmp_path, "memory/memory.limit_in_bytes", str(1 << 30))
    assert detect(tmp_path) == WorkerLimits(4, 1 << 30)


def test_cgroup_v1_unlimited(tmp_path: Path) -> None:
    _write(tmp_path, "cpu/cpu.cfs_quota_us", "-1")
    _write(tmp_path, "cpu/cpu.cfs_period_us", "100000")
    _write(tmp_path, "memory/memory.limit_in_bytes", str(9223372036854771712))
    assert detect(tmp_path) == WorkerLimits(64, None)


def test_systemd_service_cgroup_below_the_mount(tmp_path: Path) -> None:
    _write(tmp_path, "cpu.max", "max 100000")
    _write(tmp_path, "system.slice/georeg.service/cpu.max", "400000 100000")
    _write(tmp_path, "system.slice/georeg.service/memory.max", str(2 << 30))
    assert detect(tmp_path, "0::/system.slice/georeg.service\n") == WorkerLimits(4, 2 << 30)


def test_tightest_ancestor_wins(tmp_path: Path) -> None:
    _write(tmp_path, "kubepods/cpu.max", "200000 100000")
    _write(tmp_path, "kubepods/pod1/cpu.max", "800000 100000")
    _write(tmp_path, "kubepods/pod1/memory.max", str(4 << 30))
    _write(tmp_path, "kubepods/memory.max", str(1 << 30))
    assert detect(tmp_path, "0::/kubepods/pod1\n") == WorkerLimits(2, 1 << 30)


def test_cgroup_v1_per_controller_paths(tmp_path: Path) -> None:
    _write(tmp_path, "cpu/docker/abc/cpu.cfs_quota_us", "300000")
    _write(tmp_path, "cpu/docker/abc/cpu.cfs_period_us", "100000")
    _write(tmp_path, "memory/docker/abc/memory.limit_in_bytes", str(3 << 30))
    proc = "4:memory:/docker/abc\n2:cpu,cpuacct:/docker/abc\n1:name=systemd:/\n0::/\n"
    assert detect(tmp_path, proc) == WorkerLimits(3, 3 << 30)


def test_quota_never_exceeds_affinity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits_mod, "_affinity_cpus", lambda: 2)
    _write(tmp_path, "cpu.max", "800000 100000")
    assert detect(tmp_path).threads == 2


def test_no_cgroup_uses_affinity(tmp_path: Path) -> None:
    assert detect(tmp_path / "absent") == WorkerLimits(64, None)


def test_environment_overrides_cgroup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, "cpu.max", "garbage")  # never read: the overrides are set
    _write(tmp_path, "memory.max", "garbage")
    monkeypatch.setenv(limits_mod.THREADS_VAR, "16")
    monkeypatch.setenv(limits_mod.MEMORY_VAR, "512")
    assert detect(tmp_path) == WorkerLimits(16, 512 << 20)


@pytest.mark.parametrize("value", ["0", "-2", "four", "1.5"])
def test_bad_environment_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(limits_mod.THREADS_VAR, value)
    with pytest.raises(ValueError, match=limits_mod.THREADS_VAR):
        detect(tmp_path)


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        ("cpu.max", "abc 100000"),
        ("memory.max", "lots"),
        ("cpu/cpu.cfs_quota_us", "x"),
        ("memory/memory.limit_in_bytes", ""),
    ],
)
def test_unreadable_cgroup_value_is_reported(tmp_path: Path, rel: str, text: str) -> None:
    _write(tmp_path, rel, text)
    if rel.startswith("cpu/"):
        _write(tmp_path, "cpu/cpu.cfs_period_us", "100000")
    with pytest.raises(ValueError, match="cgroup limit"):
        detect(tmp_path)


def test_limits_are_validated() -> None:
    with pytest.raises(ValueError, match="threads"):
        WorkerLimits(0)
    with pytest.raises(ValueError, match="memory"):
        WorkerLimits(1, 0)


@dataclass
class Pools:
    """Records the calls apply_limits makes on pools that last for the whole process."""

    interop: int = 64
    blas: list[int] = field(default_factory=list)
    #: OpenCV's getNumThreads does not echo setNumThreads on every backend (macOS GCD).
    opencv: list[int] = field(default_factory=list)
    started: bool = False

    def set_interop(self, n: int) -> None:
        if self.started:
            raise RuntimeError("parallel work has started")
        self.interop = n


@pytest.fixture
def pools(monkeypatch: pytest.MonkeyPatch) -> Iterator[Pools]:
    fake = Pools()
    monkeypatch.setattr(limits_mod.torch, "get_num_interop_threads", lambda: fake.interop)
    monkeypatch.setattr(limits_mod.torch, "set_num_interop_threads", fake.set_interop)
    monkeypatch.setattr(limits_mod.threadpoolctl, "threadpool_limits", fake.blas.append)
    monkeypatch.setattr(limits_mod.cv2, "setNumThreads", fake.opencv.append)
    before = numba.get_num_threads(), torch.get_num_threads()
    yield fake
    numba.set_num_threads(before[0])
    torch.set_num_threads(before[1])


def test_apply_caps_thread_pools(pools: Pools) -> None:
    apply_limits(WorkerLimits(1))
    assert numba.get_num_threads() == 1
    assert torch.get_num_threads() == 1
    assert pools.interop == 1
    assert pools.blas == [1]
    assert pools.opencv == [1]
    apply_limits(WorkerLimits(10_000))  # clipped to Numba's pool, no error
    assert numba.get_num_threads() == numba.config.NUMBA_NUM_THREADS
    assert pools.interop == 1  # never raised: it can only be set once


def test_apply_after_torch_started_says_when_to_call(pools: Pools) -> None:
    pools.started = True
    with pytest.raises(RuntimeError, match="before any PyTorch work"):
        apply_limits(WorkerLimits(2))
    pools.interop = 2  # already at the cap: other worker threads may call it again
    apply_limits(WorkerLimits(2))


def test_thread_env() -> None:
    env = thread_env(WorkerLimits(4, 3 << 20))
    assert all(env[name] == "4" for name in limits_mod.POOL_VARS)
    assert env[limits_mod.THREADS_VAR] == "4"
    assert env[limits_mod.MEMORY_VAR] == "3"
    assert env[limits_mod.MODE_VAR] == "budget"
    assert limits_mod.MEMORY_VAR not in thread_env(WorkerLimits(2))


def test_affinity_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()  # the real helper, not the fixture's stand-in
    assert limits_mod._affinity_cpus() >= 1
    monkeypatch.delattr(limits_mod.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(limits_mod.os, "cpu_count", lambda: None)
    assert limits_mod._affinity_cpus() == 1


def test_limit_this_thread_is_per_thread(pools: Pools) -> None:
    seen: list[int] = []

    def worker() -> None:
        limit_this_thread(WorkerLimits(1))
        seen.append(numba.get_num_threads())

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen == [1]


def test_memory_mode_defaults_by_platform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(limits_mod.MODE_VAR)
    monkeypatch.setattr(limits_mod.sys, "platform", "linux")
    assert not detect(tmp_path).hard_memory
    monkeypatch.setattr(limits_mod.sys, "platform", "win32")
    monkeypatch.setenv(limits_mod.MEMORY_VAR, "2048")
    hard = detect(tmp_path)
    assert hard.hard_memory
    assert hard.memory_bytes == 2048 << 20
    assert thread_env(hard)[limits_mod.MODE_VAR] == "hard"
    monkeypatch.setenv(limits_mod.MODE_VAR, "budget")
    assert not detect(tmp_path).hard_memory


def test_hard_memory_is_windows_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits_mod.sys, "platform", "linux")
    monkeypatch.setenv(limits_mod.MODE_VAR, "hard")
    with pytest.raises(ValueError, match="Windows only"):
        detect(tmp_path)
    monkeypatch.setenv(limits_mod.MODE_VAR, "strict")
    with pytest.raises(ValueError, match=limits_mod.MODE_VAR):
        detect(tmp_path)


def test_apply_sets_windows_limit_only_in_hard_mode(
    pools: Pools, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(limits_mod, "_windows_memory_limit", calls.append, raising=False)
    monkeypatch.setattr(limits_mod.sys, "platform", "win32")
    apply_limits(WorkerLimits(1, 1 << 30))
    apply_limits(WorkerLimits(1, hard_memory=True))  # nothing to enforce
    assert calls == []
    apply_limits(WorkerLimits(1, 1 << 30, hard_memory=True))
    assert calls == [1 << 30]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Objects")
def test_windows_hard_limit_stops_allocation_cleanly() -> None:
    # In a child process: the job's limit lasts for the life of the process.
    code = (
        "from georeg.compute.limits import WorkerLimits, apply_limits\n"
        "apply_limits(WorkerLimits(1, 2 << 30, hard_memory=True))\n"
        "small = bytearray(64 << 20)\n"
        "try:\n"
        "    big = bytearray(4 << 30)\n"
        "except MemoryError:\n"
        "    print('stopped')\n"
    )
    out = subprocess.run(  # noqa: S603 (fixed code, this interpreter)
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True
    )
    assert out.stdout.strip() == "stopped"
