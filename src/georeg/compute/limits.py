"""Per-worker thread and memory caps.

A worker is one process that runs jobs. Several share a host or a container, so each must
stay inside its share of the CPUs and memory instead of sizing itself from the whole
machine. Three libraries run their own thread pools: Numba (masks, geometry kernels),
PyTorch (FFTs and CPU matchers) and OpenCV (classical features). Left alone, each starts
one thread per host core, so a 4-CPU container on a 64-core node runs 192 threads that
fight over 4 CPUs.

``detect_limits`` finds the worker's share: ``$GEOREG_THREADS`` and ``$GEOREG_MEMORY_MB``
first, then the container's cgroup quota (Linux, v2 or v1), then the CPUs this process may
run on. ``apply_limits`` caps the thread pools to it. ``thread_env`` gives the variables a
child worker process needs, because some pools (OpenMP, BLAS) read their size only at start.

The memory figure is a budget, not an enforced limit: callers size tile batches and
prefetch queues from it. A hard limit (``RLIMIT_AS``) would break CUDA and Numba, which
reserve far more address space than they use.
"""

from __future__ import annotations

import importlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numba
import torch

THREADS_VAR: Final = "GEOREG_THREADS"
MEMORY_VAR: Final = "GEOREG_MEMORY_MB"
CGROUP_ROOT: Final = Path("/sys/fs/cgroup")

#: Thread-pool size variables read once at library start (OpenMP, BLAS, Numba).
POOL_VARS: Final = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)

# cgroup v1 reports "no limit" as a huge page-aligned number rather than "max".
_V1_UNLIMITED = 1 << 62


@dataclass(frozen=True, slots=True)
class WorkerLimits:
    """The CPUs and memory one worker may use."""

    threads: int
    #: Memory budget in bytes, or ``None`` when nothing limits it.
    memory_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.threads < 1:
            raise ValueError("threads must be at least 1")
        if self.memory_bytes is not None and self.memory_bytes < 1:
            raise ValueError("memory_bytes must be positive")


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None


def _cgroup_cpus(root: Path) -> int | None:
    """CPUs allowed by the cgroup quota (rounded up), or ``None`` without a quota."""
    v2 = _read(root / "cpu.max")
    if v2 is not None:
        quota, _, period = v2.partition(" ")
        if quota == "max":
            return None
        q, p = int(quota), int(period or 100_000)
    else:
        q1 = _read(root / "cpu" / "cpu.cfs_quota_us")
        p1 = _read(root / "cpu" / "cpu.cfs_period_us")
        if q1 is None or p1 is None or int(q1) <= 0:
            return None
        q, p = int(q1), int(p1)
    return max(1, math.ceil(q / p))


def _cgroup_memory(root: Path) -> int | None:
    """Memory limit of the cgroup in bytes, or ``None`` without one."""
    v2 = _read(root / "memory.max")
    if v2 is not None:
        return None if v2 == "max" else int(v2)
    v1 = _read(root / "memory" / "memory.limit_in_bytes")
    if v1 is None or int(v1) >= _V1_UNLIMITED:
        return None
    return int(v1)


def _affinity_cpus() -> int:
    """CPUs this process may run on (affinity where the OS has it, else all)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _positive_int(name: str, value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise ValueError(f"${name} must be a whole number, got {value!r}") from None
    if n < 1:
        raise ValueError(f"${name} must be at least 1, got {n}")
    return n


def detect_limits(cgroup_root: Path = CGROUP_ROOT) -> WorkerLimits:
    """This worker's share of CPUs and memory.

    Order: ``$GEOREG_THREADS`` / ``$GEOREG_MEMORY_MB``, then the cgroup quota, then the
    CPUs in the affinity mask. The cgroup files are read where the container mounts them;
    on Windows and macOS there are none, and the affinity count (or all cores) is used.
    """
    cpus = _affinity_cpus()
    env_threads = os.environ.get(THREADS_VAR)
    if env_threads:
        threads = _positive_int(THREADS_VAR, env_threads)
    else:
        quota = _cgroup_cpus(cgroup_root)
        threads = cpus if quota is None else min(cpus, quota)
    env_mem = os.environ.get(MEMORY_VAR)
    memory = (
        _positive_int(MEMORY_VAR, env_mem) * 1024 * 1024 if env_mem else _cgroup_memory(cgroup_root)
    )
    return WorkerLimits(threads, memory)


def apply_limits(limits: WorkerLimits) -> None:
    """Cap the Numba, PyTorch and OpenCV thread pools of this process.

    Numba's setting is per calling thread: call this again in every thread that runs
    kernels. Numba cannot grow past the pool it started with (``NUMBA_NUM_THREADS``), so a
    larger request is clipped to it.
    """
    numba.set_num_threads(min(limits.threads, int(numba.config.NUMBA_NUM_THREADS)))  # type: ignore[attr-defined]
    torch.set_num_threads(limits.threads)
    try:  # OpenCV arrives with the CPU matcher route; until then there is nothing to cap.
        cv2 = importlib.import_module("cv2")
    except ModuleNotFoundError:
        return
    cv2.setNumThreads(limits.threads)


def thread_env(limits: WorkerLimits) -> dict[str, str]:
    """Environment for a child worker so that every thread pool starts at its cap."""
    env = dict.fromkeys(POOL_VARS, str(limits.threads))
    env[THREADS_VAR] = str(limits.threads)
    if limits.memory_bytes is not None:
        env[MEMORY_VAR] = str(max(1, limits.memory_bytes // (1024 * 1024)))
    return env
