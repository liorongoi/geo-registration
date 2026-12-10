"""Per-worker thread and memory caps.

A worker is one process that runs jobs. Several share a host or a container, so each must
stay inside its share of the CPUs and memory instead of sizing itself from the whole
machine. Several libraries run their own thread pools: Numba (masks, geometry kernels),
PyTorch (FFTs and CPU matchers), OpenCV (classical features) and BLAS/OpenMP (NumPy
linear algebra). Left alone, each starts one thread per host core, so a 4-CPU container
on a 64-core node runs hundreds of threads that fight over 4 CPUs.

``detect_limits`` finds the worker's share: ``$GEOREG_THREADS`` and ``$GEOREG_MEMORY_MB``
first, then the tightest cgroup limit on the process's own cgroup and its ancestors
(Linux, v2 or v1), then the CPUs this process may run on. ``apply_limits`` caps the
thread pools to it. ``thread_env`` gives the variables a child worker process needs,
because some pools (OpenMP, BLAS, Numba) read their size only at start.

The memory figure is a budget, not an enforced limit: callers size tile batches and
prefetch queues from it. A hard limit (``RLIMIT_AS``) would break CUDA and Numba, which
reserve far more address space than they use.
"""

from __future__ import annotations

import importlib
import math
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

import numba
import threadpoolctl
import torch

THREADS_VAR: Final = "GEOREG_THREADS"
MEMORY_VAR: Final = "GEOREG_MEMORY_MB"
CGROUP_ROOT: Final = Path("/sys/fs/cgroup")
PROC_CGROUP: Final = Path("/proc/self/cgroup")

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
    """Contents of a cgroup file, or ``None`` where the file does not exist."""
    try:
        return path.read_text(encoding="ascii").strip()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _cgroup_int(path: Path, text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(
            f"cannot read the cgroup limit in {path}: {text!r} is not a whole number; "
            f"set ${THREADS_VAR} and ${MEMORY_VAR} to override"
        ) from None


def _cpu_v2(d: Path) -> int | None:
    text = _read(d / "cpu.max")  # "max 100000" or "<quota> <period>"
    if text is None or text.startswith("max"):
        return None
    quota, _, period = text.partition(" ")
    return _quota(d / "cpu.max", quota, period or "100000")


def _cpu_v1(d: Path) -> int | None:
    quota, period = _read(d / "cpu.cfs_quota_us"), _read(d / "cpu.cfs_period_us")
    if quota is None or period is None or quota.startswith("-"):  # -1: no quota
        return None
    return _quota(d / "cpu.cfs_quota_us", quota, period)


def _quota(path: Path, quota: str, period: str) -> int:
    """CPUs a quota allows, rounded up (2.5 CPUs need 3 threads to use them)."""
    return max(1, math.ceil(_cgroup_int(path, quota) / _cgroup_int(path, period)))


def _memory_v2(d: Path) -> int | None:
    text = _read(d / "memory.max")
    return None if text is None or text == "max" else _cgroup_int(d / "memory.max", text)


def _memory_v1(d: Path) -> int | None:
    text = _read(d / "memory.limit_in_bytes")
    if text is None:
        return None
    limit = _cgroup_int(d / "memory.limit_in_bytes", text)
    return None if limit >= _V1_UNLIMITED else limit


def _own_cgroups(proc_cgroup: Path) -> dict[str, str]:
    """Controller name to this process's cgroup path ("" is the v2 unified hierarchy)."""
    paths: dict[str, str] = {}
    for line in (_read(proc_cgroup) or "").splitlines():
        _, controllers, path = line.split(":", 2)
        for name in controllers.split(",") if controllers else [""]:
            paths[name] = path
    return paths


def _chain(mount: Path, path: str) -> list[Path]:
    """The mount point and, below it, the process's cgroup and each of its ancestors.

    A container with its own cgroup namespace sees its cgroup at the mount point; a
    systemd service or a host-namespace container sees its path below it. Directories that
    are not there are harmless: their files read as absent.
    """
    parts = PurePosixPath(path or "/").parts[1:]
    return [mount] + [mount.joinpath(*parts[: i + 1]) for i in range(len(parts))]


def _cgroup_limits(root: Path, proc_cgroup: Path) -> tuple[int | None, int | None]:
    """The tightest CPU quota and memory limit over this process's cgroups (v2 and v1)."""
    own = _own_cgroups(proc_cgroup)
    unified = _chain(root, own.get("", "/"))
    cpus = [_cpu_v2(d) for d in unified]
    cpus += [_cpu_v1(d) for d in _chain(root / "cpu", own.get("cpu", "/"))]
    memory = [_memory_v2(d) for d in unified]
    memory += [_memory_v1(d) for d in _chain(root / "memory", own.get("memory", "/"))]
    return (
        min((n for n in cpus if n is not None), default=None),
        min((n for n in memory if n is not None), default=None),
    )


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


def detect_limits(cgroup_root: Path = CGROUP_ROOT, proc_cgroup: Path = PROC_CGROUP) -> WorkerLimits:
    """This worker's share of CPUs and memory.

    Order: ``$GEOREG_THREADS`` / ``$GEOREG_MEMORY_MB``, then the tightest cgroup limit on
    the process's own cgroup or its ancestors (Linux), then the CPUs in the affinity mask.
    On Windows and macOS there are no cgroups, and the affinity count (or all cores) is used.
    """
    quota, cgroup_memory = _cgroup_limits(cgroup_root, proc_cgroup)
    env_threads = os.environ.get(THREADS_VAR)
    if env_threads:
        threads = _positive_int(THREADS_VAR, env_threads)
    else:
        cpus = _affinity_cpus()
        threads = cpus if quota is None else min(cpus, quota)
    env_mem = os.environ.get(MEMORY_VAR)
    memory = _positive_int(MEMORY_VAR, env_mem) << 20 if env_mem else cgroup_memory
    return WorkerLimits(threads, memory)


def apply_limits(limits: WorkerLimits) -> None:
    """Cap the thread pools of this process: Numba, PyTorch, OpenCV, BLAS and OpenMP.

    Call it at worker start, before any PyTorch work: PyTorch's inter-op pool can be sized
    only before it starts. Numba's setting is per calling thread, so call it again in every
    thread that runs kernels (the inter-op pool is then already at or below the cap).
    Numba cannot grow past the pool it started with (``NUMBA_NUM_THREADS``), so a larger
    request is clipped to it.
    """
    numba.set_num_threads(min(limits.threads, int(numba.config.NUMBA_NUM_THREADS)))  # type: ignore[attr-defined]
    torch.set_num_threads(limits.threads)
    if torch.get_num_interop_threads() > limits.threads:
        try:
            torch.set_num_interop_threads(limits.threads)
        except RuntimeError as e:
            raise RuntimeError(
                "PyTorch's inter-op pool has already started; call apply_limits at worker "
                "start, before any PyTorch work"
            ) from e
    # BLAS (NumPy, SciPy) and OpenMP pools already loaded in this process.
    threadpoolctl.threadpool_limits(limits.threads)
    try:  # OpenCV arrives with the CPU matcher route; until then there is nothing to cap.
        cv2 = importlib.import_module("cv2")
    except ModuleNotFoundError:
        return
    cv2.setNumThreads(limits.threads)


def thread_env(limits: WorkerLimits) -> dict[str, str]:
    """Variables to add to a child worker's environment so every thread pool starts at its cap.

    Only these variables are returned, not a whole environment: merge them, as in
    ``subprocess.Popen(cmd, env={**os.environ, **thread_env(limits)})``.
    """
    env = dict.fromkeys(POOL_VARS, str(limits.threads))
    env[THREADS_VAR] = str(limits.threads)
    if limits.memory_bytes is not None:
        env[MEMORY_VAR] = str(max(1, limits.memory_bytes // (1024 * 1024)))
    return env
