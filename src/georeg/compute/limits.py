"""Per-worker thread and memory caps.

A worker is one process that runs jobs. Several share a host or a container, so each must
stay inside its share of the CPUs and memory instead of sizing itself from the whole
machine. Several libraries run their own thread pools: Numba (masks, geometry kernels),
PyTorch (FFTs and CPU matchers), OpenCV (classical features) and BLAS/OpenMP (NumPy
linear algebra). Left alone, each
starts one thread per host core, so a 4-CPU container on a 64-core node runs hundreds of
threads that fight over 4 CPUs.

``detect_limits`` finds the worker's share: ``$GEOREG_THREADS`` and ``$GEOREG_MEMORY_MB``
first, then the tightest cgroup limit on the process's own cgroup and its ancestors
(Linux, v2 or v1), then the CPUs this process may run on.

Two ways to apply it, best first:

- Start the worker process with ``thread_env(limits)`` merged into its environment. Every
  pool then starts at its cap, in every thread, with nothing more to call.
- Otherwise call ``apply_limits`` once at worker start, before any PyTorch work, and
  ``limit_this_thread`` in every other thread that runs Numba kernels (Numba's setting is
  per thread).

Memory has two modes, set by ``$GEOREG_MEMORY_MODE``:

- ``budget`` (default on Linux and macOS): callers size tile batches and prefetch queues
  from the figure. On the cluster the pod's memory limit (set in the Helm values) is the
  hard limit, enforced by the kernel, so the worker only has to stay under it.
- ``hard`` (default on Windows): ``apply_limits`` also puts the process in a Windows Job
  Object with that memory limit for the whole worker (child processes included). An
  allocation past it fails, and the task stops with ``MemoryError`` instead of pushing
  the VM into paging. Callers sizing batches must leave headroom under the figure for the
  interpreter and libraries, since in this mode it is also the ceiling. Committed memory is
  counted, not reserved address space, so CUDA and Numba reservations do not trip it.
  Windows has no cgroups, so the figure comes from ``$GEOREG_MEMORY_MB``; without it
  there is nothing to enforce. Hard mode is Windows only: a Linux ``RLIMIT_AS`` would
  count reserved address space and break CUDA and Numba.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

import cv2
import numba
import threadpoolctl
import torch

THREADS_VAR: Final = "GEOREG_THREADS"
MEMORY_VAR: Final = "GEOREG_MEMORY_MB"
MODE_VAR: Final = "GEOREG_MEMORY_MODE"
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
    #: Enforce ``memory_bytes`` as a hard limit instead of a budget (Windows only; ignored
    #: elsewhere, where ``detect_limits`` never sets it).
    hard_memory: bool = False

    def __post_init__(self) -> None:
        if self.threads < 1:
            raise ValueError("threads must be at least 1")
        if self.memory_bytes is not None and self.memory_bytes < 1:
            raise ValueError("memory_bytes must be positive")


# ---------------------------------------------------------------- cgroups


def _read(path: Path) -> str | None:
    """Contents of a cgroup file, or ``None`` where the file does not exist."""
    try:
        return path.read_text(encoding="ascii").strip()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _parse(path: Path, text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(
            f"cannot read the cgroup limit in {path}: {text!r} is not a whole number; "
            f"set ${THREADS_VAR} and ${MEMORY_VAR} to override"
        ) from None


def _read_int(path: Path) -> int | None:
    text = _read(path)
    return None if text is None or text == "max" else _parse(path, text)


def _cpus(quota: int | None, period: int | None) -> int | None:
    """CPUs a quota allows, rounded up (2.5 CPUs need 3 threads to use them)."""
    if quota is None or period is None or quota <= 0:  # v1 writes -1 for no quota
        return None
    return max(1, math.ceil(quota / period))


def _cpu_v2(d: Path) -> int | None:
    path = d / "cpu.max"  # "max <period>" or "<quota> <period>"
    quota, _, period = (_read(path) or "max").partition(" ")
    return None if quota == "max" else _cpus(_parse(path, quota), _parse(path, period))


def _cpu_v1(d: Path) -> int | None:
    return _cpus(_read_int(d / "cpu.cfs_quota_us"), _read_int(d / "cpu.cfs_period_us"))


def _memory_v1(d: Path) -> int | None:
    limit = _read_int(d / "memory.limit_in_bytes")
    return None if limit is None or limit >= _V1_UNLIMITED else limit


def _own_cgroups(proc_cgroup: Path) -> dict[str, str]:
    """Controller name to this process's cgroup path ("" is the v2 unified hierarchy)."""
    paths: dict[str, str] = {}
    for line in (_read(proc_cgroup) or "").splitlines():
        _, controllers, path = line.split(":", 2)
        for name in controllers.split(",") if controllers else [""]:
            paths[name] = path
    return paths


def _chain(mount: Path, own: dict[str, str], controller: str) -> list[Path]:
    """The mount point and, below it, the process's cgroup and each of its ancestors.

    A container with its own cgroup namespace sees its cgroup at the mount point; a
    systemd service or a host-namespace container sees its path below it. Directories that
    are not there are harmless: their files read as absent.
    """
    parts = PurePosixPath(own.get(controller, "/")).parts[1:]
    return [mount.joinpath(*parts[:i]) for i in range(len(parts) + 1)]


def _tightest(values: list[int | None]) -> int | None:
    return min((v for v in values if v is not None), default=None)


def _cgroup_cpus(root: Path, own: dict[str, str]) -> int | None:
    return _tightest(
        [_cpu_v2(d) for d in _chain(root, own, "")]
        + [_cpu_v1(d) for d in _chain(root / "cpu", own, "cpu")]
    )


def _cgroup_memory(root: Path, own: dict[str, str]) -> int | None:
    return _tightest(
        [_read_int(d / "memory.max") for d in _chain(root, own, "")]
        + [_memory_v1(d) for d in _chain(root / "memory", own, "memory")]
    )


# ---------------------------------------------------------------- detection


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


def _hard_memory_mode() -> bool:
    mode = os.environ.get(MODE_VAR) or ("hard" if sys.platform == "win32" else "budget")
    if mode not in {"budget", "hard"}:
        raise ValueError(f"${MODE_VAR} must be 'budget' or 'hard', got {mode!r}")
    if mode == "hard" and sys.platform != "win32":
        raise ValueError(
            f"${MODE_VAR}=hard is enforced on Windows only; on the cluster the pod's memory "
            "limit is the hard limit"
        )
    return mode == "hard"


def detect_limits(cgroup_root: Path = CGROUP_ROOT, proc_cgroup: Path = PROC_CGROUP) -> WorkerLimits:
    """This worker's share of CPUs and memory.

    Order: ``$GEOREG_THREADS`` / ``$GEOREG_MEMORY_MB``, then the tightest cgroup limit on
    the process's own cgroup or its ancestors (Linux), then the CPUs in the affinity mask.
    The cgroups are read only for a value the environment does not set. On Windows and
    macOS there are no cgroups, and the affinity count (or all cores) is used.
    """
    env_threads = os.environ.get(THREADS_VAR)
    env_mem = os.environ.get(MEMORY_VAR)
    own = {} if env_threads and env_mem else _own_cgroups(proc_cgroup)
    if env_threads:
        threads = _positive_int(THREADS_VAR, env_threads)
    else:
        cpus, quota = _affinity_cpus(), _cgroup_cpus(cgroup_root, own)
        threads = cpus if quota is None else min(cpus, quota)
    if env_mem:
        memory: int | None = _positive_int(MEMORY_VAR, env_mem) << 20
    else:
        memory = _cgroup_memory(cgroup_root, own)
    return WorkerLimits(threads, memory, _hard_memory_mode())


# ---------------------------------------------------------------- applying


def thread_env(limits: WorkerLimits) -> dict[str, str]:
    """Variables to add to a child worker's environment so every thread pool starts at its cap.

    Only these variables are returned, not a whole environment: merge them, as in
    ``subprocess.Popen(cmd, env={**os.environ, **thread_env(limits)})``.
    """
    env = dict.fromkeys(POOL_VARS, str(limits.threads))
    env[THREADS_VAR] = str(limits.threads)
    if limits.memory_bytes is not None:
        env[MEMORY_VAR] = str(max(1, limits.memory_bytes >> 20))
    env[MODE_VAR] = "hard" if limits.hard_memory else "budget"
    return env


def limit_this_thread(limits: WorkerLimits) -> None:
    """Cap Numba in the calling thread (its setting is per thread).

    Numba cannot grow past the pool it started with (``NUMBA_NUM_THREADS``), so a larger
    request is clipped to it.
    """
    pool = int(numba.config.NUMBA_NUM_THREADS)  # type: ignore[attr-defined]
    numba.set_num_threads(min(limits.threads, pool))


def apply_limits(limits: WorkerLimits) -> None:
    """Cap this process's thread pools: PyTorch, OpenCV, BLAS, OpenMP, and Numba here.

    Call it once at worker start, before any PyTorch work: PyTorch's inter-op pool can be
    sized only before it starts. Other threads that run Numba kernels call
    ``limit_this_thread``. BLAS and OpenMP libraries loaded after this call start at
    their own default; ``thread_env`` covers those.
    """
    limit_this_thread(limits)
    torch.set_num_threads(limits.threads)
    if torch.get_num_interop_threads() > limits.threads:
        try:
            torch.set_num_interop_threads(limits.threads)
        except RuntimeError as e:
            raise RuntimeError(
                "PyTorch's inter-op pool has already started; call apply_limits at worker "
                "start, before any PyTorch work"
            ) from e
    threadpoolctl.threadpool_limits(limits.threads)  # BLAS and OpenMP loaded so far
    cv2.setNumThreads(limits.threads)  # classical matchers on the CPU route
    if sys.platform == "win32" and limits.hard_memory and limits.memory_bytes is not None:
        _windows_memory_limit(limits.memory_bytes)


if sys.platform == "win32":  # pragma: no cover (run by the Windows CI job)
    import ctypes
    from ctypes import wintypes

    class _BasicLimits(ctypes.Structure):
        _fields_ = (
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        )

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = (
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),  # IO_COUNTERS, unused
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        )

    _EXTENDED_LIMIT_INFORMATION = 9  # JobObjectExtendedLimitInformation
    _LIMIT_JOB_MEMORY = 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY

    def _windows_memory_limit(nbytes: int) -> None:
        """Put this process in a new Job Object that caps the committed memory of the
        worker: this process and any child it starts (children inherit the job)."""
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        k32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        job = k32.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = _LIMIT_JOB_MEMORY
        info.JobMemoryLimit = nbytes
        size = ctypes.sizeof(info)
        if not k32.SetInformationJobObject(
            job, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), size
        ) or not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
            error = ctypes.WinError(ctypes.get_last_error())
            k32.CloseHandle(job)
            raise OSError(
                f"cannot set the hard memory limit ({error}); the worker may already be in "
                f"a job that does not allow nesting. Set ${MODE_VAR}=budget to run without it"
            ) from error
        # The job handle stays open for the life of the process, which keeps the limit.
