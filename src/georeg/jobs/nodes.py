"""What each worker machine has and how it is doing (SRS NFR-REL-002, NFR-EFF-009; plan,
Phase 5).

Every worker machine sends a :class:`NodeReport` every :data:`REPORT_S` seconds: what it
is (version, CPU and GPU, threads, RAM budget), its health (RAM and GPU memory in use,
free disk on each storage root), what each of its workers is doing, and how long each
kind of task has taken it (:class:`Speeds`). The coordinator keeps the latest report of
each machine (:class:`NodeStore`) and shows them to administrators; a machine not heard
from for :data:`OFFLINE_S` seconds is shown as off line. The scheduler sizes work by the
measured speeds in a later step (Phase 5, tiled matching).

A machine on the coordinator's database sends its report straight to the store; one on
another machine sends it through the queue's gRPC service (:mod:`georeg.jobs.remote`),
which holds it to the token's machine.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import json
import logging
import math
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Final, Protocol

import georeg
from georeg.jobs.storage import StorageRoots

if TYPE_CHECKING:
    import pg8000.native

    from georeg.jobs.worker import Worker

log = logging.getLogger(__name__)

#: How often a machine reports, in seconds.
REPORT_S: Final = 15.0
#: A machine not heard from for this long is off line.
OFFLINE_S: Final = 3 * REPORT_S
#: The weight of the newest task in a measured speed (an exponential moving average).
SPEED_WEIGHT: Final = 0.3
#: Bounds on a report, so that one machine cannot flood the store.
MAX_WORKERS: Final = 64
MAX_KINDS: Final = 32
MAX_ROOTS: Final = 64
#: A machine's name (its host name or ``georeg worker --name``), and a task kind's.
MACHINE = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
_MACHINE = re.compile(MACHINE)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}")
#: The longest text a worker's state carries (a long image path keeps its end).
MAX_TEXT: Final = 300
_MB: Final = 2**20
#: A worker holds back new claims while less than this share of its machine's RAM (or of
#: its own budget) is free, or more than this share of its GPU's memory is in use (see
#: :class:`Headroom`). Defaults to confirm with Lior, not measured on the site's machines.
RAM_FREE: Final = 0.10
GPU_USED: Final = 0.90


def _number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _whole(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2**53


@dataclass(frozen=True, slots=True)
class WorkerState:
    """One worker of a machine: idle (no ``task_kind``), or running a task since
    ``since`` (seconds ago, by the machine's clock, so clocks need not agree)."""

    name: str
    resource: str
    task_kind: str = ""
    job_id: str = ""
    image: str = ""
    running_s: float = 0.0

    def __post_init__(self) -> None:
        texts = (self.name, self.resource, self.task_kind, self.job_id, self.image)
        if not all(isinstance(t, str) and len(t) <= MAX_TEXT for t in texts):
            raise ValueError("a worker's names are short texts")
        if not _number(self.running_s) or not 0 <= self.running_s < 1e9:
            raise ValueError("a worker's running time is a number of seconds")


@dataclass(frozen=True, slots=True)
class NodeReport:
    """A machine's latest report. Sizes are in MiB; None where the machine cannot tell."""

    machine: str
    version: str
    cpu: str
    threads: int
    gpu: str = ""  # the GPU's name; "" for none
    gpu_total_mb: int | None = None
    gpu_used_mb: int | None = None
    ram_total_mb: int | None = None
    ram_available_mb: int | None = None
    ram_budget_mb: int | None = None  # the workers' budget (GEOREG_MEMORY_MB or the cgroup)
    disk_free_mb: Mapping[str, int] = field(default_factory=dict)  # by storage root
    workers: tuple[WorkerState, ...] = ()
    #: Seconds per task, by task kind: the moving average of this machine's finished tasks.
    seconds_per_task: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.machine, str) or not _MACHINE.fullmatch(self.machine):
            raise ValueError(f"not a machine name: {self.machine!r}")
        if not all(isinstance(t, str) and len(t) <= n
                   for t, n in ((self.version, 64), (self.cpu, 200), (self.gpu, 200))):  # fmt: skip
            raise ValueError("a report's version, CPU and GPU names are short texts")
        if not _whole(self.threads):
            raise ValueError("a report's threads are a whole number")
        for n in ("gpu_total_mb", "gpu_used_mb", "ram_total_mb", "ram_available_mb",
                  "ram_budget_mb"):  # fmt: skip
            v = getattr(self, n)
            if v is not None and not _whole(v):
                raise ValueError(f"a report's {n} is a whole number of MiB")
        if len(self.workers) > MAX_WORKERS or len(self.seconds_per_task) > MAX_KINDS:
            raise ValueError("a report names too many workers or task kinds")
        if len(self.disk_free_mb) > MAX_ROOTS:
            raise ValueError("a report names too many storage roots")
        for k, s in self.seconds_per_task.items():
            if not _NAME.fullmatch(k) or not _number(s) or not 0 <= s < 1e7:
                raise ValueError(f"a report's speed for {k!r} is not a number of seconds")
        for k, mb in self.disk_free_mb.items():
            if not _NAME.fullmatch(k) or not _whole(mb):
                raise ValueError(f"a report's free disk on {k!r} is not a whole number of MiB")

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> NodeReport:
        """A report from its JSON form; ValueError for anything else."""
        try:
            workers = tuple(WorkerState(**w) for w in d.get("workers", ()))
            disk = {str(k): int(v) for k, v in dict(d.get("disk_free_mb", {})).items()}
            speeds = {str(k): float(v) for k, v in dict(d.get("seconds_per_task", {})).items()}
            return cls(**{**d, "workers": workers, "disk_free_mb": disk,
                          "seconds_per_task": speeds})  # fmt: skip
        except (TypeError, AttributeError, OverflowError) as exc:
            raise ValueError(f"not a node report: {exc}") from None


@dataclass(frozen=True, slots=True)
class Node:
    """A machine as the coordinator knows it: its latest report and when it came (the
    coordinator's clock)."""

    report: NodeReport
    seen_at: float

    def online(self, now: float) -> bool:
        """Whether the machine reported lately (within :data:`OFFLINE_S`)."""
        return now - self.seen_at < OFFLINE_S

    def view(self, now: float) -> dict[str, Any]:
        """What the admin API shows."""
        age = max(now - self.seen_at, 0.0)
        return {**self.report.to_json(), "seen_at": self.seen_at, "seen_s_ago": round(age, 1),
                "online": self.online(now)}  # fmt: skip


class NodeStore(Protocol):
    def report(self, report: NodeReport) -> None:
        """Keep ``report`` as its machine's latest, seen now by the coordinator's clock."""
        ...

    def nodes(self) -> list[Node]:
        """Every machine, by name."""
        ...

    def forget(self, machine: str) -> bool:
        """Drop a machine taken out of the fleet (it comes back if it reports again)."""
        ...


class MemoryNodeStore:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._nodes: dict[str, Node] = {}
        self._clock = clock
        self._lock = threading.Lock()

    def report(self, report: NodeReport) -> None:
        with self._lock:
            self._nodes[report.machine] = Node(report, self._clock())

    def nodes(self) -> list[Node]:
        with self._lock:
            return sorted(self._nodes.values(), key=lambda n: n.report.machine)

    def forget(self, machine: str) -> bool:
        with self._lock:
            return self._nodes.pop(machine, None) is not None


_TABLE: Final = (
    "CREATE TABLE IF NOT EXISTS {t} (machine text PRIMARY KEY, seen_at double precision "
    "NOT NULL, body jsonb NOT NULL)"
)


class PostgresNodeStore:
    """The store in the queue's database: ``<schema>.nodes``, one row per machine."""

    def __init__(self, connect: Callable[[], pg8000.native.Connection], schema: str) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._t = PgTable(connect, schema, "nodes", (_TABLE,))

    def report(self, report: NodeReport) -> None:
        # The database's clock: the same for every coordinator.
        self._t.run("INSERT INTO {t} (machine, seen_at, body) VALUES (:m, "
                    "extract(epoch FROM clock_timestamp()), CAST(:b AS jsonb)) "
                    "ON CONFLICT (machine) DO UPDATE SET seen_at = EXCLUDED.seen_at, "
                    "body = EXCLUDED.body", m=report.machine,
                    b=json.dumps(report.to_json()))  # fmt: skip

    def nodes(self) -> list[Node]:
        rows = self._t.run("SELECT body, seen_at FROM {t} ORDER BY machine", read=True)
        found = []
        for body, seen in rows:
            try:
                found.append(Node(NodeReport.from_json(body), float(seen)))
            except ValueError:  # written by another version: shown once it reports again
                log.warning("a node report that cannot be read is passed over")
        return found

    def forget(self, machine: str) -> bool:
        return bool(self._t.run("DELETE FROM {t} WHERE machine = :m RETURNING machine",
                                m=machine))  # fmt: skip

    def close(self) -> None:
        self._t.close()


# ------------------------------------------------------------------ the machine's side


class Speeds:
    """How long each kind of task takes this machine: an exponential moving average of
    the finished tasks' times, so a slow or fast run moves it a little, not all the way."""

    def __init__(self) -> None:
        self._s: dict[str, float] = {}
        self._lock = threading.Lock()

    def add(self, kind: str, seconds: float) -> None:
        if seconds < 0 or not _NAME.fullmatch(kind):
            return
        with self._lock:
            if kind not in self._s and len(self._s) >= MAX_KINDS:
                return
            old = self._s.get(kind)
            self._s[kind] = seconds if old is None else old + SPEED_WEIGHT * (seconds - old)

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return {k: round(v, 3) for k, v in self._s.items()}


def ram_mb() -> tuple[int | None, int | None]:
    """The machine's RAM and how much of it is available, in MiB (None: cannot tell)."""
    if sys.platform == "win32":
        return _windows_ram()
    total = available = None
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            info = {k: v for k, _, v in (line.partition(":") for line in f)}
        total = int(info["MemTotal"].split()[0]) // 1024
        available = int(info["MemAvailable"].split()[0]) // 1024
    except (OSError, KeyError, ValueError, IndexError):
        with contextlib.suppress(OSError, ValueError, AttributeError):  # macOS: no available
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // _MB
    return total, available


def _windows_ram() -> tuple[int | None, int | None]:  # pragma: no cover (Windows)
    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]  # fmt: skip

    status = _Status()
    status.dwLength = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return None, None
    return status.ullTotalPhys // _MB, status.ullAvailPhys // _MB


def gpu_mb() -> tuple[str, int | None, int | None]:
    """The GPU's name, its memory and the memory in use, in MiB, once this process uses
    the GPU (never starting CUDA itself, which would take GPU memory); ("", None, None)
    without one."""
    torch = sys.modules.get("torch")
    if torch is None:
        return "", None, None
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            return str(torch.cuda.get_device_name()), total // _MB, (total - free) // _MB
        if torch.backends.mps.is_available():
            total = int(torch.mps.recommended_max_memory())
            used = int(torch.mps.driver_allocated_memory())
            return "Apple GPU (MPS)", total // _MB, used // _MB
    except Exception:  # a broken driver must not stop the report
        log.warning("GPU memory cannot be read", exc_info=True)
    return "", None, None


def rss_mb(pid: int | str = "self") -> int | None:
    """Process ``pid``'s resident memory (this process's by default), in MiB (None:
    cannot tell, as on Windows and macOS, where the budget is enforced or not set, or
    the process is gone)."""
    try:
        with open(f"/proc/{pid}/statm", encoding="ascii") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") // _MB
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def trim() -> None:
    """Give the C allocator's free memory back to the system (glibc), so that the resident
    size counts memory in use, not memory kept after a task; nothing elsewhere."""
    if (libc := _libc()) is not None:
        libc.malloc_trim(0)


@functools.cache
def _libc() -> Any:
    try:
        libc = ctypes.CDLL("libc.so.6")
        return libc if hasattr(libc, "malloc_trim") else None
    except OSError:
        return None


def device_used_mb(index: int) -> tuple[int, int] | None:
    """CUDA device ``index``'s memory and the memory in use there, in MiB, not counting
    blocks this process's allocator keeps cached but free (they are reused before any new
    memory is taken); None before this process uses that GPU, so that asking creates no
    CUDA context there."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return None
        reserved = torch.cuda.memory_reserved(index)
        if reserved == 0:  # not used here yet
            return None
        free, total = torch.cuda.mem_get_info(index)
        cached = reserved - torch.cuda.memory_allocated(index)
    except Exception:  # a broken driver must not stop the worker
        log.warning("GPU memory cannot be read", exc_info=True)
        return None
    return total // _MB, max(total - free - cached, 0) // _MB


class Headroom:
    """Whether a worker may take another task now (NFR-EFF-002, NFR-EFF-006; plan, Phase
    5): not while its machine has less than ``ram_free`` of its RAM available, this
    process more than ``1 - ram_free`` of its memory budget in use, or its GPU more than
    ``gpu_used`` of its memory in use; and never held while ``busy`` says nothing in this
    process is running, since then holding back frees nothing (the memory is someone
    else's, or kept by the allocator) and the worker would wait for ever.

    Calling it gives the reason to hold back, or "" to go ahead."""

    def __init__(
        self,
        busy: Callable[[], bool],
        *,
        budget_mb: int | None = None,
        device: int | None = None,
        ram_free: float = RAM_FREE,
        gpu_used: float = GPU_USED,
        ram: Callable[[], tuple[int | None, int | None]] = ram_mb,
        rss: Callable[[], int | None] = rss_mb,
        gpu: Callable[[int], tuple[int, int] | None] = device_used_mb,
        trim: Callable[[], None] = trim,
    ) -> None:
        if not (0 < ram_free < 1 and 0 < gpu_used < 1):
            raise ValueError("the RAM and GPU shares are between 0 and 1")
        self._busy, self._budget, self._device = busy, budget_mb, device
        self._ram_free, self._gpu_used = ram_free, gpu_used
        self._ram, self._rss, self._gpu, self._trim = ram, rss, gpu, trim
        self._trimmed = False

    def __call__(self) -> str:
        if not self._busy():
            return ""
        total, available = self._ram()
        if total and available is not None and available < self._ram_free * total:
            return f"the machine has {available} MiB of {total} MiB RAM available"
        if self._budget and (used := self._over_budget(self._budget)) is not None:
            return f"this worker uses {used} MiB of its {self._budget} MiB budget"
        if self._device is not None and (g := self._gpu(self._device)) is not None:
            total, used = g
            if used > self._gpu_used * total:
                return f"GPU {self._device} has {used} MiB of {total} MiB in use"
        return ""

    def _over_budget(self, budget: int) -> int | None:
        """The process's resident size if over its share of ``budget``; None if under.
        The first time over, the C allocator gives back what it kept from earlier tasks
        before the size counts (once a hold: trimming walks the whole heap)."""
        limit = (1 - self._ram_free) * budget
        used = self._rss()
        if used is None or used <= limit:
            self._trimmed = False
            return None
        if not self._trimmed:
            self._trimmed = True
            self._trim()
            used = self._rss()
        return None if used is None or used <= limit else used


def disk_free_mb(roots: StorageRoots) -> dict[str, int]:
    """Free space on each storage root, in MiB; a root that cannot be read is left out."""
    free = {}
    for name in roots.names[:MAX_ROOTS]:
        try:
            free[name] = shutil.disk_usage(roots.folder(name)).free // _MB
        except OSError:
            continue
    return free


def gather(
    machine: str,
    roots: StorageRoots,
    workers: Iterable[Worker],
    speeds: Speeds,
) -> NodeReport:
    """This machine's report now."""
    cpu, threads, budget = _fixed()
    gpu, gpu_total, gpu_used = gpu_mb()
    total, available = ram_mb()
    return NodeReport(machine, georeg.__version__, cpu, threads, gpu[:200], gpu_total, gpu_used,
                      total, available, budget, disk_free_mb(roots),
                      tuple(w.state() for w in workers), speeds.snapshot())  # fmt: skip


@functools.cache
def _fixed() -> tuple[str, int, int | None]:
    """What does not change while the process runs: the CPU, the worker's threads and its
    RAM budget (MiB), read once (the CPU's name takes a subprocess on a Mac)."""
    from georeg.compute.device import cpu_model  # noqa: PLC0415 (loads torch)
    from georeg.compute.limits import detect_limits  # noqa: PLC0415

    limits = detect_limits()
    budget = None if limits.memory_bytes is None else limits.memory_bytes // _MB
    return cpu_model()[:200], limits.threads, budget


def budget_mb() -> int | None:
    """The workers' RAM budget in MiB (``GEOREG_MEMORY_MB`` or the cgroup); None for none."""
    return _fixed()[2]


class Reporter:
    """Sends this machine's report every ``every_s`` seconds, from a daemon thread, until
    ``stop`` is set. A report that cannot be sent is logged and the next one tried."""

    def __init__(
        self,
        make: Callable[[], NodeReport],
        send: Callable[[NodeReport], None],
        every_s: float = REPORT_S,
    ) -> None:
        self._make, self._send, self._every = make, send, every_s
        self._failing = False

    def once(self) -> None:
        try:
            self._send(self._make())
        except Exception as exc:
            # The first failure in a row with its traceback, the rest in a line each: an
            # older coordinator, say, refuses every report.
            log.warning("node report not sent: %s: %s", type(exc).__name__, exc,
                        exc_info=not self._failing)  # fmt: skip
            self._failing = True
        else:
            self._failing = False

    def start(self, stop: threading.Event) -> threading.Thread:
        def run() -> None:
            while not stop.is_set():
                self.once()
                stop.wait(self._every)

        t = threading.Thread(target=run, name="node-report", daemon=True)
        t.start()
        return t


__all__ = ["GPU_USED", "MACHINE", "MAX_TEXT", "OFFLINE_S", "RAM_FREE", "REPORT_S", "Headroom",
           "MemoryNodeStore", "Node", "NodeReport", "NodeStore", "PostgresNodeStore", "Reporter",
           "Speeds", "WorkerState", "budget_mb", "device_used_mb", "disk_free_mb", "gather",
           "gpu_mb", "ram_mb", "rss_mb"]  # fmt: skip
