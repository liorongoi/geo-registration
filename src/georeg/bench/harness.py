"""Runs benchmarks with warm-up, device synchronization and adaptive repetition."""

from __future__ import annotations

import gc
import sys
import time
from dataclasses import dataclass
from typing import Any

from georeg.bench.registry import BenchContext, Benchmark
from georeg.bench.stats import Summary, summarize
from georeg.compute import peak_memory_bytes, reset_peak_memory, synchronize


@dataclass(frozen=True, slots=True)
class RunConfig:
    warmup: int = 3
    min_reps: int = 10
    max_reps: int = 1000
    #: Keep repeating until this much timed wall time has passed (seconds).
    min_time: float = 1.0


QUICK_CONFIG = RunConfig(warmup=1, min_reps=3, max_reps=20, min_time=0.05)


@dataclass(frozen=True, slots=True)
class BenchResult:
    name: str
    unit: str
    items_per_call: float
    params: dict[str, Any]
    summary: Summary
    peak_device_bytes: int | None
    peak_rss_bytes: int | None

    @property
    def throughput(self) -> float:
        """Items per second at the median time."""
        return self.items_per_call / self.summary.median if self.summary.median > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit": self.unit,
            "items_per_call": self.items_per_call,
            "params": self.params,
            "summary": self.summary.to_dict(),
            "throughput_per_s": self.throughput,
            "peak_device_bytes": self.peak_device_bytes,
            "peak_rss_bytes": self.peak_rss_bytes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BenchResult:
        return cls(
            name=d["name"],
            unit=d["unit"],
            items_per_call=d["items_per_call"],
            params=d.get("params", {}),
            summary=Summary.from_dict(d["summary"]),
            peak_device_bytes=d.get("peak_device_bytes"),
            peak_rss_bytes=d.get("peak_rss_bytes"),
        )


def _peak_rss_bytes() -> int | None:
    """Peak resident memory of this process (whole process, not just the benchmark)."""
    if sys.platform == "win32":  # pragma: no cover - no getrusage on Windows
        return None
    import resource  # noqa: PLC0415 - POSIX only

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    return int(rss) if sys.platform == "darwin" else int(rss) * 1024


def run_one(bench: Benchmark, ctx: BenchContext, cfg: RunConfig) -> BenchResult:
    """Time one benchmark. Each timed call is followed by a device sync."""
    dev = ctx.device
    work = bench.setup(ctx)
    try:
        for _ in range(cfg.warmup):
            work.run()
        synchronize(dev)
        gc.collect()
        reset_peak_memory(dev)

        samples: list[float] = []
        clock = time.perf_counter
        gc_was_enabled = gc.isenabled()
        gc.disable()  # a collection inside a timed call is noise, not the code's cost
        try:
            start_all = clock()
            while len(samples) < cfg.max_reps:
                t0 = clock()
                work.run()
                synchronize(dev)
                samples.append(clock() - t0)
                if len(samples) >= cfg.min_reps and clock() - start_all >= cfg.min_time:
                    break
        finally:
            if gc_was_enabled:
                gc.enable()
        return BenchResult(
            name=bench.name,
            unit=work.unit,
            items_per_call=work.items,
            params=dict(work.params),
            summary=summarize(samples),
            peak_device_bytes=peak_memory_bytes(dev),
            peak_rss_bytes=_peak_rss_bytes(),
        )
    finally:
        work.close()
