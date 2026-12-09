"""Benchmark definitions and the global registry."""

from __future__ import annotations

import fnmatch
from collections.abc import Callable
from dataclasses import dataclass, field

from georeg.compute import ComputeDevice


@dataclass(frozen=True, slots=True)
class BenchContext:
    device: ComputeDevice
    #: Smaller problem sizes for a fast smoke run (CI on shared runners). Quick results
    #: are never compared with baselines.
    quick: bool = False


@dataclass(slots=True)
class Workload:
    """What a benchmark's setup returns: the timed call and how much work it does."""

    run: Callable[[], object]
    #: Work items per call (tiles, TFLOP, ...), used to report throughput.
    items: float
    unit: str
    close: Callable[[], None] = field(default=lambda: None)
    #: Problem size, recorded with the result so a changed size is not mistaken for a
    #: speed change.
    params: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Benchmark:
    name: str
    setup: Callable[[BenchContext], Workload]
    description: str
    requires_gpu: bool = False


_REGISTRY: dict[str, Benchmark] = {}


def register(
    name: str, description: str, *, requires_gpu: bool = False
) -> Callable[[Callable[[BenchContext], Workload]], Callable[[BenchContext], Workload]]:
    """Decorator that registers a setup function as a benchmark."""

    def deco(fn: Callable[[BenchContext], Workload]) -> Callable[[BenchContext], Workload]:
        if name in _REGISTRY:
            raise ValueError(f"benchmark {name!r} registered twice")
        _REGISTRY[name] = Benchmark(name, fn, description, requires_gpu)
        return fn

    return deco


def load_suites() -> None:
    """Import every suite module so its benchmarks register themselves."""
    import georeg.bench.suites.canary  # noqa: PLC0415
    import georeg.bench.suites.geometry  # noqa: F401, PLC0415


def select(patterns: list[str] | None = None) -> list[Benchmark]:
    load_suites()
    benches = sorted(_REGISTRY.values(), key=lambda b: b.name)
    if not patterns:
        return benches
    return [b for b in benches if any(fnmatch.fnmatchcase(b.name, p) for p in patterns)]
