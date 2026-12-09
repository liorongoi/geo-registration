"""Baselines per machine, the 10% regression gate, and the best-result ratchet.

A baseline file holds, for one machine key, the best median time ever recorded for
each benchmark. ``compare`` flags any benchmark whose new median is more than
``threshold`` slower. ``ratchet`` lowers the baseline whenever a run is faster, so the
best performance reached is always the bar.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from georeg.bench.harness import BenchResult

SCHEMA = 1
DEFAULT_THRESHOLD = 0.10
#: A run this much faster than the baseline is reported as an improvement.
IMPROVEMENT_MARGIN = 0.03


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One run of the suite on one machine."""

    machine: dict[str, Any]
    git_sha: str | None
    started_at: str
    quick: bool
    results: list[BenchResult]

    @property
    def key(self) -> str:
        return str(self.machine["key"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "machine": self.machine,
            "git_sha": self.git_sha,
            "started_at": self.started_at,
            "quick": self.quick,
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunRecord:
        if d.get("schema") != SCHEMA:
            raise ValueError(f"unsupported results schema {d.get('schema')!r}")
        return cls(
            machine=d["machine"],
            git_sha=d.get("git_sha"),
            started_at=d["started_at"],
            quick=bool(d["quick"]),
            results=[BenchResult.from_dict(r) for r in d["results"]],
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> RunRecord:
        return cls.from_dict(json.loads(path.read_text()))


@dataclass(frozen=True, slots=True)
class BaselineEntry:
    median: float
    unit: str
    items_per_call: float
    params: dict[str, Any]
    git_sha: str | None
    recorded_at: str


@dataclass(slots=True)
class Baseline:
    machine: dict[str, Any]
    entries: dict[str, BaselineEntry]

    @staticmethod
    def path_for(directory: Path, key: str) -> Path:
        return directory / f"{key}.json"

    @classmethod
    def load(cls, directory: Path, key: str) -> Baseline | None:
        path = cls.path_for(directory, key)
        if not path.exists():
            return None
        d = json.loads(path.read_text())
        entries = {name: BaselineEntry(**e) for name, e in d["benchmarks"].items()}
        return cls(machine=d["machine"], entries=entries)

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = self.path_for(directory, str(self.machine["key"]))
        body = {
            "schema": SCHEMA,
            "machine": self.machine,
            "benchmarks": {
                name: {
                    "median": e.median,
                    "unit": e.unit,
                    "items_per_call": e.items_per_call,
                    "params": e.params,
                    "git_sha": e.git_sha,
                    "recorded_at": e.recorded_at,
                }
                for name, e in sorted(self.entries.items())
            },
        }
        path.write_text(json.dumps(body, indent=2) + "\n")
        return path


class Verdict(StrEnum):
    REGRESSION = "regression"
    FASTER = "faster"
    SAME = "same"
    NEW = "new"
    #: The problem size changed, so the times cannot be compared.
    CHANGED = "changed"


@dataclass(frozen=True, slots=True)
class Comparison:
    name: str
    verdict: Verdict
    new_median: float
    base_median: float | None
    unit: str
    throughput: float

    @property
    def ratio(self) -> float | None:
        if self.base_median is None or self.base_median <= 0:
            return None
        return self.new_median / self.base_median


def _same_problem(result: BenchResult, entry: BaselineEntry) -> bool:
    return (
        result.params == entry.params
        and result.unit == entry.unit
        and math.isclose(result.items_per_call, entry.items_per_call, rel_tol=1e-9)
    )


def compare(
    run: RunRecord, baseline: Baseline | None, threshold: float = DEFAULT_THRESHOLD
) -> list[Comparison]:
    if run.quick:
        raise ValueError("quick runs use reduced problem sizes and cannot be compared")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    out: list[Comparison] = []
    for r in run.results:
        entry = baseline.entries.get(r.name) if baseline else None
        new = r.summary.median
        if entry is None:
            verdict, base = Verdict.NEW, None
        elif not _same_problem(r, entry):
            verdict, base = Verdict.CHANGED, entry.median
        elif new > entry.median * (1 + threshold):
            verdict, base = Verdict.REGRESSION, entry.median
        elif new < entry.median * (1 - IMPROVEMENT_MARGIN):
            verdict, base = Verdict.FASTER, entry.median
        else:
            verdict, base = Verdict.SAME, entry.median
        out.append(Comparison(r.name, verdict, new, base, r.unit, r.throughput))
    return out


def ratchet(run: RunRecord, baseline: Baseline | None, *, force: bool = False) -> Baseline:
    """Return the baseline updated with ``run``: each benchmark keeps its best median.

    A benchmark whose problem size changed is replaced. With ``force``, every benchmark
    takes the new value even if slower; use it only when a slowdown was approved.
    """
    if run.quick:
        raise ValueError("quick runs cannot update a baseline")
    if baseline is not None and baseline.machine.get("key") != run.key:
        raise ValueError("baseline belongs to a different machine")
    now = datetime.now(UTC).isoformat(timespec="seconds")
    entries = dict(baseline.entries) if baseline else {}
    for r in run.results:
        old = entries.get(r.name)
        better = old is None or not _same_problem(r, old) or r.summary.median < old.median
        if better or force:
            entries[r.name] = BaselineEntry(
                median=r.summary.median,
                unit=r.unit,
                items_per_call=r.items_per_call,
                params=r.params,
                git_sha=run.git_sha,
                recorded_at=now,
            )
    return Baseline(machine=run.machine, entries=entries)
