"""Robust summary statistics for timing samples."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Summary:
    """Timing summary in seconds. The median is the figure that gates merges."""

    n: int
    median: float
    mean: float
    stdev: float
    min: float
    max: float
    p10: float
    p90: float

    @property
    def iqr_ratio(self) -> float:
        """Spread (p90 - p10) relative to the median: a noise indicator."""
        return (self.p90 - self.p10) / self.median if self.median > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Summary:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def summarize(samples: list[float]) -> Summary:
    if not samples:
        raise ValueError("no samples")
    ordered = sorted(samples)
    n = len(ordered)
    if n >= 2:
        deciles = statistics.quantiles(ordered, n=10, method="inclusive")
        p10, p90 = deciles[0], deciles[-1]
    else:
        p10 = p90 = ordered[0]
    return Summary(
        n=n,
        median=statistics.median(ordered),
        mean=statistics.fmean(ordered),
        stdev=statistics.stdev(ordered) if n >= 2 else 0.0,
        min=ordered[0],
        max=ordered[-1],
        p10=p10,
        p90=p90,
    )
