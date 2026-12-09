"""Human-readable output: a Markdown table for PR comments and the terminal."""

from __future__ import annotations

from georeg.bench.baseline import Comparison, RunRecord, Verdict

_ICON = {
    Verdict.REGRESSION: "❌ slower",
    Verdict.FASTER: "✅ faster",
    Verdict.SAME: "same",
    Verdict.NEW: "new",
    Verdict.CHANGED: "size changed",
}


def _fmt_time(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.3f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3f} ms"
    return f"{seconds * 1e6:.1f} µs"


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "n/a"
    return f"{n / 2**20:,.0f} MiB"


def results_table(run: RunRecord) -> str:
    m = run.machine
    lines = [
        f"**Machine** `{run.key}` · torch {m.get('torch')} · "
        f"{'quick' if run.quick else 'full'} run · commit `{(run.git_sha or 'unknown')[:10]}`",
        "",
        "| Benchmark | Median | p10 to p90 | Throughput | Peak device mem | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in run.results:
        s = r.summary
        lines.append(
            f"| `{r.name}` | {_fmt_time(s.median)} | {_fmt_time(s.p10)} to {_fmt_time(s.p90)} "
            f"| {r.throughput:,.2f} {r.unit}/s | {_fmt_bytes(r.peak_device_bytes)} | {s.n} |"
        )
    return "\n".join(lines)


def comparison_table(comps: list[Comparison], threshold: float) -> str:
    lines = [
        f"Gate: a benchmark fails if its median is more than {threshold:.0%} slower than "
        "the best recorded on this machine.",
        "",
        "| Benchmark | Baseline | Now | Change | Result |",
        "|---|---:|---:|---:|---|",
    ]
    for c in comps:
        base = _fmt_time(c.base_median) if c.base_median is not None else "none"
        ratio = c.ratio
        change = f"{(ratio - 1) * 100:+.1f}%" if ratio is not None else ""
        lines.append(
            f"| `{c.name}` | {base} | {_fmt_time(c.new_median)} | {change} | {_ICON[c.verdict]} |"
        )
    return "\n".join(lines)
