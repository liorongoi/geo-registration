"""``georeg-bench``: run benchmarks, compare with the baseline, ratchet the baseline.

Typical use on a benchmark machine (the Mac now, the L40S later)::

    georeg-bench check                 # run, compare, retry suspects; exit 1 on regression
    georeg-bench check --update        # same, then save any new best times as the baseline

On shared CI runners, timings are too noisy to gate on, so CI runs ``run --quick``,
which only proves that every benchmark still works.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from georeg.bench.baseline import (
    DEFAULT_THRESHOLD,
    Baseline,
    Comparison,
    RunRecord,
    compare,
    ratchet,
    regressions,
)
from georeg.bench.env import git_sha, machine_info
from georeg.bench.harness import QUICK_CONFIG, BenchResult, RunConfig, run_one
from georeg.bench.registry import BenchContext, Benchmark, select
from georeg.bench.report import comparison_table, results_table
from georeg.compute import ComputeDevice, select_device
from georeg.compute.limits import THREADS_VAR, apply_limits, detect_limits

DEFAULT_BASELINES = Path("benchmarks/baselines")
DEFAULT_OUT = Path("bench-results/latest.json")


def _run(
    benches: list[Benchmark], device: ComputeDevice, *, quick: bool, cfg: RunConfig
) -> RunRecord:
    ctx = BenchContext(device=device, quick=quick)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    results: list[BenchResult] = []
    for b in benches:
        if b.requires_gpu and not device.is_gpu:
            print(f"skip  {b.name} (needs a GPU)", file=sys.stderr)
            continue
        if (why := b.missing()) is not None:
            print(f"skip  {b.name} (needs {why})", file=sys.stderr)
            continue
        print(f"run   {b.name}", file=sys.stderr, flush=True)
        results.append(run_one(b, ctx, cfg))
    return RunRecord(
        machine=machine_info(device).to_dict(),
        git_sha=git_sha(),
        started_at=started,
        quick=quick,
        results=results,
    )


def _config(args: argparse.Namespace) -> RunConfig:
    if args.quick:
        return QUICK_CONFIG
    return RunConfig(min_time=args.min_time)


def _retry_regressions(
    run: RunRecord,
    comps: list[Comparison],
    baseline: Baseline | None,
    *,
    device: ComputeDevice,
    cfg: RunConfig,
    threshold: float,
    retries: int,
) -> tuple[RunRecord, list[Comparison]]:
    """Re-run suspected regressions and keep each benchmark's faster run.

    A one-off stall (thermal throttling, a background task) should not fail the gate; a
    real slowdown is slow every time.
    """
    for _ in range(retries):
        suspects = set(regressions(comps))
        if not suspects:
            break
        print(f"retry {', '.join(sorted(suspects))}", file=sys.stderr)
        again = _run(select(sorted(suspects)), device, quick=False, cfg=cfg)
        fresh = {r.name: r for r in again.results}
        merged = [
            fresh[r.name]
            if r.name in fresh and fresh[r.name].summary.median < r.summary.median
            else r
            for r in run.results
        ]
        run = RunRecord(run.machine, run.git_sha, run.started_at, run.quick, merged)
        comps = compare(run, baseline, threshold)
    return run, comps


def cmd_list(_: argparse.Namespace) -> int:
    for b in select():
        gpu = " [gpu]" if b.requires_gpu else ""
        print(f"{b.name:28s}{gpu}  {b.description}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    device = select_device(args.device)
    run = _run(select(args.filter), device, quick=args.quick, cfg=_config(args))
    run.save(args.out)
    print(results_table(run))
    print(f"\nsaved {args.out}", file=sys.stderr)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    run = RunRecord.load(args.results)
    baseline = Baseline.load(args.baselines, run.key)
    comps = compare(run, baseline, args.threshold)
    print(comparison_table(comps, args.threshold))
    return 1 if regressions(comps) else 0


def cmd_check(args: argparse.Namespace) -> int:
    device = select_device(args.device)
    cfg = _config(args)
    benches = select(args.filter)
    run = _run(benches, device, quick=False, cfg=cfg)
    baseline = Baseline.load(args.baselines, run.key)
    # A benchmark in the baseline that cannot run here (an optional extra or weights
    # missing) would pass the gate unmeasured: that fails it.
    known = baseline.entries if baseline else {}
    unmeasured = [b.name for b in benches if b.name in known and b.missing() is not None]
    comps = compare(run, baseline, args.threshold)
    run, comps = _retry_regressions(
        run,
        comps,
        baseline,
        device=device,
        cfg=cfg,
        threshold=args.threshold,
        retries=args.retries,
    )
    run.save(args.out)
    print(results_table(run))
    print()
    print(comparison_table(comps, args.threshold))
    for name in unmeasured:
        print(f"FAIL  {name} is in the baseline but could not run here", file=sys.stderr)
    failed = bool(regressions(comps)) or bool(unmeasured)
    if args.update and not failed:
        path = ratchet(run, baseline).save(args.baselines)
        print(f"\nbaseline updated: {path}", file=sys.stderr)
    return 1 if failed else 0


def cmd_update_baseline(args: argparse.Namespace) -> int:
    run = RunRecord.load(args.results)
    baseline = Baseline.load(args.baselines, run.key)
    if not args.force and regressions(compare(run, baseline, args.threshold)):
        print(
            "refusing to update: the run has regressions. Pass --force only for a "
            "slowdown that was approved.",
            file=sys.stderr,
        )
        return 1
    path = ratchet(run, baseline, force=args.force).save(args.baselines)
    print(f"baseline updated: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="georeg-bench", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--device", help="auto (default), cuda, cuda:N, mps or cpu")
        sp.add_argument("--filter", nargs="*", help="glob patterns of benchmark names")
        sp.add_argument("--min-time", type=float, default=1.0, help="seconds per benchmark")
        sp.add_argument("--out", type=Path, default=DEFAULT_OUT)

    def gate(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
        sp.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)

    sp = sub.add_parser("list", help="list benchmarks")
    sp.set_defaults(fn=cmd_list)

    sp = sub.add_parser("run", help="run benchmarks and save results")
    common(sp)
    sp.add_argument("--quick", action="store_true", help="small sizes, for CI smoke tests")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("compare", help="compare saved results with the baseline")
    sp.add_argument("results", type=Path)
    gate(sp)
    sp.set_defaults(fn=cmd_compare)

    sp = sub.add_parser("check", help="run, compare and retry; the merge gate")
    common(sp)
    gate(sp)
    sp.add_argument("--retries", type=int, default=1, help="re-runs of suspected regressions")
    sp.add_argument("--update", action="store_true", help="save new best times as baseline")
    sp.set_defaults(fn=cmd_check, quick=False)

    sp = sub.add_parser("update-baseline", help="ratchet the baseline from saved results")
    sp.add_argument("results", type=Path)
    gate(sp)
    sp.add_argument("--force", action="store_true", help="accept an approved slowdown")
    sp.set_defaults(fn=cmd_update_baseline)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # With $GEOREG_THREADS set, benchmarks run under the same thread caps as a worker, so
    # 8- and 16-thread runs measure what a capped worker gets. Without it the libraries
    # keep their own defaults, so the benchmark machine's baseline is unchanged.
    if os.environ.get(THREADS_VAR):
        apply_limits(detect_limits())
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
