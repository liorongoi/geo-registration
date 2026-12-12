from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from georeg.bench import cli, registry
from georeg.bench.baseline import (
    Baseline,
    RunRecord,
    Verdict,
    compare,
    ratchet,
)
from georeg.bench.env import machine_info
from georeg.bench.harness import QUICK_CONFIG, BenchResult, RunConfig, run_one
from georeg.bench.registry import BenchContext, Benchmark, Workload, register, select
from georeg.bench.report import comparison_table, results_table
from georeg.bench.stats import Summary, summarize
from georeg.compute import DeviceKind, select_device
from georeg.compute import limits as limits_mod
from georeg.compute.limits import THREADS_VAR
from georeg.matching.learned import WEIGHTS_ENV

CPU = select_device("cpu")
#: The matcher weights, read before the autouse fixture in conftest clears the variable.
WEIGHTS = os.environ.get(WEIGHTS_ENV, "")


def _summary(median: float) -> Summary:
    return Summary(
        n=10, median=median, mean=median, stdev=0.0, min=median, max=median, p10=median, p90=median
    )


def _result(name: str, median: float, params: dict[str, object] | None = None) -> BenchResult:
    return BenchResult(name, "tiles", 8.0, params or {"batch": 8}, _summary(median), None, None)


def _run(*results: BenchResult, quick: bool = False, key: str = "m1") -> RunRecord:
    return RunRecord({"key": key}, "abc123", "2026-12-09T00:00:00+00:00", quick, list(results))


# ------------------------------------------------------------------ stats
def test_summarize_basic() -> None:
    s = summarize([3.0, 1.0, 2.0, 4.0, 5.0])
    assert (s.n, s.median, s.min, s.max) == (5, 3.0, 1.0, 5.0)
    assert s.p10 <= s.median <= s.p90
    assert Summary.from_dict(s.to_dict()) == s


def test_summarize_single_and_empty() -> None:
    s = summarize([2.0])
    assert s.stdev == 0.0
    assert s.p10 == s.p90 == 2.0
    with pytest.raises(ValueError, match="no samples"):
        summarize([])


# ------------------------------------------------------------------ compare / ratchet
def test_compare_verdicts() -> None:
    base = ratchet(
        _run(_result("a", 1.0), _result("b", 1.0), _result("c", 1.0), _result("d", 1.0)), None
    )
    run = _run(
        _result("a", 1.11),  # > 10% slower
        _result("b", 0.90),  # faster
        _result("c", 1.05),  # within noise
        _result("d", 1.0, {"batch": 16}),  # size changed
        _result("e", 1.0),  # new
    )
    verdicts = {c.name: c.verdict for c in compare(run, base)}
    assert verdicts == {
        "a": Verdict.REGRESSION,
        "b": Verdict.FASTER,
        "c": Verdict.SAME,
        "d": Verdict.CHANGED,
        "e": Verdict.NEW,
    }
    ratios = {c.name: c.ratio for c in compare(run, base)}
    assert ratios["a"] == pytest.approx(1.11)
    assert ratios["e"] is None


def test_exactly_ten_percent_is_allowed() -> None:
    base = ratchet(_run(_result("a", 1.0)), None)
    assert compare(_run(_result("a", 1.0999)), base)[0].verdict is Verdict.SAME


def test_compare_rejects_quick_and_bad_threshold() -> None:
    with pytest.raises(ValueError, match="quick"):
        compare(_run(_result("a", 1.0), quick=True), None)
    with pytest.raises(ValueError, match="threshold"):
        compare(_run(_result("a", 1.0)), None, threshold=1.5)


def test_ratchet_keeps_best() -> None:
    base = ratchet(_run(_result("a", 1.0), _result("b", 1.0)), None)
    base = ratchet(_run(_result("a", 1.2), _result("b", 0.8)), base)
    assert base.entries["a"].median == 1.0  # slower run does not lower the bar
    assert base.entries["b"].median == 0.8  # faster run becomes the new baseline
    forced = ratchet(_run(_result("a", 1.2)), base, force=True)
    assert forced.entries["a"].median == 1.2
    resized = ratchet(_run(_result("a", 5.0, {"batch": 99})), base)
    assert resized.entries["a"].median == 5.0


def test_ratchet_guards() -> None:
    with pytest.raises(ValueError, match="quick"):
        ratchet(_run(_result("a", 1.0), quick=True), None)
    base = ratchet(_run(_result("a", 1.0), key="m1"), None)
    with pytest.raises(ValueError, match="different machine"):
        ratchet(_run(_result("a", 1.0), key="m2"), base)


def test_baseline_and_run_roundtrip(tmp_path: Path) -> None:
    run = _run(_result("a", 1.0))
    run.save(tmp_path / "r.json")
    assert RunRecord.load(tmp_path / "r.json") == run
    base = ratchet(run, None)
    path = base.save(tmp_path)
    assert path.name == "m1.json"
    assert Baseline.load(tmp_path, "m1") == base
    assert Baseline.load(tmp_path, "missing") is None


def test_unknown_schema_rejected() -> None:
    with pytest.raises(ValueError, match="schema"):
        RunRecord.from_dict({"schema": 99})


# ------------------------------------------------------------------ harness / registry
def test_run_one_times_and_closes() -> None:
    closed: list[bool] = []
    calls: list[int] = []

    def setup(ctx: BenchContext) -> Workload:
        return Workload(
            lambda: calls.append(1),
            items=4,
            unit="tiles",
            close=lambda: closed.append(True),
            params={"k": 1},
        )

    bench = Benchmark("t.fake", setup, "fake")
    res = run_one(
        bench, BenchContext(CPU), RunConfig(warmup=2, min_reps=5, max_reps=5, min_time=0.0)
    )
    assert res.summary.n == 5
    assert len(calls) == 7  # 2 warm-up + 5 timed
    assert closed == [True]
    assert res.throughput > 0
    assert res.params == {"k": 1}
    assert BenchResult.from_dict(res.to_dict()) == res


def test_run_one_closes_on_error() -> None:
    closed: list[bool] = []

    def boom() -> None:
        raise RuntimeError("kernel failed")

    def setup(ctx: BenchContext) -> Workload:
        return Workload(boom, items=1, unit="x", close=lambda: closed.append(True))

    with pytest.raises(RuntimeError, match="kernel failed"):
        run_one(Benchmark("t.boom", setup, ""), BenchContext(CPU), RunConfig())
    assert closed == [True]


def test_duplicate_registration_rejected() -> None:
    select()  # load suites
    with pytest.raises(ValueError, match="twice"):
        register("compute.matmul", "dup")(lambda ctx: Workload(lambda: None, 1, "x"))


def test_select_filters() -> None:
    names = [b.name for b in select(["match.*"])]
    assert names == ["match.phasecorr_256"]
    assert len(select()) >= 4


def test_machine_key_is_stable_and_safe() -> None:
    info = machine_info(CPU)
    assert info.key == machine_info(CPU).key
    assert all(ch.isalnum() or ch == "-" for ch in info.key)
    assert info.to_dict()["key"] == info.key
    # A capped run gets its own baseline, even at the full core count; an uncapped one
    # keeps the key it always had.
    assert info.threads is None
    assert not info.key.endswith(f"-t{info.cpu_count}")
    assert replace(info, threads=8).key == info.key + "-t8"
    assert replace(info, cpu_count=4, threads=4).key.endswith("-t4")


def test_threads_cap_is_recorded_and_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(THREADS_VAR, "1")
    assert machine_info(CPU).threads == 1
    # Stub the process-wide pools; check the effect on PyTorch's intra-op pool only.
    monkeypatch.setattr(limits_mod, "apply_limits", lambda lim: torch.set_num_threads(lim.threads))
    monkeypatch.setattr(cli, "apply_limits", limits_mod.apply_limits)
    before = torch.get_num_threads()
    try:
        assert cli.main(["list"]) == 0
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_mps_key_uses_chip_model() -> None:

    base = machine_info(CPU)
    m1 = replace(base, device_kind="mps", device_name="Apple M1", cpu="Apple M1")
    m4 = replace(m1, device_name="Apple M4 Pro", cpu="Apple M4 Pro")
    assert m1.key != m4.key
    assert "m4-pro" in m4.key
    cuda = replace(base, device_kind="cuda", device_name="NVIDIA L40S")
    assert "l40s" in cuda.key


def test_reports_render() -> None:
    run = _run(_result("a", 0.5), _result("b", 2e-4), _result("c", 2.0))
    table = results_table(run)
    assert "`a`" in table
    assert "ms" in table
    assert "µs" in table
    comps = compare(run, ratchet(_run(_result("a", 0.4)), None))
    out = comparison_table(comps, 0.10)
    assert "slower" in out
    assert "new" in out


# ------------------------------------------------------------------ CLI end to end
def test_cli_quick_run_and_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "quick.json"
    assert (
        cli.main(["run", "--quick", "--device", "cpu", "--filter", "match.*", "--out", str(out)])
        == 0
    )
    record = json.loads(out.read_text())
    assert record["quick"] is True
    assert [r["name"] for r in record["results"]] == ["match.phasecorr_256"]
    assert cli.main(["list"]) == 0
    with pytest.raises(ValueError, match="quick"):
        cli.main(["compare", str(out)])


def test_cli_check_update_and_regression(tmp_path: Path) -> None:
    baselines = tmp_path / "baselines"
    out = tmp_path / "r.json"
    args = [
        "check",
        "--device",
        "cpu",
        "--filter",
        "match.*",
        "--min-time",
        "0.01",
        "--baselines",
        str(baselines),
        "--out",
        str(out),
    ]
    assert cli.main([*args, "--update"]) == 0
    files = list(baselines.glob("*.json"))
    assert len(files) == 1

    # Make the stored best impossibly fast: the next check must fail, even after retry.
    data = json.loads(files[0].read_text())
    data["benchmarks"]["match.phasecorr_256"]["median"] = 1e-9
    files[0].write_text(json.dumps(data))
    assert cli.main(args) == 1
    assert cli.main(["compare", str(out), "--baselines", str(baselines)]) == 1
    assert cli.main(["update-baseline", str(out), "--baselines", str(baselines)]) == 1
    assert cli.main(["update-baseline", str(out), "--baselines", str(baselines), "--force"]) == 0
    assert cli.main(["compare", str(out), "--baselines", str(baselines)]) == 0


def test_cli_skips_gpu_benchmarks_on_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.json"
    assert (
        cli.main(
            ["run", "--quick", "--device", "cpu", "--filter", "io.h2d_tiles", "--out", str(out)]
        )
        == 0
    )
    assert "needs a GPU" in capsys.readouterr().err
    assert json.loads(out.read_text())["results"] == []


def test_cli_skips_benchmarks_missing_an_optional_part(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = next(b for b in select() if b.name == "io.h2d_tiles")
    monkeypatch.setitem(registry._REGISTRY, bench.name, replace(bench, missing=lambda: "X"))
    out = tmp_path / "r.json"
    args = ["run", "--quick", "--device", "cpu", "--filter", "io.h2d_tiles", "--out", str(out)]
    monkeypatch.setattr(cli, "select_device", lambda _: replace(CPU, kind=DeviceKind.MPS))
    assert cli.main(args) == 0
    assert "needs X" in capsys.readouterr().err
    assert json.loads(out.read_text())["results"] == []


def test_check_fails_a_baseline_benchmark_that_cannot_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "baselines"
    first = tmp_path / "first.json"
    args = ["--filter", "match.phasecorr_256", "--baselines", str(base), "--min-time", "0.01"]
    assert cli.main(["check", "--device", "cpu", "--out", str(first), "--update", *args]) == 0
    bench = next(b for b in select() if b.name == "match.phasecorr_256")
    monkeypatch.setitem(registry._REGISTRY, bench.name, replace(bench, missing=lambda: "X"))
    assert cli.main(["check", "--device", "cpu", "--out", str(first), *args]) == 1
    assert f"FAIL  {bench.name} is in the baseline but could not run here" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize("bench", [b for b in select() if not b.requires_gpu], ids=lambda b: b.name)
def test_every_cpu_benchmark_runs_in_quick_mode(bench: Benchmark) -> None:
    if (why := bench.missing()) is not None:
        pytest.skip(why)  # for example the persistent queue's, without a database
    # One call proves it runs; the coverage run executes the kernels in plain Python.
    once = RunConfig(warmup=0, min_reps=1, max_reps=1, min_time=0.0)
    res = run_one(bench, BenchContext(CPU, quick=True), once)
    assert res.summary.n == 1
    assert res.throughput > 0
    assert res.params


@pytest.mark.gpu
@pytest.mark.parametrize("bench", select(), ids=lambda b: b.name)
def test_every_benchmark_runs_on_gpu(bench: Benchmark, monkeypatch: pytest.MonkeyPatch) -> None:
    if WEIGHTS:  # the learned matcher's benchmark needs its weights
        monkeypatch.setenv(WEIGHTS_ENV, WEIGHTS)
    if (why := bench.missing()) is not None:  # an optional extra (RoMa) not installed here
        pytest.skip(f"needs {why}")

    dev = select_device("auto")
    res = run_one(bench, BenchContext(dev, quick=True), QUICK_CONFIG)
    assert res.throughput > 0
