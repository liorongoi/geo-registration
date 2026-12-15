"""Load and soak tests (plan, Phase 6): what a site's coordinator and workers do under
sustained work, measured through the coordinator's API. Both only report: there is no pass
mark and no time limit; the numbers go into the Phase 6 gate review.

* ``georeg soak``: keeps jobs coming for as long as the operator lets it run. Each job's
  images are every image in one of the share's folders (``--source root:folder``, one job
  per folder, round after round), ``--concurrent`` of them in flight. Every
  ``--sample`` seconds it notes how fast the API answers, the queue, and each machine's
  memory; at the end it reports the trends: whether jobs or answers got slower from the
  first quarter of the run to the last, and how fast each machine's free memory fell (a
  leak shows as a steady fall). It stops after ``--rounds`` rounds, or at the first
  Ctrl-C, which ends the jobs in flight first (a second Ctrl-C stops at the next poll).
* ``georeg load``: ``--clients`` callers reading the API at once (health, the job list, a
  job, the storage roots, the AOI library, the questions), as many browsers on the review
  screens would: each call's latency by endpoint, and the errors.

``docs/phase6-gate.md`` says how to run both on a site.
"""

from __future__ import annotations

import contextlib
import itertools
import re
import shutil
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from georeg.gate import Api
from georeg.jobs.model import JOB_ACTIVE
from georeg.jobs.nodes import rss_mb

#: A job's id, as its output folder is named (nothing else is ever deleted).
_JOB_ID: Final = re.compile(r"[0-9a-f]{32}")
#: The most latencies ``georeg load`` keeps per path (a uniform sample of them all).
LATENCY_SAMPLES: Final = 100_000
#: What ``georeg load`` reads, by default: the calls the web app makes most.
LOAD_PATHS: Final = ("/health", "/jobs", "/jobs/{job_id}", "/storage", "/aois", "/questions")


def _percentiles(values: Sequence[float]) -> dict[str, float | None]:
    """p50, p95, p99 and the largest of ``values``, rounded (None for none)."""
    if not values:
        return {"p50": None, "p95": None, "p99": None, "max": None}
    a = np.asarray(values, np.float64)
    p50, p95, p99 = np.percentile(a, [50, 95, 99])
    return {"p50": round(float(p50), 1), "p95": round(float(p95), 1),
            "p99": round(float(p99), 1), "max": round(float(a.max()), 1)}  # fmt: skip


def _timed(api: Api, clock: Callable[[], float], path: str) -> tuple[Any, float]:
    """``api(path)`` and how long it took, milliseconds."""
    t = clock()
    out = api(path)
    return out, (clock() - t) * 1000.0


def slope_per_hour(times_s: Sequence[float], values: Sequence[float | None]) -> float | None:
    """The least-squares slope of ``values`` over ``times_s``, per hour; None with fewer
    than three values or under a minute."""
    pairs = [(t, v) for t, v in zip(times_s, values, strict=True) if v is not None]
    if len(pairs) < 3 or pairs[-1][0] - pairs[0][0] < 60.0:
        return None
    t, v = np.asarray(pairs, np.float64).T
    return round(float(np.polyfit(t / 3600.0, v, 1)[0]), 1)


def _quarters(values: Sequence[float]) -> tuple[float | None, float | None]:
    """The median of the first and of the last quarter of ``values`` (in order)."""
    if len(values) < 4:
        return None, None
    q = len(values) // 4
    return round(float(np.median(values[:q])), 1), round(float(np.median(values[-q:])), 1)


# ----------------------------------------------------------------------------- soak


class Soak:
    """One soak run (see the module's text); :meth:`run` returns its report.

    Ctrl-C does not raise inside a call (a job the coordinator took would be lost track
    of): :meth:`run` catches it as a signal, and :meth:`interrupt` is what it does. A
    first press submits nothing more and waits for the jobs in flight; a second stops at
    the next poll; a third raises at once."""

    def __init__(self, api: Api, missions: Sequence[dict[str, Any]], *, concurrent: int = 1,
                 rounds: int | None = None, sample_s: float = 60.0, poll_s: float = 5.0,
                 delete_done: bool = False, output: Path | None = None,
                 pid: int | None = None,
                 on_sample: Callable[[dict[str, Any]], None] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:  # fmt: skip
        if not missions:
            raise ValueError("give the soak at least one job's folder (--source)")
        if concurrent < 1 or (rounds is not None and rounds < 1):
            raise ValueError("--concurrent and --rounds: 1 or more")
        if output is not None and not delete_done:
            raise ValueError("--output goes with --delete-done")
        self.api, self.missions, self.concurrent = api, list(missions), concurrent
        self.rounds, self.sample_s, self.poll_s = rounds, sample_s, poll_s
        self.delete_done, self.output, self.pid = delete_done, output, pid
        self.on_sample, self.clock, self.sleep = on_sample, clock, sleep
        self.presses = 0  # Ctrl-C
        self.samples: list[dict[str, Any]] = []
        self.jobs: list[dict[str, Any]] = []  # ended, in the order they ended
        self.unreachable = 0  # polls the coordinator did not answer
        self.refused: Counter[str] = Counter()  # the coordinator's refusals, by reason

    def interrupt(self, *_: object) -> None:
        """Ctrl-C (see the class's text)."""
        self.presses += 1
        if self.presses == 1:
            print("stopping: ending the jobs in flight (Ctrl-C again to stop now)",
                  file=sys.stderr)  # fmt: skip
        elif self.presses > 2:
            raise KeyboardInterrupt

    def _sample(self, now: float) -> None:
        s: dict[str, Any] = {"t_s": round(now, 1)}
        try:
            _, s["health_ms"] = _timed(self.api, self.clock, "/health")
            listed, s["jobs_ms"] = _timed(self.api, self.clock, "/jobs")
            s["jobs"] = dict(Counter(j["state"] for j in listed))
        except (OSError, ValueError):
            s["unreachable"] = True
        try:
            s["machines"] = {
                n["machine"]: {k: n.get(k) for k in ("online", "ram_available_mb",
                                                      "ram_total_mb", "gpu_used_mb")}
                for n in self.api("/admin/nodes")
            }  # fmt: skip
        except (OSError, ValueError):  # unreachable, or sign-in on: not an administrator
            s["machines"] = None
        if self.pid is not None:
            s["coordinator_rss_mb"] = rss_mb(self.pid)
        self.samples.append(s)
        if self.on_sample is not None:
            self.on_sample(s)

    def run(self) -> dict[str, Any]:
        previous = None
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGINT, self.interrupt)
        try:
            return self._run()
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)

    def _run(self) -> dict[str, Any]:
        t0 = self.clock()
        order = itertools.cycle(range(len(self.missions)))
        total = None if self.rounds is None else self.rounds * len(self.missions)
        submitted = 0
        flight: dict[str, tuple[int, float]] = {}  # job id: (its folder, submitted at)
        next_sample = 0.0

        def wanted() -> bool:
            return self.presses == 0 and (total is None or submitted < total)

        while self.presses < 2:
            try:
                now = self.clock() - t0
                if now >= next_sample:
                    self._sample(now)
                    next_sample = now + self.sample_s
                while wanted() and len(flight) < self.concurrent:
                    which = next(order)
                    submitted += 1
                    try:
                        job_id = self.api("/missions", self.missions[which])["job_id"]
                    except ValueError as exc:  # refused: the reason goes in the report
                        self.refused[str(exc)[:300]] += 1
                        continue
                    flight[job_id] = (which, self.clock() - t0)
                if not flight and not wanted():  # all ended, and no more are wanted
                    break
                self._collect(flight, t0)
            except OSError:  # the coordinator did not answer: try again next poll
                self.unreachable += 1
            self.sleep(self.poll_s)
        if self.presses < 2:
            self._sample(self.clock() - t0)
        return self.report(self.clock() - t0, in_flight=len(flight))

    def _collect(self, flight: dict[str, tuple[int, float]], t0: float) -> None:
        """Note the jobs in flight that ended; delete the ones all done, if asked."""
        for job_id in list(flight):
            try:
                job = self.api(f"/jobs/{job_id}")
            except ValueError:  # not found: someone deleted it
                job = None
            if job is not None and job["state"] in JOB_ACTIVE:
                continue
            now = self.clock() - t0
            which, at = flight.pop(job_id)
            images = job["images"] if job is not None else []
            failed = sum(i["state"] == "failed" for i in images)
            self.jobs.append({
                "job_id": job_id, "source": which, "state": job["state"] if job else "gone",
                "submitted_s": round(at, 1), "seconds": round(now - at, 1),
                "images": len(images), "images_failed": failed,
            })  # fmt: skip
            if self.delete_done and job is not None and job["state"] == "done" and not failed:
                self._delete(job_id)

    def _delete(self, job_id: str) -> None:
        """Delete a job that ended with every image done, and its output folder when the
        soak was given it (a job kept for its failures is not deleted)."""
        with contextlib.suppress(ValueError):  # gone already: someone deleted it
            self.api(f"/jobs/{job_id}", method="DELETE")
        if self.output is not None and _JOB_ID.fullmatch(job_id):
            shutil.rmtree(self.output / job_id, ignore_errors=True)

    def report(self, seconds: float, *, in_flight: int = 0) -> dict[str, Any]:
        """The run's totals and trends (see the module's text)."""
        by_state = Counter(j["state"] for j in self.jobs)
        done = [j for j in self.jobs if j["state"] == "done"]
        per_image = [j["seconds"] / j["images"] for j in done if j["images"]]
        first, last = _quarters(per_image)
        times = [s["t_s"] for s in self.samples]
        machines: dict[str, list[float | None]] = defaultdict(lambda: [None] * len(times))
        for i, s in enumerate(self.samples):
            for name, m in (s.get("machines") or {}).items():
                machines[name][i] = m.get("ram_available_mb")
        latency = {}
        for key in ("health_ms", "jobs_ms"):
            values = [s[key] for s in self.samples if key in s]
            a, b = _quarters(values)
            latency[key] = _percentiles(values) | {"first_quarter": a, "last_quarter": b}
        rss = [s.get("coordinator_rss_mb") for s in self.samples]
        return {
            "seconds": round(seconds, 1),
            "jobs": dict(by_state), "in_flight_at_end": in_flight,
            "images": sum(j["images"] for j in self.jobs),
            "images_failed": sum(j["images_failed"] for j in self.jobs),
            # Images that ended well only: images failing fast must not look like speed.
            "images_per_hour": round(sum(j["images"] - j["images_failed"] for j in done)
                                     / seconds * 3600.0, 1) if seconds > 0 else None,
            "refused": dict(self.refused),
            "seconds_per_image": {"first_quarter": first, "last_quarter": last},
            "api": latency,
            "unreachable_polls": self.unreachable,
            "free_ram_mb_per_hour": {m: slope_per_hour(times, v) for m, v in machines.items()},
            "lowest_free_ram_mb": {m: min((x for x in v if x is not None), default=None)
                                   for m, v in machines.items()},
            "coordinator_rss_mb": None if self.pid is None else {
                "first": next((x for x in rss if x is not None), None),
                "last": next((x for x in reversed(rss) if x is not None), None),
                "per_hour": slope_per_hour(times, rss),
            },
            "per_job": self.jobs,
        }  # fmt: skip


# ----------------------------------------------------------------------------- load


def load(api: Api, *, clients: int = 8, requests: int | None = None,
         seconds: float | None = None, paths: Sequence[str] = LOAD_PATHS,
         clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:  # fmt: skip
    """``clients`` threads read ``paths`` in turn until ``requests`` calls are made, or
    ``seconds`` pass, or Ctrl-C (none given: until Ctrl-C). ``{job_id}`` in a path is the
    newest job the coordinator lists (the path is left out when it lists none)."""
    if clients < 1:
        raise ValueError("--clients: 1 or more")
    listed = api("/jobs")
    newest = max(listed, key=lambda j: j["submitted_at"])["job_id"] if listed else None
    chosen = [p.replace("{job_id}", newest) if newest else p for p in paths
              if newest or "{job_id}" not in p]  # fmt: skip
    if not chosen:
        raise ValueError("no path to read")
    lock = threading.Lock()
    latency: dict[str, list[float]] = defaultdict(list)
    errors: Counter[str] = Counter()
    seen: Counter[str] = Counter()  # calls that answered, by path
    rng = np.random.default_rng(0)
    count = itertools.count()
    stop = threading.Event()
    t0 = clock()

    def caller() -> None:
        while not stop.is_set():
            n = next(count)
            if (requests is not None and n >= requests) or \
                    (seconds is not None and clock() - t0 >= seconds):  # fmt: skip
                stop.set()
                return
            path = chosen[n % len(chosen)]
            try:
                _, ms = _timed(api, clock, path)
            except Exception as exc:  # every failure is counted; none ends a caller
                with lock:
                    errors[f"{path}: {type(exc).__name__}: {str(exc)[:120]}"] += 1
                continue
            with lock:  # a reservoir: a run until Ctrl-C keeps a bounded sample
                kept = latency[path]
                seen[path] += 1
                if len(kept) < LATENCY_SAMPLES:
                    kept.append(ms)
                elif (j := rng.integers(seen[path])) < LATENCY_SAMPLES:
                    kept[j] = ms

    threads = [threading.Thread(target=caller, daemon=True) for _ in range(clients)]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:
        stop.set()
        for t in threads:
            t.join()
    took = clock() - t0
    calls = sum(seen.values()) + sum(errors.values())
    return {
        "seconds": round(took, 1), "clients": clients, "calls": calls,
        "calls_per_second": round(calls / took, 1) if took > 0 else None,
        "latency_ms": {p: _percentiles(latency[p]) | {"calls": seen[p]}
                       for p in chosen},
        "errors": dict(errors.most_common(20)), "error_count": sum(errors.values()),
    }  # fmt: skip


def summary(report: dict[str, Any]) -> str:
    """A soak report's totals as Markdown, for the gate review."""
    api = report["api"]
    rows = [
        ("Ran", f"{report['seconds'] / 3600:.1f} h"),
        ("Jobs", ", ".join(f"{n} {s}" for s, n in sorted(report["jobs"].items())) or "none"),
        ("Images", f"{report['images']} ({report['images_failed']} failed)"),
        ("Images per hour", report["images_per_hour"]),
        ("Seconds per image, first and last quarter",
         f"{report['seconds_per_image']['first_quarter']} → "
         f"{report['seconds_per_image']['last_quarter']}"),
        ("Job list answer (ms), first and last quarter",
         f"{api['jobs_ms']['first_quarter']} → {api['jobs_ms']['last_quarter']}"),
        ("Unreachable polls", report["unreachable_polls"]),
    ]  # fmt: skip
    rows += [
        (f"Free RAM on {m}, MiB per hour", v)
        for m, v in sorted(report["free_ram_mb_per_hour"].items())
    ]
    if report["coordinator_rss_mb"] is not None:
        rows.append(("Coordinator memory, MiB per hour", report["coordinator_rss_mb"]["per_hour"]))
    lines = ["| Soak | |", "|---|---|"] + [f"| {k} | {'—' if v is None else v} |"
                                           for k, v in rows]  # fmt: skip
    return "\n".join(lines)
