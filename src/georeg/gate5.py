"""The Phase 5 gate as runnable scripts (plan, Phase 5, row 12): what a site's hardware
must show, measured through the coordinator's API.

* ``georeg gate order``: jobs submitted one after another (one per source folder the
  site names, or one mission 10 times) all finish, in job-first order: none starts,
  and none ends, before a job submitted earlier (FR-JOB-003).
* ``georeg gate compare``: one mission run on one machine and on many gives the same
  corrected RPCs, within 0.05 px everywhere on each image (plan, row 3).
* ``georeg gate failover``: a mission keeps running while the leading coordinator is
  stopped; a standby takes over, and no job is lost (NFR-OPS-002, 003; ADR 0013).
* ``georeg gate scale``: images per hour, and the speed-up, of the same mission run
  with more workers (each run's report says how many it had).

Each prints a JSON report and exits 0 when the gate passes. Missions come from ``georeg
gate make`` (:mod:`georeg.gate`), so their truth is known; ``docs/phase5-gate.md`` says
how to run each on a site.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

import numpy as np

from georeg.gate import Api, apart_px, http, retrying
from georeg.geometry.rpc import RpcModel
from georeg.jobs.model import JOB_ACTIVE
from georeg.parsers.rpc_write import parse_rpb

#: How far apart two runs' corrected RPCs may be anywhere on an image, pixels (plan).
SAME_PX: Final = 0.05
#: How many jobs the order gate submits of one mission (plan: 10 concurrent jobs).
ORDER_JOBS: Final = 10
#: What the folder browser calls the files a mission's images may be.
IMAGE_KINDS: Final = ("raw", "image")


# ----------------------------------------------------------------------------- order


def from_folder(api: Api, mission: dict[str, Any], source: str) -> dict[str, Any]:
    """``mission`` with, as its images, every image in the share's folder ``source``
    (``root:a/b``, as the coordinator lists it: ``GET /storage/<root>``)."""
    root, sep, rel = source.partition(":")
    if not sep or not root:
        raise ValueError(f"{source}: give a source folder as root:folder (as inputs:site-a)")
    listing = api(f"/storage/{quote(root, safe='')}?path={quote(rel.strip('/'), safe='')}")
    if listing["cut"]:
        raise ValueError(f"{source}: too many files to list; give a smaller folder")
    images = [{"path": f["path"]} for f in listing["files"]
              if listing["kinds"].get(f["name"]) in IMAGE_KINDS]  # fmt: skip
    if not images:
        raise ValueError(f"{source}: no images in this folder")
    return mission | {"images": images}


def order(api: Api, missions: Sequence[dict[str, Any]], *, poll_s: float = 1.0,
          timeout_s: float = 24 * 3600.0, clock: Callable[[], float] = time.monotonic,
          sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:  # fmt: skip
    """Submit ``missions`` one after another, and follow them all to their end: when
    each was first seen started (out of the queue) and ended, by seconds from the first
    submission. The gate passes when every job is done and none started or
    ended before a job submitted earlier, give or take one poll (each poll reads every
    job's state at once, so two jobs' changes are seen a poll apart at most)."""
    t0 = clock()
    ids = [api("/missions", mission)["job_id"] for mission in missions]
    get = retrying(api, poll_s, sleep)
    started: dict[str, float] = {}
    ended: dict[str, float] = {}
    states: dict[str, str] = {}
    most_running = 0
    while True:
        listed = {j["job_id"]: j["state"] for j in get("/jobs")}  # one snapshot of all
        seen = {job_id: listed[job_id] for job_id in ids if job_id not in ended}
        now = round(clock() - t0, 1)
        for job_id, state in seen.items():
            states[job_id] = state
            if state != "queued":
                started.setdefault(job_id, now)
            if state not in JOB_ACTIVE:
                ended[job_id] = now
        most_running = max(most_running, sum(s == "running" for s in seen.values()))
        if len(ended) == len(ids):
            break
        if now > timeout_s:
            raise TimeoutError(f"{len(ids) - len(ended)} jobs still running after {now:.0f} s")
        sleep(poll_s)
    late_start = _out_of_order(ids, started, poll_s)
    late_end = _out_of_order(ids, ended, poll_s)
    return {
        "passed": all(states[j] == "done" for j in ids) and not late_start and not late_end,
        "jobs": [
            {"job_id": j, "state": states[j], "started_s": started.get(j), "ended_s": ended[j]}
            for j in ids
        ],
        "states": dict(Counter(states.values())),
        "most_running": most_running,
        "started_before_an_earlier_job": late_start,
        "ended_before_an_earlier_job": late_end,
        "seconds": max(ended.values()),
    }


def _out_of_order(ids: Sequence[str], times: dict[str, float], slack_s: float) -> list[str]:
    """The jobs seen (started, or ended) more than ``slack_s`` before a job submitted
    earlier was."""
    late: list[str] = []
    latest = -1.0
    for job_id in ids:
        t = times.get(job_id)
        if t is None:
            continue
        if t + slack_s < latest:
            late.append(job_id)
        latest = max(latest, t)
    return late


# ----------------------------------------------------------------------------- compare


def compare(first: Path, second: Path, tolerance_px: float = SAME_PX) -> dict[str, Any]:
    """Two runs' job folders (``<output>/<job id>``) image by image: the largest distance,
    over a grid of each image, between where their corrected RPCs put the same ground
    point. The gate passes when every image of each run is in the other, and every
    distance is within ``tolerance_px`` (a distance that is not a number fails it)."""
    ones, others = _rpbs(first), _rpbs(second)
    apart = {name: round(_largest_px(parse_rpb(ones[name].read_text()),
                                     parse_rpb(others[name].read_text())), 4)
             for name in sorted(ones.keys() & others.keys())}  # fmt: skip
    missing = sorted(ones.keys() ^ others.keys())
    return {
        "passed": bool(apart)
        and not missing
        and all(math.isfinite(d) and d <= tolerance_px for d in apart.values()),
        "tolerance_px": tolerance_px,
        "images": len(apart),
        "missing": missing,
        "largest_px": max(apart.values(), default=None),
        "per_image_px": apart,
    }


def _rpbs(job: Path) -> dict[str, Path]:
    """A job folder's corrected RPCs (``<image>/<image>.RPB``), by image."""
    return {p.parent.name: p for p in job.glob("*/*.RPB") if p.stem == p.parent.name}


def _span(off: float, scale: float) -> np.ndarray:
    return np.linspace(off - 0.98 * scale, off + 0.98 * scale, 21)


def _largest_px(one: RpcModel, other: RpcModel) -> float:
    """The largest distance in pixels, over a 21 x 21 grid of ``one``'s image at its
    height offset, between where ``one`` and ``other`` put the same ground point."""
    lines, samps = _span(one.line_off, one.line_scale), _span(one.samp_off, one.samp_scale)
    return float(np.max(apart_px(one, other, lines, samps, one.height_off)))


# ----------------------------------------------------------------------------- failover


def leader(urls: Sequence[str], connect: Callable[[str], Api] = http) -> str | None:
    """The first of ``urls`` whose coordinator says it leads, or None."""
    for url in urls:
        try:
            if connect(url)("/health").get("role") == "leader":
                return url
        except (OSError, ValueError):
            continue
    return None


def any_of(urls: Sequence[str], connect: Callable[[str], Api] = http) -> Api:
    """The API of whichever of ``urls`` answers, tried in turn from the last that did:
    all coordinators serve every request, so a stopped one (unreachable, or a server
    error) is passed over. A refusal (4xx) is the API's answer and is not retried."""
    apis = [connect(u) for u in urls]
    current = 0

    def call(*args: Any) -> Any:
        nonlocal current
        error = OSError("no coordinator given")
        for step in range(len(apis)):
            i = (current + step) % len(apis)
            try:
                result = apis[i](*args)
            except OSError as exc:
                error = exc
                continue
            current = i
            return result
        raise error

    return call


def failover(urls: Sequence[str], mission: dict[str, Any], stop: Callable[[], None], *,
             after_s: float, follow: Callable[[Api, dict[str, Any]], dict[str, Any]],
             connect: Callable[[str], Api] = http, poll_s: float = 1.0,
             clock: Callable[[], float] = time.monotonic,
             sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:  # fmt: skip
    """Follow ``mission`` (``follow(api, mission)``, as :func:`georeg.gate.follow`) through
    whichever coordinator answers, and ``after_s`` seconds in, ``stop()`` the leading one
    (a command of the site's: ``systemctl stop``, ``oc delete pod`` ...). Reports how long
    the site had no leader, and the jobs it knew before that it no longer knows after
    (none, to pass). It fails when the mission ended before the stop (nothing was
    drilled), the stop command failed, or no new leader came before the mission ended
    (there is no time limit: ``takeover_s`` is reported for review). ``takeover_s``
    counts from just before the stop command, so a slow command's time is in it. The
    job's own outputs are checked as ``georeg gate run`` checks them."""
    if len(urls) < 2:
        raise ValueError("give two coordinators or more: one is stopped, another takes over")
    first = leader(urls, connect)
    if first is None:
        raise ValueError("no coordinator says it leads: is the site up?")
    known = {j["job_id"] for j in connect(first)("/jobs")}
    timing: dict[str, Any] = {"stopped": first}
    finished = threading.Event()

    def drill() -> None:
        sleep(after_s)
        timing["during_mission"] = not finished.is_set()
        t0 = clock()
        try:
            stop()
        except Exception as exc:  # reported, and the gate fails
            timing["stop_error"] = f"{type(exc).__name__}: {exc}"
            return
        others = [u for u in urls if u != first]
        while (new := leader(others, connect)) is None and not finished.is_set():
            sleep(poll_s)
        timing.update(leader=new, takeover_s=round(clock() - t0, 1) if new else None)

    thread = threading.Thread(target=drill, name="gate-failover", daemon=True)
    thread.start()
    api = any_of(urls, connect)
    try:
        job = follow(api, mission)
    finally:
        finished.set()
    thread.join()
    after = {j["job_id"] for j in api("/jobs")}
    lost = sorted(known - after)
    return job | {
        "failover": {
            **timing,
            "jobs_before": len(known),
            "lost_jobs": lost,
            "passed": not lost
            and job["state"] == "done"
            and timing.get("during_mission", False)
            and "stop_error" not in timing
            and timing.get("leader") is not None,
        },
    }


# ----------------------------------------------------------------------------- scale


def workers_on_line(nodes: list[dict[str, Any]]) -> dict[str, int]:
    """The workers of the machines on line, by resource (``GET /admin/nodes``)."""
    count = Counter(w["resource"] for n in nodes if n.get("online") for w in n["workers"])
    return dict(sorted(count.items()))


def scale(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The same mission's runs (``georeg gate run`` reports, each with its ``workers``), by
    how many workers they had: images per hour, and the speed-up and efficiency against
    the run with the fewest."""
    if not reports:
        raise ValueError("give the reports of runs with different numbers of workers")
    if any("workers" not in r for r in reports):
        raise ValueError("a report has no workers: make it with this version's gate run")
    counted = sorted(((sum(r["workers"].values()), r) for r in reports), key=lambda nr: nr[0])
    if counted[0][0] < 1:
        raise ValueError("a report counts no worker on line")
    if len({r["images"] for r in reports}) > 1:
        raise ValueError("the runs are of missions of different sizes")
    if any(not r.get("passed") or not r["seconds"] > 0 for r in reports):
        raise ValueError("a run did not pass, or took no time: compare runs that passed")
    if len({frozenset(k for k, n in r["workers"].items() if n) for r in reports}) > 1:
        raise ValueError(
            "the runs have different kinds of worker (gpu, cpu): compare runs of the same kinds"
        )
    base_n, base = counted[0]
    rows = []
    for n, r in counted:
        speedup = base["seconds"] / r["seconds"]
        rows.append({"workers": r["workers"], "seconds": r["seconds"],
                     "images_per_hour": round(3600 * r["images"] / r["seconds"], 1),
                     "speedup": round(speedup, 2),
                     "efficiency": round(speedup * base_n / n, 2)})  # fmt: skip
    return {"images": base["images"], "runs": rows}


def scale_table(result: dict[str, Any]) -> str:
    """The scaling runs as a Markdown table."""
    head = "| workers | seconds | images/h | speed-up | efficiency |\n|---|---:|---:|---:|---:|\n"
    return head + "".join(
        f"| {', '.join(f'{n} {k}' for k, n in r['workers'].items())} | {r['seconds']} "
        f"| {r['images_per_hour']} | {r['speedup']} | {r['efficiency']} |\n"
        for r in result["runs"]
    )
