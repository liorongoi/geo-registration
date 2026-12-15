"""Job queue benchmarks: how fast the orchestrator hands out and takes back tasks.

Every tile batch of every image passes through ``claim`` and ``complete``, from many
workers at once, so the queue must stay far below the time a task takes.
"""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from georeg.bench.registry import BenchContext, Workload, register
from georeg.jobs import ImageSpec, JobSpec, MemoryOrchestrator, Resource, StageSpec

if TYPE_CHECKING:
    from georeg.jobs.postgres import PostgresOrchestrator


def full_load(jobs: int, images: int, tiles: int) -> list[JobSpec]:
    """``jobs`` jobs of ``images`` images, each ingested on a CPU, matched in ``tiles``
    GPU tile batches and adjusted on a CPU: the reference queue the job benchmarks use."""
    stages = (StageSpec("ingest", Resource.CPU), StageSpec("match", Resource.GPU, tiles),
              StageSpec("adjust", Resource.CPU))  # fmt: skip
    return [JobSpec("bench", tuple(ImageSpec(f"i{i}", stages) for i in range(images)))
            for _ in range(jobs)]  # fmt: skip


@register(
    "jobs.claim_complete",
    "Queue a full job load (10 jobs of 50 images), then claim and complete every task.",
)
def claim_complete(ctx: BenchContext) -> Workload:
    return _claim_complete(ctx, machines=1)


@register(
    "jobs.claim_complete_machines",
    "As jobs.claim_complete, from 8 machines in turn (Phase 5): each holds a task while "
    "the next claims, so a claim weighs which images its machine started.",
)
def claim_complete_machines(ctx: BenchContext) -> Workload:
    return _claim_complete(ctx, machines=8)


def _claim_complete(ctx: BenchContext, *, machines: int) -> Workload:
    jobs, images, tiles = (2, 5, 16) if ctx.quick else (10, 50, 160)
    specs = full_load(jobs, images, tiles)
    tasks = jobs * images * (tiles + 2)
    resources = (Resource.CPU, Resource.GPU)
    names = {r: [f"m{i}/{r.value}" for i in range(machines)] for r in resources}

    def run() -> object:
        q = MemoryOrchestrator(max_admitted=jobs)
        for spec in specs:
            q.submit(spec)
        done = 0
        while done < tasks:
            for resource in (Resource.CPU, Resource.GPU):
                while held := [x for w in names[resource] if (x := q.claim(w, resource))]:
                    for lease in held:
                        q.complete(lease)
                    done += len(held)
        return done

    params: dict[str, object] = {"jobs": jobs, "images": images, "tiles": tiles}
    if machines > 1:
        params["machines"] = machines
    return Workload(run, items=tasks / 1e3, unit="ktasks", params=params)


@register(
    "jobs.claim_complete_joint",
    "As jobs.claim_complete, with a whole-job stage after matching (a joint mission's "
    "adjust): the queue holds each image there until every image of its job arrives.",
)
def claim_complete_joint(ctx: BenchContext) -> Workload:
    jobs, images, tiles = (2, 5, 16) if ctx.quick else (10, 50, 160)
    stages = (StageSpec("ingest", Resource.CPU), StageSpec("match", Resource.GPU, tiles),
              StageSpec("adjust", Resource.CPU, whole_job=True))  # fmt: skip
    specs = [JobSpec("bench", tuple(ImageSpec(f"i{i}", stages) for i in range(images)))
             for _ in range(jobs)]  # fmt: skip
    tasks = jobs * images * (tiles + 2)

    def run() -> object:
        q = MemoryOrchestrator(max_admitted=jobs)
        for spec in specs:
            q.submit(spec)
        done = 0
        while done < tasks:
            for resource in (Resource.CPU, Resource.GPU):
                while (lease := q.claim("w", resource)) is not None:
                    q.complete(lease)
                    done += 1
        return done

    return Workload(run, items=tasks / 1e3, unit="ktasks",
                    params={"jobs": jobs, "images": images, "tiles": tiles})  # fmt: skip


def _pg_missing() -> str | None:
    return None if os.environ.get("GEOREG_BENCH_PG") else "set GEOREG_BENCH_PG (user@host:port/db)"


def _pg_queue(**kwargs: Any) -> tuple[PostgresOrchestrator, Callable[[], None]]:
    """A queue in a schema of its own on GEOREG_BENCH_PG, and how to drop it."""
    from georeg.jobs.postgres import (  # noqa: PLC0415 (only these benchmarks need pg8000)
        PostgresOrchestrator,
        connect_from_dsn,
    )

    connect = connect_from_dsn(os.environ["GEOREG_BENCH_PG"])
    schema = f"georeg_bench_{uuid.uuid4().hex[:12]}"
    q = PostgresOrchestrator(connect, schema=schema, **kwargs)

    def close() -> None:
        conn = connect()
        conn.run(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        conn.close()
        q.close()

    return q, close


@register(
    "jobs.pg_claim_complete",
    "The persistent queue: submit one 10-image job, then claim and complete every task.",
    missing=_pg_missing,
)
def pg_claim_complete(ctx: BenchContext) -> Workload:
    images, tiles = (2, 8) if ctx.quick else (10, 40)
    [spec] = full_load(1, images, tiles)
    tasks = images * (tiles + 2)
    q, close = _pg_queue()

    def run() -> object:
        job_id = q.submit(spec)
        done = 0
        while done < tasks:
            for resource in (Resource.CPU, Resource.GPU):
                while (lease := q.claim("w", resource)) is not None:
                    q.complete(lease)
                    done += 1
        q.delete(job_id)
        return done

    return Workload(run, items=tasks / 1e3, unit="ktasks", close=close,
                    params={"images": images, "tiles": tiles})  # fmt: skip


@register(
    "jobs.pg_queue_stats",
    "The persistent queue's counts for a metrics scrape (Phase 5): 20 jobs of 10 images of "
    "40 tile batches, a quarter of the tasks done and some leased.",
    missing=_pg_missing,
)
def pg_queue_stats(ctx: BenchContext) -> Workload:
    jobs, images, tiles, scrapes = (2, 2, 8, 20) if ctx.quick else (20, 10, 40, 200)
    q, close = _pg_queue(lease_s=1e6)
    for spec in full_load(jobs, images, tiles):
        q.submit(spec)
    for n in range(jobs * images * (tiles + 2) // 4):  # a quarter done, every 4th left leased
        resource = Resource.CPU if n % 2 else Resource.GPU
        lease = q.claim(f"m{n % 8}/{resource.value}", resource)
        if lease is not None and n % 4:
            q.complete(lease)

    def run() -> object:
        return [q.queue_stats() for _ in range(scrapes)]

    return Workload(run, items=scrapes / 1e3, unit="kscrapes", close=close,
                    params={"jobs": jobs, "images": images, "tiles": tiles})  # fmt: skip


@register(
    "jobs.pg_claim_idle",
    "The persistent queue with every task of 10 images of 40 tile batches that may run "
    "twice taken, 2 an image done in 100 s, the rest running 200 s (Phase 5): an idle "
    "worker's claim, which weighs each for a copy and finds none due.",
    missing=_pg_missing,
)
def pg_claim_idle(ctx: BenchContext) -> Workload:
    images, tiles, claims = (2, 8, 50) if ctx.quick else (10, 40, 500)
    stage = StageSpec("match", Resource.CPU, tiles, spare=True)
    spec = JobSpec("bench", tuple(ImageSpec(f"i{i}", (stage,)) for i in range(images)))
    now = [0.0]
    q, close = _pg_queue(clock=lambda: now[0], lease_s=1e6)
    q.submit(spec)
    held = []
    while (lease := q.claim("a/cpu", Resource.CPU)) is not None:  # all on machine a
        held.append(lease)
    now[0] = 100.0
    for lease in held:
        if lease.index < 2:  # each image's median: 100 s
            q.complete(lease)
    now[0] = 200.0  # the rest past SPARE_MIN_S, not yet SPARE_AFTER times the median

    def run() -> object:
        return sum(q.claim("b/cpu", Resource.CPU) is None for _ in range(claims))

    return Workload(run, items=claims / 1e3, unit="kclaims", close=close,
                    params={"images": images, "tiles": tiles})  # fmt: skip


@register(
    "jobs.joint_adjust",
    "A joint mission's adjust task: read the block's parts (50 images, 300 control points "
    "each, 200 tie points per overlap) from the work folders and solve it.",
)
def joint_adjust(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from georeg.geometry.synthetic import block_observations, synthetic_block  # noqa: PLC0415
    from georeg.jobs import joint  # noqa: PLC0415
    from georeg.pairs import PairTies  # noqa: PLC0415
    from georeg.pipeline import TiePoints  # noqa: PLC0415

    n = 6 if ctx.quick else 50
    block = synthetic_block(n, seed=5)
    control, ties, _ = block_observations(block, list(range(n)), per_image=300, per_pair=200,
                                          seed=6)  # fmt: skip
    tmp = tempfile.TemporaryDirectory()
    work = {f"i{k}": Path(tmp.name) / f"i{k}" for k in range(n)}
    order = np.argsort(ties.point, kind="stable")
    a, b = order[0::2], order[1::2]  # each point's two sightings, the earlier image first
    for k, folder in enumerate(work.values()):
        mine = control.image == k
        none = np.zeros(int(mine.sum()))  # map positions: not used by the solve
        tp = TiePoints(control.lon[mine], control.lat[mine], control.height[mine],
                       control.line[mine], control.samp[mine], none, none,
                       control.weight[mine])  # fmt: skip
        joint.keep_member(folder, block.vendor[k], tp, held=0, shift_only=False, vendor_ce90_m=10.0,
                    gsd_m=1.0, dem_le90_m=4.0)  # fmt: skip
        (folder / joint.OWN_REPORT).write_text('{"grade": "A"}')
        p = ties.image[a] == k
        if p.any():
            pa, pb, pt = a[p], b[p], ties.point[a[p]]
            joint.keep_pair(folder, f"i{k + 1}", PairTies(
                ties.lon[pt], ties.lat[pt], ties.height[pt], ties.line[pa], ties.samp[pa],
                ties.line[pb], ties.samp[pb], ties.weight[pa]))  # fmt: skip

    def run() -> object:
        return joint.solve(joint.members(work), huber_px=1.0)

    params: dict[str, object] = {"images": n, "control_per_image": 300, "ties_per_pair": 200}
    return Workload(run, items=n, unit="images", close=tmp.cleanup, params=params)


@register(
    "jobs.gcp_read",
    "Read and check a GCP file: 50 images of 200 points each, half given in UTM (one PROJ "
    "transform), as each register task of a mission with GCPs reads it once per job.",
)
def gcp_read(ctx: BenchContext) -> Workload:
    import csv  # noqa: PLC0415
    import io  # noqa: PLC0415

    from georeg.gcp import parse_gcps  # noqa: PLC0415

    images, per = (5, 50) if ctx.quick else (50, 200)
    names = [f"i{i}" for i in range(images)]
    lines = ["id,image,line,sample,lon,lat,x,y,epsg,height,source,accuracy_m,use"]
    for i, name in enumerate(names):
        for k in range(per):
            at = f"{k * 3.5},{k * 2.25}"
            where = (f"35.{i:02d}{k:03d},31.5,,," if k % 2 else
                     f",,{600000 + 10 * k},{3500000 + 5 * i},32636")  # fmt: skip
            use = "check" if k % 4 == 0 else "control"
            lines.append(f"p{k},{name},{at},{where},,gnss,0.05,{use}")
    text = "\n".join(lines) + "\n"

    def run() -> object:
        return parse_gcps(csv.DictReader(io.StringIO(text)), names)

    return Workload(run, items=images * per / 1e3, unit="kpoints",
                    params={"images": images, "points_per_image": per})  # fmt: skip


@register(
    "jobs.headroom",
    "A busy worker's check, before each claim, that its machine has RAM and GPU memory to "
    "spare: /proc/meminfo and the process's resident size read each time.",
)
def headroom(ctx: BenchContext) -> Workload:
    from georeg.jobs.nodes import Headroom  # noqa: PLC0415

    checks = 100 if ctx.quick else 1000
    check = Headroom(lambda: True, budget_mb=2**40, device=0)

    def run() -> object:
        return [check() for _ in range(checks)]

    return Workload(run, items=checks / 1e3, unit="kchecks", params={"checks": checks})


@register(
    "jobs.export_provisional",
    "A joint mission's provisional exports, at the end of each register task: 50 images' "
    "corrected RPC files (.RPB) and QA JSON written from their own fits.",
)
def export_provisional(ctx: BenchContext) -> Workload:
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model  # noqa: PLC0415
    from georeg.jobs import TaskContext  # noqa: PLC0415
    from georeg.jobs.mission import Mission  # noqa: PLC0415
    from georeg.jobs.model import PROVISIONAL  # noqa: PLC0415
    from georeg.jobs.registration import MissionTasks  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415
    from georeg.parsers.rpc import rpc_to_text  # noqa: PLC0415

    n = 5 if ctx.quick else 50
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    for d in ("inputs", "outputs"):
        (root / d).mkdir()
    model = scene_model(scene=SMALL_SCENE)
    names = [f"i{k}" for k in range(n)]
    for name in names:  # small images: the RPC files and the report are what is written
        open_rpc_image(root / "inputs" / f"{name}.tif", model,
                       np.zeros((1, 64, 64), np.uint16)).close()  # fmt: skip
    roots = StorageRoots({d: root / d for d in ("inputs", "outputs")})
    mission = Mission.model_validate({
        "owner": "bench", "images": [{"path": f"inputs:{name}.tif"} for name in names],
        "ortho": "inputs:ortho.tif", "dem": ["inputs:dem.tif"], "output": "outputs:runs",
        "vendor_ce90_m": 10, "adjustment": "joint", "route": "cpu"})  # fmt: skip
    q = MemoryOrchestrator()
    job_id = q.submit(mission.job_spec())
    tasks = MissionTasks(q, roots)
    report = '{"grade": "A", "ce90_m": 1.2, "warnings": []}'
    corrected = rpc_to_text(model)
    job = root / "outputs" / "runs" / job_id
    for name in names:
        work = job / ".work" / name
        work.mkdir(parents=True)
        (work / "report.json").write_text(report)
        (work / "corrected_rpc.txt").write_text(corrected)
    leases = [q.claim("w", Resource.CPU) for _ in names]  # the images' register tasks
    contexts = [TaskContext(lease, Resource.CPU) for lease in leases if lease is not None]

    def run() -> object:
        for c in contexts:
            shutil.rmtree(job / c.lease.image / PROVISIONAL, ignore_errors=True)
            tasks.provisional(c, mission)
        return n

    return Workload(run, items=n, unit="images", close=tmp.cleanup, params={"images": n})


@register(
    "jobs.remote_claim_complete",
    "A worker on another machine: claim, renew and complete one 10-image job's tasks "
    "through the coordinator's gRPC service (Phase 5), with the queue in memory.",
)
def remote_claim_complete(ctx: BenchContext) -> Workload:
    from georeg.audit import NullAuditLog  # noqa: PLC0415
    from georeg.jobs.remote import RemoteQueue, WorkerService, serve_workers  # noqa: PLC0415

    images, tiles = (2, 8) if ctx.quick else (10, 40)
    [spec] = full_load(1, images, tiles)
    tasks = images * (tiles + 2)
    q = MemoryOrchestrator()
    server, port = serve_workers(WorkerService(q, lambda t: t, NullAuditLog()), "127.0.0.1:0",
                                 threads=4)  # fmt: skip
    remote = RemoteQueue(f"http://127.0.0.1:{port}", "bench")

    def run() -> object:
        job_id = q.submit(spec)
        done = 0
        while done < tasks:
            for resource in (Resource.CPU, Resource.GPU):
                while (lease := remote.claim("bench", resource)) is not None:
                    remote.complete(remote.renew(lease, 0.5))
                    done += 1
        q.delete(job_id)
        return done

    def close() -> None:
        remote.close()
        server.stop(None)

    return Workload(run, items=tasks / 1e3, unit="ktasks", close=close,
                    params={"images": images, "tiles": tiles})  # fmt: skip


@register(
    "jobs.remote_fetch",
    "A machine with no shared storage (Phase 5): fetch a 64 MB input from the coordinator "
    "over gRPC into its file cache, then resolve it 100 times from the cache (each a "
    "check that the coordinator's file is unchanged).",
)
def remote_fetch(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415

    from georeg.audit import NullAuditLog  # noqa: PLC0415
    from georeg.jobs.cache import FetchedRoots, FileCache  # noqa: PLC0415
    from georeg.jobs.mission import Mission  # noqa: PLC0415
    from georeg.jobs.remote import RemoteQueue, WorkerService, serve_workers  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    mb, hits = (4, 10) if ctx.quick else (64, 100)
    tmp = Path(tempfile.mkdtemp(prefix="georeg-bench-"))
    (tmp / "inputs").mkdir()
    (tmp / "inputs" / "eo.tif").write_bytes(os.urandom(mb << 20))
    roots = StorageRoots({"inputs": tmp / "inputs", "outputs": tmp / "outputs"})
    q = MemoryOrchestrator(lease_s=1e9)  # held through every round
    mission = Mission.model_validate({"owner": "bench", "images": [{"path": "inputs:eo.tif"}],
                                      "ortho": "inputs:eo.tif", "dem": ["inputs:eo.tif"],
                                      "output": "outputs:runs", "vendor_ce90_m": 10})  # fmt: skip
    job_id = q.submit(mission.job_spec())
    service = WorkerService(q, lambda t: t, NullAuditLog(), roots=roots)
    server, port = serve_workers(service, "127.0.0.1:0", threads=4)
    remote = RemoteQueue(f"http://127.0.0.1:{port}", "bench")
    remote.claim("bench/gpu", Resource.GPU)
    remote.claim("bench/cpu", Resource.CPU)  # one of the two takes the image's task

    def run() -> object:
        shutil.rmtree(tmp / "cache", ignore_errors=True)
        cache = FileCache(tmp / "cache", 1 << 34)
        fetched = FetchedRoots(remote, cache)
        for _ in range(hits):
            with fetched.task(job_id, f"outputs:runs/{job_id}"):
                fetched.resolve("inputs:eo.tif")
        cache.close()
        return mb

    def close() -> None:
        remote.close()
        server.stop(None)
        shutil.rmtree(tmp, ignore_errors=True)

    return Workload(run, items=mb, unit="MB", close=close, params={"mb": mb, "hits": hits})
