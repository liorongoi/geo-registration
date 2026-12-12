"""Job queue benchmarks: how fast the orchestrator hands out and takes back tasks.

Every tile batch of every image passes through ``claim`` and ``complete``, from many
workers at once, so the queue must stay far below the time a task takes.
"""

from __future__ import annotations

import os
import uuid

from georeg.bench.registry import BenchContext, Workload, register
from georeg.jobs import ImageSpec, JobSpec, MemoryOrchestrator, Resource, StageSpec


@register(
    "jobs.claim_complete",
    "Queue a full job load (10 jobs of 50 images), then claim and complete every task.",
)
def claim_complete(ctx: BenchContext) -> Workload:
    jobs, images, tiles = (2, 5, 16) if ctx.quick else (10, 50, 160)
    stages = (StageSpec("ingest", Resource.CPU), StageSpec("match", Resource.GPU, tiles),
              StageSpec("adjust", Resource.CPU))  # fmt: skip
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


@register(
    "jobs.pg_claim_complete",
    "The persistent queue: submit one 10-image job, then claim and complete every task.",
    missing=_pg_missing,
)
def pg_claim_complete(ctx: BenchContext) -> Workload:
    import pg8000.native  # noqa: PLC0415 (only this benchmark needs it)

    from georeg.jobs.postgres import PostgresOrchestrator  # noqa: PLC0415

    user, rest = os.environ["GEOREG_BENCH_PG"].split("@", 1)
    hostport, database = rest.split("/", 1)
    host, port = hostport.rsplit(":", 1)

    def connect() -> pg8000.native.Connection:
        return pg8000.native.Connection(user, host=host, port=int(port), database=database)

    images, tiles = (2, 8) if ctx.quick else (10, 40)
    stages = (StageSpec("ingest", Resource.CPU), StageSpec("match", Resource.GPU, tiles),
              StageSpec("adjust", Resource.CPU))  # fmt: skip
    spec = JobSpec("bench", tuple(ImageSpec(f"i{i}", stages) for i in range(images)))
    tasks = images * (tiles + 2)
    schema = f"georeg_bench_{uuid.uuid4().hex[:12]}"
    q = PostgresOrchestrator(connect, schema=schema)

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

    def close() -> None:
        conn = connect()
        conn.run(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        conn.close()
        q.close()

    return Workload(run, items=tasks / 1e3, unit="ktasks", close=close,
                    params={"images": images, "tiles": tiles})  # fmt: skip
