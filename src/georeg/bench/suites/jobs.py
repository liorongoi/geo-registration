"""Job queue benchmarks: how fast the orchestrator hands out and takes back tasks.

Every tile batch of every image passes through ``claim`` and ``complete``, from many
workers at once, so the queue must stay far below the time a task takes.
"""

from __future__ import annotations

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
                    q.complete(lease.task_id, "w")
                    done += 1
        return done

    return Workload(run, items=tasks / 1e3, unit="ktasks",
                    params={"jobs": jobs, "images": images, "tiles": tiles})  # fmt: skip
