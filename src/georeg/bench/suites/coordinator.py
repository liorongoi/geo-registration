"""Coordinator API benchmarks: what a progress screen polling the queue costs.

Every open screen asks for the job list every few seconds, so listing a full queue
(10 jobs of 50 images) must stay far below that.
"""

from __future__ import annotations

from georeg.bench.registry import BenchContext, Workload, register
from georeg.jobs import ImageSpec, JobSpec, MemoryOrchestrator, Resource, StageSpec


@register(
    "coordinator.list_jobs",
    "GET /jobs on a full queue (10 jobs of 50 images), through the HTTP app in process.",
)
def list_jobs(ctx: BenchContext) -> Workload:
    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.coordinator.api import create_app  # noqa: PLC0415

    jobs, images, calls = (2, 5, 20) if ctx.quick else (10, 50, 200)
    stages = (StageSpec("ingest", Resource.CPU), StageSpec("match", Resource.GPU, 160),
              StageSpec("adjust", Resource.CPU))  # fmt: skip
    q = MemoryOrchestrator(max_admitted=jobs)
    for _ in range(jobs):
        q.submit(JobSpec("bench", tuple(ImageSpec(f"i{i}", stages) for i in range(images))))
    client = TestClient(create_app(q))

    def run() -> object:
        for _ in range(calls):
            r = client.get("/jobs")
            r.raise_for_status()
        return calls

    return Workload(run, items=calls, unit="requests", close=client.close,
                    params={"jobs": jobs, "images": images})  # fmt: skip
