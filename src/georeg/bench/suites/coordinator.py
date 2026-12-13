"""Coordinator API benchmarks: what a progress screen polling the queue costs.

Every open screen asks for the job list every few seconds, so listing a full queue
(10 jobs of 50 images) must stay far below that, on either queue.
"""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING

from georeg.bench.registry import BenchContext, Workload, register
from georeg.bench.suites.jobs import full_load
from georeg.jobs import MemoryOrchestrator, Orchestrator

if TYPE_CHECKING:
    from georeg.gcp_library import GcpLibrary


def _list_jobs(q: Orchestrator, ctx: BenchContext, close: object = None) -> Workload:
    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.coordinator.api import create_app  # noqa: PLC0415

    jobs, images = (2, 5) if ctx.quick else (10, 50)
    calls = 20 if ctx.quick else 200
    for spec in full_load(jobs, images, 160):
        q.submit(spec)
    client = TestClient(create_app(q), base_url="http://127.0.0.1:8000")

    def run() -> object:
        for _ in range(calls):
            client.get("/jobs").raise_for_status()
        return calls

    def done() -> None:
        client.close()
        if callable(close):
            close()

    return Workload(run, items=calls, unit="requests", close=done,
                    params={"jobs": jobs, "images": images})  # fmt: skip


@register(
    "coordinator.list_jobs",
    "GET /jobs on a full in-memory queue (10 jobs of 50 images), through the HTTP app.",
)
def list_jobs(ctx: BenchContext) -> Workload:
    jobs = 2 if ctx.quick else 10
    return _list_jobs(MemoryOrchestrator(max_admitted=jobs), ctx)


def _pg_missing() -> str | None:
    return None if os.environ.get("GEOREG_BENCH_PG") else "set GEOREG_BENCH_PG (user@host:port/db)"


@register(
    "coordinator.pg_list_jobs",
    "GET /jobs on a full PostgreSQL queue (10 jobs of 50 images), through the HTTP app.",
    missing=_pg_missing,
)
def pg_list_jobs(ctx: BenchContext) -> Workload:
    from georeg.jobs.postgres import (  # noqa: PLC0415 (only this benchmark needs pg8000)
        PostgresOrchestrator,
        connect_from_dsn,
    )

    connect = connect_from_dsn(os.environ["GEOREG_BENCH_PG"])
    schema = f"georeg_bench_{uuid.uuid4().hex[:12]}"
    q = PostgresOrchestrator(connect, schema=schema, max_admitted=2 if ctx.quick else 10)

    def drop() -> None:
        conn = connect()
        conn.run(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        conn.close()
        q.close()

    return _list_jobs(q, ctx, drop)


@register(
    "coordinator.submit_mission",
    "POST /missions of 1,000 images on an in-memory queue: validate, check every file, queue.",
)
def submit_mission(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.coordinator.api import create_app  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    images = 50 if ctx.quick else 1000
    calls = 5 if ctx.quick else 20
    tmp = tempfile.TemporaryDirectory(prefix="georeg-bench-")
    share = Path(tmp.name)
    for name in ("ortho.tif", "dem.tif", *(f"eo_{i:05d}.tif" for i in range(images))):
        (share / name).touch()
    roots = StorageRoots({"share": share})
    body = {"owner": "bench", "ortho": "share:ortho.tif", "dem": ["share:dem.tif"],
            "output": "share:out", "vendor_ce90_m": 5.0,
            "images": [{"path": f"share:eo_{i:05d}.tif"} for i in range(images)]}  # fmt: skip
    client = TestClient(create_app(MemoryOrchestrator(), roots), base_url="http://127.0.0.1:8000")

    def run() -> object:
        for _ in range(calls):
            client.post("/missions", json=body).raise_for_status()
        return calls

    def done() -> None:
        client.close()
        tmp.cleanup()

    return Workload(run, items=calls * images, unit="images", close=done,
                    params={"images": images, "calls": calls})  # fmt: skip


def _gcp_box(library: GcpLibrary, ctx: BenchContext, close: object = None) -> Workload:
    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.coordinator.api import create_app  # noqa: PLC0415
    from georeg.gcp import Source  # noqa: PLC0415
    from georeg.gcp_library import LibraryPoint  # noqa: PLC0415

    points, calls = (1_000, 5) if ctx.quick else (20_000, 20)
    side = int(points**0.5)
    grid = [LibraryPoint(name=f"p{k}", lon=35.0 + (k % side) * 1e-3,
                         lat=31.0 + (k // side) * 1e-3, source=Source.GNSS, accuracy_m=0.05)
            for k in range(points)]  # fmt: skip
    library.add("bench", grid, "bench")
    client = TestClient(create_app(MemoryOrchestrator(), library=library),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    # An image's footprint: about a tenth of the area's width, 1% of its points.
    span = side * 1e-3 / 10

    def run() -> object:
        for c in range(calls):
            w = 35.0 + (c % 9) * span
            box = f"{w},31.0,{w + span},{31.0 + span}"
            client.get("/gcp-library/bench", params={"box": box}).raise_for_status()
        return calls

    def done() -> None:
        client.close()
        if callable(close):
            close()

    return Workload(run, items=calls, unit="requests", close=done,
                    params={"points": points})  # fmt: skip


@register(
    "coordinator.gcp_library_box",
    "GET /gcp-library/{area}?box=... for an image's footprint in an area of 20 000 points "
    "(in memory), through the HTTP app.",
)
def gcp_library_box(ctx: BenchContext) -> Workload:
    from georeg.gcp_library import MemoryGcpLibrary  # noqa: PLC0415

    return _gcp_box(MemoryGcpLibrary(), ctx)


@register(
    "coordinator.pg_gcp_library_box",
    "As coordinator.gcp_library_box, with the library in PostgreSQL.",
    missing=_pg_missing,
)
def pg_gcp_library_box(ctx: BenchContext) -> Workload:
    from georeg.gcp_library import PostgresGcpLibrary  # noqa: PLC0415
    from georeg.jobs.postgres import connect_from_dsn  # noqa: PLC0415

    connect = connect_from_dsn(os.environ["GEOREG_BENCH_PG"])
    schema = f"georeg_bench_{uuid.uuid4().hex[:12]}"
    library = PostgresGcpLibrary(connect, schema)

    def drop() -> None:
        conn = connect()
        conn.run(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        conn.close()
        library.close()

    return _gcp_box(library, ctx, drop)


@register(
    "coordinator.gcp_proposals",
    "GET /gcp-library/{area}/proposals for a 1000 x 1000 px image in an area of 20 000 "
    "points (in memory): the image's RPC read, its footprint searched, the points projected.",
)
def gcp_proposals(ctx: BenchContext) -> Workload:
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.coordinator.api import create_app  # noqa: PLC0415
    from georeg.gcp import Source  # noqa: PLC0415
    from georeg.gcp_library import LibraryPoint, MemoryGcpLibrary  # noqa: PLC0415
    from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    points, calls = (1_000, 5) if ctx.quick else (20_000, 20)
    model = scene_model(scene=SMALL_SCENE)
    folder = Path(tempfile.mkdtemp(prefix="georeg-bench-"))
    open_rpc_image(folder / "scene.tif", model, np.zeros((1, 1000, 1000), np.uint8)).close()
    # The area is ten times the image's footprint on a side: about 1% of its points inside.
    rng = np.random.default_rng(0)
    lon = model.lon_off + rng.uniform(-10, 10, points) * model.lon_scale
    lat = model.lat_off + rng.uniform(-10, 10, points) * model.lat_scale
    library = MemoryGcpLibrary()
    library.add("bench", [LibraryPoint(name=f"p{k}", lon=x, lat=y, height=model.height_off,
                                       source=Source.GNSS, accuracy_m=0.05)
                          for k, (x, y) in enumerate(zip(lon, lat, strict=True))],
                "bench")  # fmt: skip
    client = TestClient(create_app(MemoryOrchestrator(), StorageRoots({"bench": folder}),
                                   library=library), base_url="http://127.0.0.1:8000")  # fmt: skip

    def run() -> object:
        for _ in range(calls):
            client.get("/gcp-library/bench/proposals",
                       params={"image": "bench:scene.tif"}).raise_for_status()  # fmt: skip
        return calls

    def done() -> None:
        client.close()
        shutil.rmtree(folder, ignore_errors=True)

    return Workload(run, items=calls, unit="requests", close=done,
                    params={"points": points})  # fmt: skip
