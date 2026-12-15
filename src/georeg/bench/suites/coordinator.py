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
    from georeg.jobs.storage import StorageRoots


def _list_jobs(
    q: Orchestrator, ctx: BenchContext, close: object = None, *, signed_in: bool = False
) -> Workload:
    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.coordinator.api import Access, create_app  # noqa: PLC0415
    from georeg.coordinator.auth import Sessions, User  # noqa: PLC0415

    jobs, images = (2, 5) if ctx.quick else (10, 50)
    calls = 20 if ctx.quick else 200
    for spec in full_load(jobs, images, 160):
        q.submit(spec)
    # Signed in as a user owning none of the jobs: every row is made anonymous.
    access = (
        Access(lambda name, _: User(name, name), Sessions(), secure=False) if signed_in else None
    )
    app = create_app(q, access=access)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    if signed_in:
        client.post("/login", json={"name": "bench", "password": "-"}).raise_for_status()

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


@register(
    "coordinator.list_jobs_signed_in",
    "GET /jobs as a signed-in user on a full in-memory queue (10 jobs of 50 images, none "
    "theirs): the session check and each row made anonymous.",
)
def list_jobs_signed_in(ctx: BenchContext) -> Workload:
    jobs = 2 if ctx.quick else 10
    return _list_jobs(MemoryOrchestrator(max_admitted=jobs), ctx, signed_in=True)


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


def _gets(
    library: GcpLibrary | None,
    roots: StorageRoots | None,
    requests: list[tuple[str, dict[str, str]]],
    params: dict[str, object],
    close: object = None,
) -> Workload:
    """A workload that sends ``requests`` (path, query) to the HTTP app over ``library``."""
    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.coordinator.api import create_app  # noqa: PLC0415

    client = TestClient(create_app(MemoryOrchestrator(), roots, library=library),
                        base_url="http://127.0.0.1:8000")  # fmt: skip

    def run() -> object:
        for path, query in requests:
            client.get(path, params=query).raise_for_status()
        return len(requests)

    def done() -> None:
        client.close()
        if callable(close):
            close()

    return Workload(run, items=len(requests), unit="requests", close=done, params=params)


def _gcp_box(library: GcpLibrary, ctx: BenchContext, close: object = None) -> Workload:
    from georeg.gcp import Source  # noqa: PLC0415
    from georeg.gcp_library import LibraryPoint  # noqa: PLC0415

    points, calls = (1_000, 5) if ctx.quick else (20_000, 20)
    side = int(points**0.5)
    grid = [LibraryPoint(name=f"p{k}", lon=35.0 + (k % side) * 1e-3,
                         lat=31.0 + (k // side) * 1e-3, source=Source.GNSS, accuracy_m=0.05)
            for k in range(points)]  # fmt: skip
    library.add("bench", grid, "bench")
    # An image's footprint: about a tenth of the area's width, 1% of its points.
    span = side * 1e-3 / 10
    boxes = [(35.0 + (c % 9) * span, 31.0) for c in range(calls)]
    return _gets(library, None, [("/gcp-library/bench", {"box": f"{w},{s},{w + span},{s + span}"})
                                 for w, s in boxes], {"points": points}, close)  # fmt: skip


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
    request = ("/gcp-library/bench/proposals", {"image": "bench:scene.tif"})
    return _gets(
        library,
        StorageRoots({"bench": folder}),
        [request] * calls,
        {"points": points},
        lambda: shutil.rmtree(folder, ignore_errors=True),
    )


@register(
    "coordinator.list_folder",
    "GET /storage/{root} on a folder of 2,000 files (an image delivery), through the HTTP app.",
)
def list_folder(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.coordinator.api import create_app  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    files = 200 if ctx.quick else 2000
    calls = 5 if ctx.quick else 50
    tmp = tempfile.TemporaryDirectory()
    folder = Path(tmp.name) / "delivery"
    folder.mkdir()
    for i in range(files):
        (folder / f"IMG_{i:05d}{('.tif', '_RPC.TXT', '.XML', '.dt1')[i % 4]}").touch()
    roots = StorageRoots({"inputs": tmp.name})
    client = TestClient(create_app(MemoryOrchestrator(), roots), base_url="http://127.0.0.1:8000")

    def run() -> object:
        for _ in range(calls):
            client.get("/storage/inputs", params={"path": "delivery"}).raise_for_status()
        return calls

    def done() -> None:
        client.close()
        tmp.cleanup()

    return Workload(run, items=calls, unit="requests", close=done, params={"files": files})


@register(
    "coordinator.list_aois",
    "GET /aois on a library of 200 AOIs of 500 corners each, through the HTTP app.",
)
def list_aois(ctx: BenchContext) -> Workload:
    import math  # noqa: PLC0415

    from fastapi.testclient import TestClient  # noqa: PLC0415 (server-side only)

    from georeg.aoi_library import Aoi, MemoryAoiLibrary  # noqa: PLC0415
    from georeg.coordinator.api import create_app  # noqa: PLC0415

    n = 20 if ctx.quick else 200
    calls = 5 if ctx.quick else 50
    library = MemoryAoiLibrary()
    for k in range(n):
        ring = [(35 + k * 0.01 + 0.004 * math.cos(a / 80), 31.7 + 0.004 * math.sin(a / 80))
                for a in range(500)]  # fmt: skip
        library.add(Aoi(name=f"area {k}", polygons=[[[*ring, ring[0]]]]), "bench")
    client = TestClient(
        create_app(MemoryOrchestrator(), aois=library), base_url="http://127.0.0.1:8000"
    )

    def run() -> object:
        for _ in range(calls):
            client.get("/aois").raise_for_status()
        return calls

    return Workload(run, items=calls, unit="requests", close=client.close, params={"aois": n})


@register(
    "coordinator.image_chip",
    "GET /chips/image: a 256 px view of a 4,000 px image at zoom 2, through the HTTP app.",
)
def image_chip(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from georeg.geometry.synthetic import open_rpc_image, scene_model  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    side = 1000 if ctx.quick else 4000
    calls = 5 if ctx.quick else 40
    tmp = tempfile.TemporaryDirectory()
    pixels = np.random.default_rng(7).integers(0, 2048, (1, side, side), dtype=np.uint16)
    open_rpc_image(Path(tmp.name) / "scene.tif", scene_model(), pixels).close()
    spots = np.random.default_rng(8).uniform(300, side - 300, (calls, 2))
    requests = [("/chips/image", {"path": "inputs:scene.tif", "line": str(line),
                                  "sample": str(sample), "zoom": "2"})
                for line, sample in spots]  # fmt: skip
    return _gets(None, StorageRoots({"inputs": tmp.name}), requests, {"side": side}, tmp.cleanup)


@register(
    "coordinator.ortho_chip",
    "GET /chips/ortho: a 256 px view of a 4,000 px RGB orthophoto, through the HTTP app.",
)
def ortho_chip(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import rasterio  # noqa: PLC0415
    import rasterio.warp  # noqa: PLC0415
    from rasterio.transform import from_origin  # noqa: PLC0415

    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    side = 1000 if ctx.quick else 4000
    calls = 5 if ctx.quick else 40
    tmp = tempfile.TemporaryDirectory()
    pixels = np.random.default_rng(7).integers(0, 255, (3, side, side), dtype=np.uint8)
    with rasterio.open(Path(tmp.name) / "ortho.tif", "w", driver="GTiff", width=side,
                       height=side, count=3, dtype="uint8", crs="EPSG:32636",
                       transform=from_origin(700000.0, 3520000.0, 0.5, 0.5)) as dst:  # fmt: skip
        dst.write(pixels)
    east, north = np.random.default_rng(8).uniform(150, side * 0.5 - 150, (2, calls))
    lons, lats = rasterio.warp.transform(
        "EPSG:32636", "EPSG:4326", list(700000.0 + east), list(3520000.0 - north)
    )
    requests = [("/chips/ortho", {"path": "inputs:ortho.tif", "lon": str(lon), "lat": str(lat)})
                for lon, lat in zip(lons, lats, strict=True)]  # fmt: skip
    return _gets(None, StorageRoots({"inputs": tmp.name}), requests, {"side": side}, tmp.cleanup)


@register(
    "coordinator.locate",
    "GET /locate: where an image's RPC puts a ground point, through the HTTP app.",
)
def locate(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from georeg.geometry.synthetic import open_rpc_image, scene_model  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    calls = 5 if ctx.quick else 100
    model = scene_model()
    tmp = tempfile.TemporaryDirectory()
    open_rpc_image(Path(tmp.name) / "scene.tif", model, np.zeros((1, 64, 64), np.uint8)).close()
    lines, samples = np.random.default_rng(8).uniform(0, 1000, (2, calls))
    ground = model.image_to_ground(lines, samples, model.height_off)
    spots = zip(ground.lon.tolist(), ground.lat.tolist(), strict=True)
    requests = [("/locate", {"path": "inputs:scene.tif", "lon": str(lon), "lat": str(lat)})
                for lon, lat in spots]  # fmt: skip
    return _gets(None, StorageRoots({"inputs": tmp.name}), requests, {"calls": calls}, tmp.cleanup)


def _tiles_around(kind: str, lon: float, lat: float, z: int, *, calls: int,
                  query: dict[str, str]) -> list[tuple[str, dict[str, str]]]:  # fmt: skip
    """``calls`` requests for the four zoom-``z`` tiles at (lon, lat), in turn."""
    import math  # noqa: PLC0415

    n = 1 << z
    x0 = int((lon + 180) / 360 * n)
    y0 = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return [(f"/tiles/{kind}/{z}/{x0 + k % 2}/{y0 + k // 2 % 2}.png", query)
            for k in range(calls)]  # fmt: skip


@register(
    "coordinator.image_tile",
    "GET /tiles/image: a 256 px map tile of an image orthorectified through its RPC over "
    "a DEM (the before/after review), through the HTTP app.",
)
def image_tile(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import rasterio  # noqa: PLC0415

    from georeg.geometry.synthetic import (  # noqa: PLC0415
        SMALL_SCENE,
        flat_heights,
        open_rpc_image,
        scene_model,
    )
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    calls = 4 if ctx.quick else 32
    model = scene_model(scene=SMALL_SCENE)
    tmp = tempfile.TemporaryDirectory()
    pixels = np.random.default_rng(7).integers(0, 2048, (1, 1000, 1000), dtype=np.uint16)
    open_rpc_image(Path(tmp.name) / "scene.tif", model, pixels).close()
    dem = flat_heights(model).grid
    rows, cols = dem.values.shape
    with rasterio.open(Path(tmp.name) / "dem.tif", "w", driver="GTiff", width=cols,
                       height=rows, count=1, dtype="float32", crs="EPSG:4326",
                       transform=dem.transform) as dst:  # fmt: skip
        dst.write(dem.values, 1)
    query = {"image": "inputs:scene.tif", "dem": "inputs:dem.tif"}
    requests = _tiles_around("image", model.lon_off, model.lat_off, 18, calls=calls, query=query)
    return _gets(None, StorageRoots({"inputs": tmp.name}), requests, {"zoom": 18}, tmp.cleanup)


@register(
    "coordinator.geo_tile",
    "GET /tiles/geo: a 256 px map tile of a georeferenced RGB orthophoto, warped to Web "
    "Mercator (the before/after review's background), through the HTTP app.",
)
def geo_tile(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import rasterio  # noqa: PLC0415
    from rasterio.transform import from_origin  # noqa: PLC0415

    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    calls = 4 if ctx.quick else 32
    lon, lat = 35.0, 31.5
    tmp = tempfile.TemporaryDirectory()
    pixels = np.random.default_rng(7).integers(0, 255, (3, 2000, 2000), dtype=np.uint8)
    origin = from_origin(lon - 0.01, lat + 0.01, 1e-5, 1e-5)
    with rasterio.open(Path(tmp.name) / "ortho.tif", "w", driver="GTiff", width=2000,
                       height=2000, count=3, dtype="uint8", crs="EPSG:4326", tiled=True,
                       transform=origin) as dst:  # fmt: skip
        dst.write(pixels)
    requests = _tiles_around("geo", lon, lat, 17, calls=calls, query={"path": "inputs:ortho.tif"})
    return _gets(None, StorageRoots({"inputs": tmp.name}), requests, {"zoom": 17}, tmp.cleanup)


@register(
    "coordinator.watch_scan",
    "One scan of a watch folder of 5,000 delivered files in 250 subfolders, all already "
    "taken: the listing and the checks a quiet folder costs on every interval.",
)
def watch_scan(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415
    from georeg.watch import (  # noqa: PLC0415
        MemoryWatchStore,
        Product,
        WatchFolderIn,
        WatchService,
        new_folder,
    )

    tmp = tempfile.TemporaryDirectory(prefix="georeg-bench-")
    base = Path(tmp.name)
    subs, per = (50, 20) if ctx.quick else (250, 20)
    store = MemoryWatchStore()
    folder = new_folder(WatchFolderIn(name="bench", folder="data:in"), "bench", 0.0)
    store.add_folder(folder)
    for d in range(subs):
        sub = base / "in" / f"order{d:04d}"
        sub.mkdir(parents=True)
        for k in range(per):
            name = f"IMG_{k:02d}.tif" if k % 4 == 0 else f"IMG_{k:02d}.xml"
            (sub / name).write_bytes(b"x")
            if k % 4 == 0:
                st = (sub / name).stat()
                stored = f"data:in/order{d:04d}/{name}"
                store.add_product(
                    Product(
                        uuid.uuid4().hex,
                        folder.id,
                        stored,
                        st.st_size,
                        st.st_mtime_ns,
                        uuid.uuid4().hex,
                        "submitted",
                        0.0,
                    )
                )
    service = WatchService(store, StorageRoots({"data": base}), lambda m: "job")
    service.scan(folder)  # what the previous interval saw

    def run() -> object:
        return service.scan(folder)

    return Workload(run, items=subs * per / 1000, unit="kfile", params={"files": subs * per},
                    close=tmp.cleanup)  # fmt: skip


@register(
    "coordinator.mcp_points",
    "One image_to_ground call of 10,000 points at given heights through /mcp: the token "
    "check, the arguments, the RPC read, the transform, the audit entry and the JSON answer.",
)
def mcp_points(ctx: BenchContext) -> Workload:
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from georeg.coordinator.api import create_app  # noqa: PLC0415
    from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model  # noqa: PLC0415
    from georeg.jobs.storage import StorageRoots  # noqa: PLC0415

    n = 1000 if ctx.quick else 10_000
    tmp = tempfile.TemporaryDirectory(prefix="georeg-bench-")
    image = Path(tmp.name, "raw.tif")
    open_rpc_image(image, scene_model(scene=SMALL_SCENE),
                   np.zeros((1, 1000, 1000), np.uint8)).close()  # fmt: skip
    app = create_app(MemoryOrchestrator(), StorageRoots({"in": Path(tmp.name)}))
    client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5000))
    client.__enter__()  # the app's lifespan: the MCP session manager runs
    secret = client.post("/mcp-tokens", json={"name": "bench"}).json()["token"]
    rng = np.random.default_rng(2)
    points = [{"line": float(a), "sample": float(b), "height": 450.0}
              for a, b in rng.uniform(0, 999, (n, 2))]  # fmt: skip
    arguments = {"image": {"path": "in:raw.tif"}, "points": points, "datum": "ellipsoid"}
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "image_to_ground", "arguments": arguments}}  # fmt: skip
    headers = {"Authorization": f"Bearer {secret}", "MCP-Protocol-Version": "2025-06-18",
               "Accept": "application/json, text/event-stream"}  # fmt: skip

    def run() -> object:
        r = client.post("/mcp", json=body, headers=headers)
        r.raise_for_status()
        if r.json()["result"].get("isError"):
            raise RuntimeError(r.text[:300])
        return n

    def done() -> None:
        client.__exit__(None, None, None)
        tmp.cleanup()

    return Workload(run, items=n / 1e3, unit="kpoint", params={"points": n}, close=done)
