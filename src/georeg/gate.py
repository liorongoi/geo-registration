"""The Phase 2 gate: a joint mission of many images run end to end through the API.

``georeg gate make FOLDER`` writes a synthetic mission whose truth is known: a row of
``--images`` scenes (``--side`` pixels of 1 m, each overlapping the next by half) seen by
exact RPC models, delivered with biased ones (:func:`georeg.geometry.synthetic.
synthetic_block`); the orthophoto of their ground (UTM, 1 m), a flat DEM, the mission's
JSON and the true models. Its storage roots are ``FOLDER/inputs``, ``refs``, ``height``
and ``outputs``, which the coordinator and its workers must have under those names.

``georeg gate run`` submits a mission (that one, or any other) to a running coordinator
with ``POST /missions``, follows ``GET /jobs/{id}`` until the job ends and reports, in
JSON, when each image reached each stage and when its export was done, as each image
passed its verification; then that every image was graded and exported, and, with the
true models, how far each corrected RPC is from the truth on the ground. In a joint
mission it also watches each image's provisional folder: the gate passes only if every
image's early export came as its register task ended (``not_early`` lists those that
did not; ``first_provisional_s`` and ``last_provisional_s`` time them).

Nothing is read or written outside ``FOLDER`` and the coordinator's API (``--url``, on
this machine by default).
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.rpc import RPC
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform as warp
from rasterio.windows import Window

from georeg.geometry.rpc import RpcModel, corners_to_ground
from georeg.geometry.synthetic import square_scene, synthetic_block, upsample_nodes
from georeg.jobs.model import JOB_ACTIVE, PROVISIONAL
from georeg.pairs import utm_crs
from georeg.parsers.rpc import rpc_to_gdal_metadata
from georeg.parsers.rpc_write import parse_rpb, rpc_to_rpb

#: The folders of a gate mission, also the names of its storage roots.
ROOTS: Final = ("inputs", "refs", "height", "outputs")
#: The ground's height in the scenes (the models' height offset), metres.
HEIGHT_M: Final = 500.0
#: Columns of orthophoto generated at once (the texture is continuous across them).
_CHUNK: Final = 4096
#: The texture's feature sizes, pixels (as :func:`georeg.geometry.synthetic.texture`).
_SIGMAS: Final = (3, 9, 27)
_MARGIN: Final = 4 * _SIGMAS[-1]
#: The largest image side ``make`` writes (OpenCV's remap takes sides below 32767).
MAX_SIDE: Final = 30_000
#: The longest row ``make`` writes, degrees of longitude.
MAX_ROW_DEG: Final = 4.0
#: How long after an image's register task ends its provisional export may first be seen
#: (it is written at the end of that task); gate run adds its poll interval.
EARLY_SLACK_S: Final = 5.0
#: Polls of the job that may fail in a row (the coordinator restarting, a busy moment)
#: before ``follow`` gives up: ten minutes at one a second.
MAX_FAILED_POLLS: Final = 600


# ---------------------------------------------------------------------------- make


def make(folder: Path, images: int = 50, side: int = 4000, seed: int = 0) -> Path:
    """Write the gate mission of ``images`` scenes of ``side`` pixels under ``folder``;
    return its JSON's path. ``folder/truth`` holds each image's true RPC (``NAME.RPB``) and
    the biased one it was delivered with (``NAME.vendor.RPB``).

    Up to :data:`MAX_SIDE` pixels a side (OpenCV's limit), and a row of at most
    :data:`MAX_ROW_DEG` of longitude (one orthophoto in one UTM zone, near enough)."""
    scene = square_scene(side)
    if images < 1 or not 1000 <= side <= MAX_SIDE:
        raise ValueError(f"give at least one image of 1000 to {MAX_SIDE} pixels")
    if (images + 1) * scene["lon_scale"] > MAX_ROW_DEG:
        raise ValueError(f"{images} images of {side} pixels span over {MAX_ROW_DEG} degrees")
    for name in (*ROOTS, "truth"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    block = synthetic_block(images, scene=scene, seed=seed)
    grid = _ortho_grid(block.true)
    _write_ortho(folder / "refs" / "ortho.tif", grid, seed)
    _write_dem(folder / "height" / "dem.tif", block.true)
    names = [f"img{i:03d}" for i in range(images)]
    with rasterio.open(folder / "refs" / "ortho.tif") as ortho:
        for name, true, vendor in zip(names, block.true, block.vendor, strict=True):
            _write_image(folder / "inputs" / f"{name}.tif", ortho, grid, true, vendor)
            (folder / "truth" / f"{name}.RPB").write_text(rpc_to_rpb(true))
            (folder / "truth" / f"{name}.vendor.RPB").write_text(rpc_to_rpb(vendor))
    mission = {
        "owner": "gate",
        "images": [{"path": f"inputs:{n}.tif"} for n in names],
        "ortho": "refs:ortho.tif",
        "dem": ["height:dem.tif"],
        "output": "outputs:gate",
        "vendor_ce90_m": 10,
        "adjustment": "joint",
    }
    path = folder / "mission.json"
    path.write_text(json.dumps(mission, indent=1))
    return path


@dataclass(frozen=True, slots=True)
class _Grid:
    crs: CRS
    transform: Affine
    width: int
    height: int


def _ortho_grid(models: list[RpcModel]) -> _Grid:
    """A 1 m UTM grid over every image's ground, with 200 m to spare."""
    lon, lat = _footprints(models)
    crs = utm_crs(float(lon.mean()), float(lat.mean()))
    x, y = warp(CRS.from_epsg(4326), crs, lon.tolist(), lat.tolist())
    x0, y1 = math.floor(min(x)) - 200, math.ceil(max(y)) + 200
    width, height = math.ceil(max(x)) + 200 - x0, y1 - (math.floor(min(y)) - 200)
    return _Grid(crs, from_origin(x0, y1, 1.0, 1.0), width, height)


def _footprints(models: list[RpcModel]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The ground (lon, lat) of every image's corners (outer edges) and centre."""
    rings = [corners_to_ground(m, (round(2 * m.line_scale),) * 2, [HEIGHT_M], edges=True)
             for m in models]  # fmt: skip
    return np.concatenate([r[0] for r in rings]), np.concatenate([r[1] for r in rings])


def _write_ortho(path: Path, grid: _Grid, seed: int) -> None:
    """A blobby texture (features of 3, 9 and 27 m), continuous over the whole grid though
    made a chunk of columns at a time; uint16, as delivered orthophotos are."""
    import cv2  # noqa: PLC0415 (only the gate's make needs it)

    def noise(k: int) -> NDArray[np.float32]:
        rng = np.random.default_rng([seed, k + 1])  # k from -1
        return rng.standard_normal((grid.height + 2 * _MARGIN, _CHUNK), np.float32)

    profile = {"driver": "GTiff", "width": grid.width, "height": grid.height, "count": 1,
               "dtype": "uint16", "crs": grid.crs, "transform": grid.transform,
               "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate",
               "predictor": 2, "num_threads": "ALL_CPUS", "BIGTIFF": "IF_SAFER"}  # fmt: skip
    chunks = math.ceil(grid.width / _CHUNK)
    with rasterio.open(path, "w", **profile) as dst:
        here, after = noise(-1), noise(0)
        for k in range(chunks):
            before, here, after = here, after, noise(k + 1)
            raw = np.concatenate([before[:, -_MARGIN:], here, after[:, :_MARGIN]], axis=1)
            tex = sum(cv2.GaussianBlur(raw, (0, 0), s) * s for s in _SIGMAS)
            # Each blurred term has a standard deviation of about 1 / (2 sqrt(pi)): a fixed
            # stretch keeps the chunks alike (no per-chunk normalisation, no seams).
            core = np.asarray(tex)[_MARGIN:-_MARGIN, _MARGIN:-_MARGIN]
            values = np.clip(0.5 + core / 3.0, 0.0, 1.0) * 1600.0 + 200.0
            width = min(_CHUNK, grid.width - k * _CHUNK)
            dst.write(values[:, :width].astype(np.uint16), 1,
                      window=Window(k * _CHUNK, 0, width, grid.height))  # fmt: skip


def _write_dem(path: Path, models: list[RpcModel]) -> None:
    """Flat ground at :data:`HEIGHT_M`, every 0.0005 degree (about 50 m), over the row."""
    lon, lat = _footprints(models)
    west, east = float(lon.min()) - 0.01, float(lon.max()) + 0.01
    south, north = float(lat.min()) - 0.01, float(lat.max()) + 0.01
    step = 0.0005
    width, height = math.ceil((east - west) / step), math.ceil((north - south) / step)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=1,
                       dtype="float32", crs="EPSG:4326",
                       transform=from_origin(west, north, step, step)) as dst:  # fmt: skip
        dst.write(np.full((1, height, width), HEIGHT_M, np.float32))


def _write_image(
    path: Path, ortho: rasterio.DatasetReader, grid: _Grid, true: RpcModel, vendor: RpcModel
) -> None:
    """What ``true`` sees of the orthophoto's ground, delivered with ``vendor``'s RPC.

    The ground position is projected exactly every 16 pixels and interpolated between (the
    models are smooth); the orthophoto is read only where the image looks."""
    import cv2  # noqa: PLC0415

    side = round(2 * true.line_scale)
    nodes = np.linspace(0.0, side - 1.0, side // 16 + 1)
    line, samp = (a.ravel() for a in np.meshgrid(nodes, nodes, indexing="ij"))
    g = true.image_to_ground(line, samp, np.full(line.size, HEIGHT_M))
    x, y = warp(CRS.from_epsg(4326), grid.crs, g.lon.tolist(), g.lat.tolist())
    t = grid.transform  # north up, no rotation
    col, row = (np.asarray(x) - t.c) / t.a, (np.asarray(y) - t.f) / t.e
    c0, r0 = int(np.floor(col.min())) - 2, int(np.floor(row.min())) - 2
    c1, r1 = int(np.ceil(col.max())) + 3, int(np.ceil(row.max())) + 3
    window = Window(c0, r0, c1 - c0, r1 - r0)
    src = ortho.read(1, window=window, out_dtype="float32")
    # The orthophoto's pixel (c, r) is centred at c + 0.5, r + 0.5 of its transform.
    cols = upsample_nodes(col - c0 - 0.5, nodes, side)
    rows = upsample_nodes(row - r0 - 0.5, nodes, side)
    data = np.asarray(cv2.remap(src, cols, rows, cv2.INTER_LINEAR), np.float32)
    noise = np.random.default_rng(int(true.lon_off * 1e6)).standard_normal(data.shape, np.float32)
    data += 4.0 * noise  # the sensor's
    out = np.clip(data, 0, 65535).astype(np.uint16)
    with rasterio.open(path, "w", driver="GTiff", width=side, height=side, count=1,
                       dtype="uint16", tiled=True, blockxsize=512, blockysize=512,
                       compress="deflate", predictor=2, num_threads="ALL_CPUS",
                       rpcs=RPC.from_gdal(rpc_to_gdal_metadata(vendor))) as dst:  # fmt: skip
        dst.write(out, 1)


# ----------------------------------------------------------------------------- run


#: A call of the coordinator's API: ``api(path)`` GETs, ``api(path, body)`` POSTs JSON,
#: ``api(path, method="DELETE")`` deletes.
Api = Callable[..., Any]


def http(url: str) -> Api:
    """The JSON API of the coordinator at ``url`` (http or https only). A refusal (4xx)
    is a ValueError with the API's reason; a server error (5xx) an OSError, as an
    unreachable coordinator is: :func:`follow` waits those out."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"{url}: give the coordinator's http:// or https:// address")
    base = url.rstrip("/")

    def call(path: str, body: dict[str, Any] | None = None, *, method: str | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        headers = {"content-type": "application/json"}
        req = urllib.request.Request(base + path, data, headers,  # noqa: S310 (scheme checked)
                                     method=method)  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as exc:  # the API's reason, which a user can act on
            detail = exc.read(64_000).decode(errors="replace")
            text = f"{req.get_method()} {path}: {exc.code} {exc.reason}: {detail}"
            raise (OSError if exc.code >= 500 else ValueError)(text) from None

    return call


def retrying(api: Api, poll_s: float, sleep: Callable[[float], None] = time.sleep) -> Api:
    """``api``, a call that cannot reach the coordinator (an OSError) tried again a poll
    later, up to :data:`MAX_FAILED_POLLS` times in a row."""

    def call(*args: Any) -> Any:
        for _ in range(MAX_FAILED_POLLS):
            try:
                return api(*args)
            except OSError:  # unreachable for a moment
                sleep(poll_s)
        return api(*args)

    return call


def follow(
    api: Api,
    mission: dict[str, Any],
    *,
    poll_s: float = 1.0,
    timeout_s: float = 24 * 3600.0,
    output: Path | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Submit ``mission``, follow its job to its end; the job's last status, with
    ``timeline``: for each image, the seconds from submission when it was first seen at
    each stage (``stage:0`` for the first ...) and in each state (``succeeded`` ...), and,
    with the mission's ``output`` folder, when its provisional export was first seen
    (``provisional``: a joint mission's early result, until its final export)."""
    t0 = clock()
    job_id: str = api("/missions", mission)["job_id"]
    timeline: dict[str, dict[str, float]] = {}
    get = retrying(api, poll_s, sleep)
    while True:
        job: dict[str, Any] = get(f"/jobs/{job_id}")
        now = round(clock() - t0, 1)
        for image in job["images"]:
            name = image["name"]
            seen = timeline.setdefault(name, {})
            for key in (f"stage:{image['stage']}", image["state"]):
                seen.setdefault(key, now)
            if (  # until it ends: after that a first sight would be late anyway
                output is not None
                and not seen.keys() & {"provisional", "succeeded", "failed"}
                and (output / job_id / name / PROVISIONAL / f"{name}_qa.json").exists()
            ):
                seen["provisional"] = now
        if job["state"] not in JOB_ACTIVE:
            return job | {"timeline": timeline, "seconds": now}
        if now > timeout_s:
            raise TimeoutError(f"job {job_id} still {job['state']} after {now:.0f} s")
        sleep(poll_s)


def check(  # noqa: PLR0917 (the job, and what it is held to)
    job: dict[str, Any],
    output: Path,
    truth: Path | None,
    target_m: float,
    joint: bool = False,
    slack_s: float = EARLY_SLACK_S,
) -> dict[str, Any]:
    """What the gate asks of a finished ``job`` whose mission wrote to ``output`` (the
    mission's output folder): every image succeeded, with its QA JSON and corrected RPC.
    With ``truth`` (the make step's models), the 90th percentile over each image of its
    delivered and its corrected RPC's distance from the truth (pixels of 1 m, so metres:
    the image's CE90), and the gate also asks that every corrected one be within the
    mission's accuracy target, ``target_m``. In a ``joint`` mission each image must also
    have been exported as it passed (Lior, 13 Dec): its provisional export seen no later
    than ``slack_s`` after its register task ended, before the block was solved."""
    folder = output / job["job_id"]
    images: dict[str, dict[str, Any]] = {}
    for image in job["images"]:
        name = image["name"]
        qa_path = folder / name / f"{name}_qa.json"
        rpb = folder / name / f"{name}.RPB"
        row: dict[str, Any] = {"state": image["state"], "qa": qa_path.is_file(),
                               "rpc": rpb.is_file()}  # fmt: skip
        if row["qa"]:
            qa = json.loads(qa_path.read_text())
            row["grade"] = qa.get("grade")
        if truth is not None and row["rpc"]:
            true = parse_rpb((truth / f"{name}.RPB").read_text())
            vendor = parse_rpb((truth / f"{name}.vendor.RPB").read_text())
            row["before_p90_m"] = round(_error_p90(true, vendor), 3)
            row["error_p90_m"] = round(_error_p90(true, parse_rpb(rpb.read_text())), 3)
        images[name] = row
    timeline = job["timeline"]
    exports = sorted(t["succeeded"] for t in timeline.values() if "succeeded" in t)
    errors = [r["error_p90_m"] for r in images.values() if "error_p90_m" in r]
    early = sorted(t["provisional"] for t in timeline.values() if "provisional" in t)
    # (none seen at all: was the output folder watched? see follow's ``output``)
    late = [n for n in images if not _early(timeline.get(n, {}), slack_s)] if joint else []
    passed = (
        not late
        and job["state"] == "done"
        and all(r["state"] == "succeeded" and r["qa"] and r["rpc"] for r in images.values())
        and all(e <= target_m for e in errors)
    )
    return {
        "job_id": job["job_id"],
        "passed": passed,
        "state": job["state"],
        "images": len(images),
        "succeeded": sum(r["state"] == "succeeded" for r in images.values()),
        "seconds": job["seconds"],
        "first_export_s": exports[0] if exports else None,
        "last_export_s": exports[-1] if exports else None,
        "first_provisional_s": early[0] if early else None,
        "last_provisional_s": early[-1] if early else None,
        "not_early": late,
        "grades": dict(sorted(Counter(str(r.get("grade")) for r in images.values()).items())),
        "target_ce90_m": target_m,
        "worst_error_p90_m": max(errors, default=None),
        "per_image": {n: r | {"timeline": timeline.get(n, {})} for n, r in images.items()},
    }


def _early(seen: dict[str, float], slack_s: float) -> bool:
    """Whether an image's provisional export was seen within ``slack_s`` of its register
    task's end: when it was first seen past its first stage, or ended."""
    if "provisional" not in seen:
        return False
    past = [t for k, t in seen.items() if k.startswith("stage:") and k != "stage:0"]
    past += [seen[k] for k in ("succeeded", "failed") if k in seen]
    return bool(past) and seen["provisional"] <= min(past) + slack_s


def _error_p90(true: RpcModel, corrected: RpcModel) -> float:
    """The 90th percentile, over a grid of the image, of the distance in pixels between
    where ``true`` and ``corrected`` put the same ground points (at :data:`HEIGHT_M`)."""
    n = 2.0 * true.line_scale
    t = np.linspace(0.02 * n, 0.98 * n, 21)
    return float(np.percentile(apart_px(true, corrected, t, t, HEIGHT_M), 90))


def apart_px(
    one: RpcModel, other: RpcModel, lines: np.ndarray, samps: np.ndarray, height: float
) -> np.ndarray:
    """Over the grid of ``lines`` by ``samps`` of ``one``'s image at ``height``, the
    distance in pixels between where ``one`` and ``other`` put the same ground point."""
    line, samp = (a.ravel() for a in np.meshgrid(lines, samps, indexing="ij"))
    h = np.full(line.size, height)
    g = one.image_to_ground(line, samp, h)
    cl, cs = other.ground_to_image(g.lon, g.lat, h)
    distance: np.ndarray = np.hypot(cl - line, cs - samp)
    return distance


def summary(report: dict[str, Any]) -> str:
    """The report's totals as a Markdown table (for a CI run's summary page)."""
    keys = ("passed", "state", "images", "succeeded", "seconds", "first_provisional_s",
            "last_provisional_s", "first_export_s", "last_export_s", "grades",
            "target_ce90_m", "worst_error_p90_m")  # fmt: skip
    return "| gate | |\n|---|---|\n" + "".join(f"| {k} | {report[k]} |\n" for k in keys)
