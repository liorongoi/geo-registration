"""Missions: storage roots, the mission spec, and workers running it end to end."""

from __future__ import annotations

import dataclasses
import json
import shutil
import threading
import warnings
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
import pytest
import rasterio
import rasterio.warp
from fastapi.testclient import TestClient
from pydantic import ValidationError
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin
from tests.unit.test_restricted import pages_marked

from georeg import cli
from georeg.audit import AuditLog, FileAuditLog, MemoryAuditLog
from georeg.compute import select_device
from georeg.coordinator.api import create_app, missing_files
from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import TargetGrid, orthorectify
from georeg.geometry.ortho_export import write_ortho
from georeg.geometry.rpc import RpcModel
from georeg.geometry.synthetic import (
    SMALL_SCENE,
    ground_points,
    open_rpc_image,
    scene_model,
    texture,
)
from georeg.jobs import (
    ImageState,
    JobState,
    MemoryOrchestrator,
    Orchestrator,
    PermanentTaskError,
    Resource,
    TaskCancelledError,
    TaskContext,
    Worker,
    registration,
)
from georeg.jobs import joint as joint_mod
from georeg.jobs import mission as mission_mod
from georeg.jobs.mission import (
    ADJUST,
    EXPORT,
    FETCH,
    MATCH,
    REGISTER,
    Ground,
    Mission,
    MissionImage,
)
from georeg.jobs.model import MAX_IMAGES, MAX_TASKS, JobFullError, Lease
from georeg.jobs.registration import MissionTasks, _device, bands_question, native_rpc
from georeg.jobs.storage import StorageError, StorageRoots, normalize, split
from georeg.pairs import PairTies
from georeg.parsers.rpc import RpcFormatError, open_image, read_rpc, rpc_to_text
from georeg.parsers.rpc_write import RpcFormat, rpc_to_rpb
from georeg.pipeline import RegisterParams, TiePoints
from georeg.qa.grade import NOT_CHECKED, Grade
from georeg.qa.metrics import CE90_PER_SIGMA, LE90_PER_SIGMA
from georeg.settings import MemorySettings, Settings, SettingsStore

# End-to-end runs: the coverage job runs these with compiled kernels (see ci.yml).
pytestmark = pytest.mark.e2e

# ------------------------------------------------------------------------ storage roots


def test_stored_paths_have_one_form() -> None:
    assert split("inputs:a/b/c.tif") == ("inputs", "a/b/c.tif")
    assert normalize("inputs:a\\b\\c.tif") == "inputs:a/b/c.tif"  # typed on Windows
    assert normalize("in_2-x:שלום/תמונה.tif") == "in_2-x:שלום/תמונה.tif"


@pytest.mark.parametrize(
    "bad",
    [
        "a/b.tif",  # no root
        "Inputs:a.tif",  # root names are lower case
        "inputs:",
        "inputs:../etc/passwd",
        "inputs:a/../../b",
        "inputs:a//b",
        "inputs:./a",
        "inputs:/etc/passwd",
        "inputs:\\\\server\\share\\a",
        "inputs:C:\\a.tif",
        "inputs:c:a.tif",
        "inputs:a\nb",
        "inputs:x/D:/secret/f.tif",  # another drive, on Windows
        "inputs:a/C:Windows/win.ini",
        "inputs:a.tif:stream",  # an NTFS stream
        "inputs:a /b.tif",  # Windows drops the space
        "inputs:a./b.tif",
        "inputs:" + "a" * 5000,
    ],
)
def test_stored_paths_cannot_leave_their_root(bad: str) -> None:
    with pytest.raises(StorageError):
        normalize(bad)


def test_roots_resolve_and_store(tmp_path: Path) -> None:
    roots = StorageRoots({"inputs": tmp_path / "in", "deep": tmp_path / "in" / "deep"})
    assert roots.resolve("inputs:a/b.tif") == tmp_path / "in" / "a" / "b.tif"
    assert roots.store(tmp_path / "in" / "a" / "b.tif") == "inputs:a/b.tif"
    assert roots.store(tmp_path / "in" / "deep" / "x.tif") == "deep:x.tif"  # the closest
    assert roots.names == ("inputs", "deep")
    with pytest.raises(StorageError, match=r"no storage root 'outputs'.*deep, inputs"):
        roots.resolve("outputs:a.tif")
    with pytest.raises(StorageError, match="under no storage root"):
        roots.store(tmp_path / "elsewhere.tif")
    with pytest.raises(StorageError, match="under no storage root"):
        roots.store(tmp_path / "in")  # a root itself is no file under it


def test_stored_paths_resolve_after_the_roots_are_remapped(tmp_path: Path) -> None:
    """The Phase 6 migration tool moves a site's data and remaps the roots: every stored
    path resolves to the same file in its new place (plan, Phase 2)."""
    old = StorageRoots({"inputs": tmp_path / "old" / "share", "outputs": tmp_path / "old_out"})
    files = ["a.tif", "scenes/2026/b.NTF", "שלום/c.tif", "deep/er/d e.tif"]
    stored = []
    for rel in files:
        path = old.resolve(f"inputs:{rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel, encoding="utf-8")
        stored.append(old.store(path))
    shutil.move(tmp_path / "old" / "share", tmp_path / "moved")
    new = StorageRoots({"inputs": tmp_path / "moved", "outputs": tmp_path / "out"})
    assert [new.resolve(s).read_text(encoding="utf-8") for s in stored] == files
    # A Windows node maps the same names to its own folders.
    win = PureWindowsPath("\\\\server\\share")
    assert win.joinpath(*Path(split(stored[1])[1]).parts) == PureWindowsPath(
        "\\\\server\\share\\scenes\\2026\\b.NTF"
    )


def test_roots_are_checked(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="root name"):
        StorageRoots({"In": tmp_path})
    with pytest.raises(StorageError, match="absolute"):
        StorageRoots({"inputs": "relative/folder"})
    assert StorageRoots.parse([f"inputs={tmp_path}"]).resolve("inputs:x") == tmp_path / "x"
    with pytest.raises(StorageError, match="name=folder"):
        StorageRoots.parse(["inputs"])
    with pytest.raises(StorageError, match="twice"):
        StorageRoots.parse([f"a={tmp_path}", f"a={tmp_path}"])


# ---------------------------------------------------------------------------- missions


def _mission(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "owner": "ana",
        "images": [{"path": "inputs:eo.tif"}],
        "ortho": "refs:ortho.tif",
        "dem": ["height:dem.tif"],
        "output": "outputs:runs",
        "vendor_ce90_m": 10,
    }
    return base | kw


def test_a_mission_becomes_a_job() -> None:
    m = Mission.model_validate(_mission(
        images=[{"path": "inputs:a/eo1.tif"}, {"path": "inputs:b/eo1.tif", "name": "eo1-b"},
                {"path": "inputs:eo2.ntf", "vendor_ce90_m": 5, "eros_c": True}]))  # fmt: skip
    spec = m.job_spec()
    assert spec.owner == "ana"
    assert [i.name for i in spec.images] == ["eo1", "eo1-b", "eo2"]
    stages = [(s.kind, s.resource, s.whole_job) for s in spec.images[0].stages]
    # Several images: adjusted together by default (SRS FR-ENG-003).
    assert stages == [(REGISTER, Resource.GPU_PREFERRED, False), (ADJUST, Resource.CPU, True),
                      (EXPORT, Resource.CPU, True)]  # fmt: skip
    assert m.joint
    assert Mission.model_validate_json(spec.payload) == m
    assert m.vendor_ce90(m.image("eo1")) == 10.0
    assert m.vendor_ce90(m.image("eo2")) == 5.0
    assert m.target_ce90_m == 3.0
    with pytest.raises(KeyError, match="no image x"):
        m.image("x")
    for route, where in (("cpu", Resource.CPU), ("gpu", Resource.GPU),
                         ("auto", Resource.GPU_PREFERRED)):  # fmt: skip
        spec = Mission.model_validate(_mission(route=route)).job_spec()
        assert spec.images[0].stages[0].resource is where
    one = Mission.model_validate(_mission())  # one image: nothing to adjust it with
    assert not one.joint
    assert [s.kind for s in one.job_spec().images[0].stages] == [REGISTER, EXPORT]
    alone = m.model_copy(update={"adjustment": "image"})
    assert not alone.joint
    assert Mission.model_validate(_mission(adjustment="joint")).joint


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"images": []}, "at least 1"),
        ({"images": [{"path": "inputs:a/x.tif"}, {"path": "inputs:b/X.tif"}]}, "unique"),
        ({"images": [{"path": "inputs:a.tif", "name": "a:b"}]}, "pattern"),
        ({"images": [{"path": "inputs:a#1.tif"}]}, "pattern"),
        ({"images": [{"path": "inputs:a.tif", "name": "a."}]}, "pattern"),
        ({"images": [{"path": "inputs:scenes/CON.tif"}]}, "Windows reserves"),
        ({"images": [{"path": "inputs:a.tif", "name": "lpt1.x"}]}, "Windows reserves"),
        ({"vendor_ce90_m": None}, "vendor_ce90_m"),
        ({"vendor_ce90_m": float("nan")}, "finite"),
        ({"target_ce90_m": 2}, "greater than or equal"),
        ({"target_ce90_m": 11}, "less than or equal"),
        ({"ortho": "refs:../x.tif"}, "'..' parts"),
        ({"route": "tpu"}, "route"),
        ({"adjustment": "bundle"}, "adjustment"),
        ({"matcher": "Robust Matcher"}, "pattern"),
        ({"extra": 1}, "Extra inputs"),
        ({"owner": "a\nb"}, "pattern"),
    ],
)
def test_missions_are_checked(change: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        Mission.model_validate(_mission(**change))


def test_a_mission_is_queued_only_with_dem_tiles() -> None:
    # Left out, the coordinator takes them from the height share (test_mission_heights).
    with pytest.raises(ValueError, match="no DEM tiles"):
        Mission.model_validate(_mission(dem=[])).job_spec()


# --------------------------------------------------------------- running a mission

MODEL = scene_model(scene=SMALL_SCENE)
#: The vendor RPC is off by +3 lines and -2 samples (as in test_pipeline).
BIASED = dataclasses.replace(MODEL, line_off=MODEL.line_off + 3.0, samp_off=MODEL.samp_off - 2.0)
DEM_T = from_origin(35.20, 31.78, 0.0005, 0.0005)
_lon = DEM_T.c + (np.arange(40) + 0.5) * DEM_T.a
_lat = DEM_T.f + (np.arange(40) + 0.5) * DEM_T.e
DEM = 400.0 + 10000.0 * (_lon[np.newaxis, :] - 35.21) + 5000.0 * (_lat[:, np.newaxis] - 31.77)
PARAMS = RegisterParams(tile_px=512, block_px=128, block_spacing_px=400, buffer_m=20.0)


@pytest.fixture(scope="module")
def share(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A storage share: ``inputs/`` (the image with the biased RPC embedded, and a copy
    with it in an ``.RPB`` sidecar), ``refs/ortho.tif`` made with the true RPC,
    ``height/dem.tif``."""
    root = tmp_path_factory.mktemp("share")
    for d in ("inputs", "refs", "height", "outputs"):
        (root / d).mkdir()
    data = (1000.0 + 400.0 * texture((1000, 1000), seed=5)).astype(np.float32)
    open_rpc_image(root / "true.tif", MODEL, data[np.newaxis]).close()
    open_rpc_image(root / "inputs" / "eo.tif", BIASED, data[np.newaxis]).close()
    with (
        warnings.catch_warnings(action="ignore", category=NotGeoreferencedWarning),
        rasterio.open(root / "inputs" / "side.tif", "w", driver="GTiff", width=1000,
                      height=1000, count=1, dtype="float32") as dst,
    ):  # fmt: skip
        dst.write(data, 1)
    (root / "inputs" / "side.RPB").write_text(rpc_to_rpb(BIASED))
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), CRS.from_epsg(32636), [35.21], [31.77])
    grid = TargetGrid(CRS.from_epsg(32636), from_origin(x[0] - 600, y[0] + 600, 1.0, 1.0),
                      1200, 1200)  # fmt: skip
    heights = HeightService.from_dem(Grid(DEM.astype(np.float32), DEM_T), None)
    with open_image(root / "true.tif") as src:
        ortho = orthorectify(src, MODEL, heights, grid)
    with rasterio.open(root / "refs" / "ortho.tif", "w", driver="GTiff", width=1200,
                       height=1200, count=1, dtype="float32", crs=grid.crs,
                       transform=grid.transform, nodata=np.nan) as dst:  # fmt: skip
        dst.write(ortho.values, 1)
    with rasterio.open(root / "height" / "dem.tif", "w", driver="GTiff", width=40, height=40,
                       count=1, dtype="float32", crs="EPSG:4326",
                       transform=DEM_T) as dst:  # fmt: skip
        dst.write(DEM.astype(np.float32), 1)
    return root


@pytest.fixture
def roots(share: Path, tmp_path: Path) -> StorageRoots:
    """The share's roots, with a fresh output folder for each test."""
    names = ("inputs", "refs", "height")
    return StorageRoots({n: share / n for n in names} | {"outputs": tmp_path / "out"})


@pytest.fixture(autouse=True)
def _test_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workers use the test scene's tile and block layout."""
    monkeypatch.setattr("georeg.jobs.registration.RegisterParams",
                        lambda **kw: dataclasses.replace(PARAMS, **kw))  # fmt: skip


def _run(q: Orchestrator, tasks: MissionTasks) -> None:
    """Run every ready task with one worker of each kind until none is left."""
    workers = [Worker(q, f"w-{r}", r, tasks.handlers()) for r in (Resource.GPU, Resource.CPU)]
    while any(w.run_once() for w in workers):
        pass
    for w in workers:
        w.close()


#: The image with its RPC embedded, alone: enough for the orthophoto's tests (each image is
#: a full registration, slow in the coverage run, where kernels run in plain Python).
EO_ONLY = ({"path": "inputs:eo.tif"},)


def _submit(q: Orchestrator, roots: StorageRoots, **kw: Any) -> str:
    roots.folder("outputs").mkdir(exist_ok=True)
    images = [{"path": "inputs:eo.tif"}, {"path": "inputs:side.tif", "name": "side"}]
    m = Mission.model_validate(_mission(images=images, route="cpu", matcher="sift",
                                        adjustment="image") | kw)  # fmt: skip
    return q.submit(m.job_spec())


def _assert_corrected(path: Path, share: Path) -> None:
    """The written ``.RPB`` projects like the true model: the bias is in it. (Read by GDAL,
    as the sidecar of a copy of the image.)"""
    image = path.with_suffix(".tif")
    shutil.copyfile(share / "inputs" / "side.tif", image)
    model = read_rpc(image)
    image.unlink()
    _assert_model(model)


def _assert_model(model: RpcModel) -> None:
    lon, lat, h = ground_points(MODEL, 200)
    got, want = model.ground_to_image(lon, lat, h), MODEL.ground_to_image(lon, lat, h)
    assert np.hypot(got[0] - want[0], got[1] - want[1]).max() < 0.1


def test_a_mission_runs_end_to_end(roots: StorageRoots, share: Path, tmp_path: Path) -> None:
    q = MemoryOrchestrator()
    job_id = _submit(q, roots)
    audit = FileAuditLog(tmp_path / "audit.jsonl")
    _run(q, MissionTasks(q, roots, audit))
    status = q.status(job_id)
    assert status.state is JobState.DONE
    graded = {e.subject["image"]: e.detail for e in audit.entries(action="image.graded")}
    assert graded["eo"]["grade"] == "A"
    assert graded["eo"]["matcher"] == "sift"
    exported = {e.subject["image"]: e.detail for e in audit.entries(action="image.exported")}
    assert exported["eo"] == {"grade": "A", "rpc": True, "ortho": False, "report": True}
    assert {e.subject["job_id"] for e in audit.entries()} == {job_id}
    assert [i.state for i in status.images] == [ImageState.SUCCEEDED] * 2
    out = roots.resolve("outputs:runs") / job_id
    assert sorted(p.name for p in out.iterdir()) == ["eo", "side"]  # the work folder is gone
    # Embedded RPC: the standard .RPB carries the corrected RPC.
    qa = json.loads((out / "eo" / "eo_qa.json").read_text())
    assert (qa["grade"], qa["verified"], qa["matcher"]) == ("A", True, "sift")
    # The audit log's head is anchored in the report and in the job's events, and found.
    assert audit.anchors()[qa["audit"]["head"]] == f"job {job_id} eo"
    assert audit.verify().anchors == 2
    assert qa["bias"]["line"][0] == pytest.approx(-3.0, abs=0.05)
    assert qa["rpc_out"]["native"] is None
    assert qa["rpc_out"]["rpb"]["path"] == f"outputs:runs/{job_id}/eo/eo.RPB"
    # ... and a copy of the image carries it inside, as the supplier delivered it.
    assert qa["rpc_out"]["image"]["path"] == f"outputs:runs/{job_id}/eo/eo.tif"
    assert qa["rpc_out"]["image"]["format"] == "geotiff"
    _assert_model(read_rpc(out / "eo" / "eo.tif"))
    with open_image(out / "eo" / "eo.tif") as copy, open_image(share / "inputs" / "eo.tif") as src:
        assert np.array_equal(copy.read(), src.read())  # every pixel as it was
    assert qa["job"]["image"] == "inputs:eo.tif"
    assert qa["job"]["owner"] == "ana"
    assert qa["job"]["engine"].startswith("georeg ")
    assert qa["job"]["licence"] is None  # none given, none in the supplier's files
    _assert_corrected(out / "eo" / "eo.RPB", share)
    # An .RPB sidecar: written once, under the supplier's name, as both.
    side = json.loads((out / "side" / "side_qa.json").read_text())
    assert side["rpc_out"]["native"] == side["rpc_out"]["rpb"]
    assert side["rpc_out"]["native"]["format"] == "rpb"
    assert side["rpc_out"]["image"] is None  # a sidecar RPC: no image copy
    assert qa["ortho_out"] is None  # not asked for
    assert sorted(p.name for p in (out / "side").iterdir()) == ["side.RPB", "side_qa.json",
                                                              "side_report.pdf"]  # fmt: skip
    _assert_corrected(out / "side" / "side.RPB", share)
    assert any("eo: graded A, CE90" in e and "(cpu route, sift)" in e for e in status.events)


def test_images_are_matched_in_tile_batches_when_the_coordinator_asks() -> None:
    m = Mission.model_validate(_mission(match_batches=4))
    stages = m.job_spec().images[0].stages
    assert [(s.kind, s.tasks) for s in stages] == [(MATCH, 4), (REGISTER, 1), (EXPORT, 1)]
    assert stages[0].resource is stages[1].resource is Resource.GPU_PREFERRED
    # Not split: no orthophoto, an AOI, or a fit to the GCPs alone.
    for kw in ({"ortho": None, "images": [{"path": "inputs:a.tif"}, {"path": "inputs:b.tif"}]},
               {"aoi": {"areas": [_area("a", 35.2, 31.7, 35.3, 31.8)]}},
               {"gcps": {"path": "inputs:g.csv", "mode": "only"}}):  # fmt: skip
        split = Mission.model_validate(_mission(match_batches=4) | kw)
        assert split.match_batches_of() == 1
        assert MATCH not in [s.kind for s in split.job_spec().images[0].stages]
        assert "match_batches" not in split.job_spec().payload
    with_auto = _mission(match_batches=4, gcps={"path": "inputs:g.csv"})
    assert Mission.model_validate(with_auto).match_batches_of() == 4
    # Within the job's task limit.
    many = [{"path": f"inputs:{i}.tif"} for i in range(MAX_IMAGES)]
    big = Mission.model_validate(_mission(images=many, adjustment="image", match_batches=256))
    assert big.match_batches_of() == 8  # with register and export: 10 tasks an image
    unfetched = big.model_copy(update={"dem": ()}).job_spec(fetch=True)  # one more: the fetch
    assert [s.tasks for s in unfetched.images[0].stages] == [1, 7, 1, 1]
    assert Mission.model_validate_json(unfetched.payload).match_batches_of() == 7
    assert sum(s.tasks for i in big.job_spec().images for s in i.stages) <= MAX_TASKS
    with pytest.raises(ValidationError, match="less than or equal"):
        Mission.model_validate(_mission(match_batches=257))
    # Unsplit, the payload leaves the field out: a worker of the version before reads it.
    assert "match_batches" not in Mission.model_validate(_mission()).job_spec().payload
    assert '"match_batches":4' in m.job_spec().payload


def test_tile_batches_on_several_machines_give_the_single_task_result(
    roots: StorageRoots, tmp_path: Path
) -> None:
    """The Phase 5 gate in a mission: an image's tile batches run by workers on three
    machines, joined for one fit, give the result of one register task."""
    q = MemoryOrchestrator()
    whole = _submit(q, roots, images=EO_ONLY)
    split = _submit(q, roots, images=EO_ONLY, match_batches=3)
    audit = MemoryAuditLog()
    tasks = MissionTasks(q, roots, audit)
    workers = [Worker(q, f"m{i}/cpu", Resource.CPU, tasks.handlers()) for i in range(3)]
    ran: list[str] = []
    while True:  # round robin: each machine takes the next ready task
        took = [w.name for w in workers if w.run_once()]
        ran += took
        if not took:
            break
    for w in workers:
        w.close()
    for job_id in (whole, split):
        assert q.status(job_id).state is JobState.DONE
    [image] = q.status(split).images
    assert image.tasks_total == 5  # three tile batches, register, export
    assert len(set(ran)) == 3
    out = roots.resolve("outputs:runs")
    qa = {j: json.loads((out / j / "eo" / "eo_qa.json").read_text()) for j in (whole, split)}
    assert qa[split]["bias"] == qa[whole]["bias"]
    assert qa[split]["tie_points"] == qa[whole]["tie_points"]
    assert qa[split]["grade"] == qa[whole]["grade"] == "A"
    assert sorted(p.name for p in (out / split).iterdir()) == ["eo"]  # the tie points went


def test_a_tile_batch_task_of_an_unsplit_mission_fails_for_good(roots: StorageRoots) -> None:
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, images=EO_ONLY, aoi={"areas": [_area("a", 35.2, 31.7, 35.3,
                                                                     31.8)]})  # fmt: skip
    lease = Lease("t", job_id, "eo@a", 0, MATCH, 0, Resource.CPU, "w", 0.0, 1, 60.0)
    with pytest.raises(PermanentTaskError, match="not matched in tile batches"):
        MissionTasks(q, roots).match(TaskContext(lease, Resource.CPU))


def test_a_joint_mission(roots: StorageRoots, share: Path) -> None:
    """Two images of one ground, adjusted together: tie points between them join their
    control, and each correction is checked and graded as an image's own fit is."""
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, adjustment=None)  # two images: joint by default
    _run(q, MissionTasks(q, roots))
    status = q.status(job_id)
    assert [i.state for i in status.images] == [ImageState.SUCCEEDED] * 2
    out = roots.resolve("outputs:runs") / job_id
    for name in ("eo", "side"):
        qa = json.loads((out / name / f"{name}_qa.json").read_text())
        adj = qa["adjustment"]
        assert (adj["mode"], adj["images"], adj["converged"]) == ("joint", 2, True)
        assert adj["tie_points"] > 100
        assert adj["own_fit"]["grade"] == "A"
        assert (qa["grade"], qa["verified"]) == ("A", True)
        assert qa["bias"]["line"][0] == pytest.approx(-3.0, abs=0.05)
        assert qa["bias"]["samp"][0] == pytest.approx(2.0, abs=0.05)
    _assert_corrected(out / "side" / "side.RPB", share)
    assert any("eo: graded A (joint)" in e for e in status.events)


def test_a_joint_missions_images_are_exported_before_the_block_is_solved(
    roots: StorageRoots, share: Path
) -> None:
    """Each image's own fit is exported to its provisional folder as soon as it is graded
    (Lior, 13 Dec); the final export, once the block is solved, removes that folder."""
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, adjustment="joint")
    out = roots.resolve("outputs:runs") / job_id
    worker = Worker(q, "w-cpu", Resource.CPU, MissionTasks(q, roots).handlers())
    seen: set[str] = set()
    while worker.run_once():
        for name in ("eo", "side"):
            early = out / name / "provisional"
            if (early / f"{name}_qa.json").exists():
                qa = json.loads((early / f"{name}_qa.json").read_text())
                assert (qa["provisional"], qa["adjustment"]["mode"]) == (True, "image")
                assert (early / f"{name}.RPB").exists()
                assert not (early / f"{name}.tif").exists()  # the copy: final only
                assert not (out / name / f"{name}_qa.json").exists()
                seen.add(name)
    worker.close()
    assert seen == {"eo", "side"}
    for name in ("eo", "side"):
        assert not (out / name / "provisional").exists()
        qa = json.loads((out / name / f"{name}_qa.json").read_text())
        assert "provisional" not in qa
        assert qa["adjustment"]["mode"] == "joint"
    assert (out / "eo" / "eo.tif").exists()
    _assert_corrected(out / "side" / "side.RPB", share)


def test_a_late_provisional_export_is_skipped(roots: StorageRoots) -> None:
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, adjustment="joint")
    tasks = MissionTasks(q, roots)
    _run(q, tasks)
    out = roots.resolve("outputs:runs") / job_id / "eo"
    lease = Lease("t", job_id, "eo", 0, "register", 0, Resource.CPU, "w", 0.0, 1, 60.0)
    tasks.provisional(TaskContext(lease, Resource.CPU), tasks.mission(job_id))
    assert not (out / "provisional").exists()  # the final export is out


def test_a_failed_provisional_export_is_only_logged(
    roots: StorageRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    q = MemoryOrchestrator()
    tasks = MissionTasks(q, roots)
    job_id = _submit(q, roots, adjustment="joint")
    real = tasks._write_rpcs

    def away(ctx: TaskContext, *args: Any, **kw: Any) -> dict[str, Any]:
        if ctx.lease.kind == "register":
            raise OSError("the share is away")
        return real(ctx, *args, **kw)

    monkeypatch.setattr(tasks, "_write_rpcs", away)
    _run(q, tasks)
    status = q.status(job_id)
    assert [i.state for i in status.images] == [ImageState.SUCCEEDED] * 2
    assert any("eo: no provisional export (the share is away)" in e for e in status.events)
    assert (roots.resolve("outputs:runs") / job_id / "eo" / "eo.RPB").exists()


def test_a_mission_with_no_orthophoto(roots: StorageRoots) -> None:
    """With no orthophoto the images are adjusted to each other alone: graded C at best,
    marked as not checked against an orthophoto, and their RPCs still corrected."""
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, adjustment=None, ortho=None)
    _run(q, MissionTasks(q, roots))
    assert [i.state for i in q.status(job_id).images] == [ImageState.SUCCEEDED] * 2
    out = roots.resolve("outputs:runs") / job_id
    for name in ("eo", "side"):
        qa = json.loads((out / name / f"{name}_qa.json").read_text())
        adj = qa["adjustment"]
        assert (adj["mode"], adj["relative"], adj["images"]) == ("joint", True, 2)
        assert adj["own_fit"]["grade"] == "F"
        assert adj["vendor_ce90_m"] == 10
        assert (qa["grade"], qa["verified"], qa["verifier"]) == ("C", False, None)
        assert NOT_CHECKED in qa["reasons"]
        assert qa["bias"]["shift_only"]
        assert qa["ce90_m"] < 1.0  # the two agree; both share the vendor's shift
        assert qa["tie_points"] > 100
        assert qa["rpc_out"]["rpb"] is not None
        assert qa["job"]["ortho"] is None


def test_an_image_tied_to_nothing_stays_unregistered(
    roots: StorageRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no orthophoto, an image that matched no other is graded F: no RPC is written."""
    monkeypatch.setattr(registration, "pair_grid", lambda *a: None)
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, adjustment="joint", ortho=None)
    _run(q, MissionTasks(q, roots))
    out = roots.resolve("outputs:runs") / job_id
    qa = json.loads((out / "eo" / "eo_qa.json").read_text())
    assert (qa["grade"], qa["rpc_out"], qa["adjustment"]["mode"]) == ("F", None, "image")
    assert NOT_CHECKED in qa["reasons"]
    assert any("tied to no other image of the block; it is not registered" in e
               for e in q.status(job_id).events)  # fmt: skip


def test_an_image_whose_ties_fell_away_stays_unregistered(
    roots: StorageRoots, share: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no orthophoto, a third image tied to neither of two tied images is in the solve
    (on its vendor prior alone) but is not graded from it: it stays F."""
    shutil.copyfile(share / "inputs" / "eo.tif", share / "inputs" / "far.tif")
    real = registration.pair_grid

    def grid(a: Any, b: Any, h: Any) -> Any:
        names = {Path(a.src.name).name, Path(b.src.name).name}
        return None if "far.tif" in names else real(a, b, h)

    monkeypatch.setattr(registration, "pair_grid", grid)
    q = MemoryOrchestrator()
    images = [{"path": "inputs:eo.tif"}, {"path": "inputs:side.tif"}, {"path": "inputs:far.tif"}]
    job_id = _submit(q, roots, adjustment=None, ortho=None, images=images)
    _run(q, MissionTasks(q, roots))
    out = roots.resolve("outputs:runs") / job_id
    grades = {n: json.loads((out / n / f"{n}_qa.json").read_text())["grade"]
              for n in ("eo", "side", "far")}  # fmt: skip
    assert grades == {"eo": "C", "side": "C", "far": "F"}
    assert any("far: tied to no other image" in e for e in q.status(job_id).events)


@pytest.mark.parametrize("kw", [{"images": [{"path": "inputs:eo.tif"}]},
                                {"adjustment": "image"}])  # fmt: skip
def test_a_mission_with_no_orthophoto_is_a_joint_one(kw: dict[str, Any]) -> None:
    two = [{"path": "inputs:eo.tif"}, {"path": "inputs:side.tif"}]
    with pytest.raises(ValidationError, match="without an orthophoto"):
        Mission.model_validate(_mission(ortho=None, images=two) | kw)
    m = Mission.model_validate(_mission(ortho=None, images=two))
    assert m.joint
    with pytest.raises(ValidationError, match="ortho"):  # left out: never by accident
        Mission.model_validate({k: v for k, v in _mission(images=two).items() if k != "ortho"})
    assert m.inputs() == ["inputs:eo.tif", "inputs:side.tif", "height:dem.tif"]


def _gcp_file(
    share: Path, name: str, n: int, *, bad: int | None = None, uses: dict[int, str] | None = None
) -> str:
    """A GCP file for image eo: ``n`` surveyed points measured through the true model,
    every other one a check point (or as ``uses`` says); point ``bad`` mis-clicked by 25
    pixels."""
    lon, lat, h = ground_points(MODEL, 4 * n, seed=11)
    line, samp = (v.tolist() for v in MODEL.ground_to_image(lon, lat, h))
    lon, lat, h = lon.tolist(), lat.tolist(), h.tolist()
    inside = [i for i, (li, sa) in enumerate(zip(line, samp, strict=True))
              if 50 < li < 950 and 50 < sa < 950][:n]  # fmt: skip
    rows = ["id,image,line,sample,lon,lat,height,source,accuracy_m,use"]
    for k, i in enumerate(inside):
        dl = 25.0 if k == bad else 0.0
        use = (uses or {}).get(k, "check" if k % 2 else "control")
        rows.append(f"g{k},eo,{line[i] + dl!r},{samp[i]!r},{lon[i]!r},{lat[i]!r},{h[i]!r},"
                    f"gnss,0.05,{use}")  # fmt: skip
    (share / "inputs" / name).write_text("\n".join(rows) + "\n")
    return f"inputs:{name}"


@pytest.mark.parametrize("mode", ["only", "with_auto"])
def test_a_mission_with_gcps(roots: StorageRoots, share: Path, mode: str) -> None:
    """The operator's control points correct the RPC (alone, or with the automatic tie
    points); the check points measure it; each point's residual is reported."""
    q = MemoryOrchestrator()
    # With the automatic tie points the fit sets a mis-clicked control point aside.
    bad = 2 if mode == "with_auto" else None
    gcps = {"path": _gcp_file(share, f"gcps_{mode}.csv", 10, bad=bad), "mode": mode}
    job_id = _submit(q, roots, images=list(EO_ONLY), gcps=gcps)
    _run(q, MissionTasks(q, roots))
    out = roots.resolve("outputs:runs") / job_id
    qa = json.loads((out / "eo" / "eo_qa.json").read_text())
    # Five control points alone cover too few cells of the scene's grid for A or B.
    assert (qa["grade"], qa["reasons"]) == (("C", ["coverage under minimum"]) if mode == "only"
                                            else ("A", []))  # fmt: skip
    assert qa["verified"]
    assert qa["bias"]["line"][0] == pytest.approx(-3.0, abs=0.05)
    assert qa["bias"]["samp"][0] == pytest.approx(2.0, abs=0.05)
    g = qa["gcps"]
    assert (g["control"], g["check"]) == (5, 5)
    assert g["check_ce90_m"] < 0.1
    assert [p["id"] for p in g["points"] if p["outlier"]] == ([] if bad is None else ["g2"])
    assert g["points"][2]["use"] == "control"
    if mode == "only":
        assert qa["tie_points"] == 5  # the control points alone
    else:
        assert qa["tie_points"] > 100
    _assert_corrected(out / "eo" / "eo.RPB", share)


@pytest.mark.parametrize(("control", "shift_only"), [(1, True), (3, False)])
def test_a_few_gcps_alone_fix_the_model_exactly(
    roots: StorageRoots, share: Path, control: int, shift_only: bool
) -> None:
    """One control point gives a shift, three (not on a line) the affine; with nothing
    left over the report says so, and names the GCPs as what the RPC was fitted to."""
    uses = {k: "control" if k < control else "check" for k in range(8)}
    gcps = {"path": _gcp_file(share, f"gcps_{control}.csv", 8, uses=uses), "mode": "only"}
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, images=list(EO_ONLY), gcps=gcps)
    _run(q, MissionTasks(q, roots))
    qa = json.loads((roots.resolve("outputs:runs") / job_id / "eo" / "eo_qa.json").read_text())
    assert qa["matcher"] == "gcp"
    assert qa["bias"]["shift_only"] is shift_only
    assert qa["bias"]["line"][0] == pytest.approx(-3.0, abs=0.05)
    assert qa["bias"]["samp"][0] == pytest.approx(2.0, abs=0.05)
    assert any(w.startswith("no redundancy") for w in qa["warnings"])
    assert qa["gcps"]["check_ce90_m"] < 0.2


def test_a_point_switched_off_is_left_out_of_the_refit(roots: StorageRoots, share: Path) -> None:
    """A mis-clicked control point is flagged, never dropped; the operator switches it off
    in the file and the mission run again fits without it, still reporting it."""
    q = MemoryOrchestrator()
    path = _gcp_file(share, "gcps_off.csv", 10, bad=2)
    first = _submit(q, roots, images=list(EO_ONLY), gcps={"path": path, "mode": "only"})
    _run(q, MissionTasks(q, roots))
    out = roots.resolve("outputs:runs")
    before = json.loads((out / first / "eo" / "eo_qa.json").read_text())
    # Five control points cannot tell which one is off: the fit leans, and the check points
    # show it (flagged, never dropped).
    assert before["gcps"]["outliers"] > 0
    assert before["gcps"]["check_ce90_m"] > 1.0
    assert "no redundancy" not in " ".join(before["warnings"])
    _gcp_file(share, "gcps_off.csv", 10, bad=2, uses={2: "off"})
    again = _submit(q, roots, images=list(EO_ONLY), gcps={"path": path, "mode": "only"})
    _run(q, MissionTasks(q, roots))
    after = json.loads((out / again / "eo" / "eo_qa.json").read_text())
    g = after["gcps"]
    assert (g["control"], g["check"], g["off"], g["outliers"]) == (4, 5, 1, 0)
    assert g["points"][2]["use"] == "off"
    assert g["points"][2]["outlier"]  # still 25 px from where the refit puts it
    assert g["check_ce90_m"] < 0.1
    assert after["bias"]["line"][0] == pytest.approx(-3.0, abs=0.05)


def test_gcps_are_checked_when_the_mission_runs(roots: StorageRoots, share: Path) -> None:
    (share / "inputs" / "gcps_bad.csv").write_text(
        "id,image,line,sample,lon,lat,source,accuracy_m\np,nowhere,1,2,35,31,gnss,0.1\n"
    )
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, images=list(EO_ONLY), gcps={"path": "inputs:gcps_bad.csv"})
    _run(q, MissionTasks(q, roots))
    [image] = q.status(job_id).images
    assert image.state is ImageState.FAILED
    assert "no image 'nowhere' in the mission" in image.message


def test_a_joint_correction_that_grades_worse_leaves_the_own_fit(
    roots: StorageRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The joint correction is kept only when it ranks at least as well as the image's own
    fit; a GPU-matched image is checked on a CPU worker by family alone."""
    real = registration.regrade
    seen: list[tuple[str, str]] = []

    def worse(*a: Any, **kw: Any) -> Any:
        seen.append((kw["route"], kw["matcher"]))
        r = real(*a, **kw)
        return dataclasses.replace(r, grade=dataclasses.replace(r.grade, grade=Grade.D))

    monkeypatch.setattr(registration, "regrade", worse)
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, adjustment="joint")
    _run(q, MissionTasks(q, roots))
    out = roots.resolve("outputs:runs") / job_id
    qa = json.loads((out / "eo" / "eo_qa.json").read_text())
    assert (qa["grade"], qa["adjustment"]["mode"]) == ("A", "image")  # its own fit stands
    assert qa["rpc_out"]["rpb"] is not None
    assert seen == [("cpu", "sift")] * 2
    events = q.status(job_id).events
    assert any("joint correction graded D, its own fit A" in e for e in events)


def test_the_block_takes_finished_images_graded_a_to_c(tmp_path: Path) -> None:
    """An image whose register did not finish, or that graded D or F, stays out."""
    from georeg.jobs.joint import OWN_REPORT, clear_member, keep_member, members  # noqa: PLC0415

    tp = TiePoints(*(np.arange(3.0) for _ in range(8)))
    for name, grade in (("a", "A"), ("b", "D"), ("c", None), ("d", "C")):
        keep_member(tmp_path / name, MODEL, tp, held=1, shift_only=False, vendor_ce90_m=10.0,
                    gsd_m=1.0, dem_le90_m=4.0)  # fmt: skip
        if grade is not None:
            (tmp_path / name / OWN_REPORT).write_text(json.dumps({"grade": grade}))
    block = members({n: tmp_path / n for n in "abcde"})
    assert [b.name for b in block] == ["a", "d"]
    assert block[0].prior_px == pytest.approx(10.0 / CE90_PER_SIGMA)
    assert block[0].height_sigma_m == pytest.approx(4.0 / LE90_PER_SIGMA)
    joint_mod.leave_pair(tmp_path / "a", "d")
    clear_member(tmp_path / "a")
    assert [b.name for b in members({n: tmp_path / n for n in "ad"})] == ["d"]
    assert joint_mod.left_to(tmp_path / "a", "d")  # a retry keeps it left until it gets there
    ties = PairTies(*(np.zeros(3) for _ in dataclasses.fields(PairTies)))
    joint_mod.keep_pair(tmp_path / "a", "d", ties)
    assert not joint_mod.left_to(tmp_path / "a", "d")  # matched it itself


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 50])
def test_each_pair_is_matched_once_and_the_work_is_shared(n: int) -> None:
    m = Mission.model_validate(_mission(images=[{"path": f"inputs:i{k}.tif"}
                                                for k in range(n)]))  # fmt: skip
    pairs = [frozenset((a.name, b.name)) for a in m.images
             for b in registration._pairs_of(m.images, a)]  # fmt: skip
    assert len(pairs) == len(set(pairs)) == n * (n - 1) // 2
    loads = [len(registration._pairs_of(m.images, a)) for a in m.images]
    assert max(loads, default=0) <= n // 2


def test_the_block_is_solved_once_per_job(
    roots: StorageRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    from georeg.jobs import joint  # noqa: PLC0415

    calls: list[int] = []
    real = joint.solve

    def counted(*a: Any, **kw: Any) -> Any:
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(joint, "solve", counted)
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, adjustment="joint")
    _run(q, MissionTasks(q, roots))
    assert calls == [1]  # the second image's adjust task read the first one's
    out = roots.resolve("outputs:runs") / job_id
    for name in ("eo", "side"):
        qa = json.loads((out / name / f"{name}_qa.json").read_text())
        assert qa["adjustment"]["mode"] == "joint"


def test_an_orthorectified_copy(roots: StorageRoots, share: Path) -> None:
    """Lior, 12 Dec: an option to export each image orthorectified, with its corrected RPC
    and the DEM, at the image's own resolution unless the mission sets one; a COG in the
    CRS the user picked (SRS FR-CRS-003)."""
    q = MemoryOrchestrator()
    licence = {"provider": "Example Imaging", "licence": "internal use", "order_id": "PO-7"}
    images = ({"path": "inputs:eo.tif", "licence": licence},)
    job_id = _submit(q, roots, images=images, ortho_export={"crs": "EPSG:32636"},
                     marking="TEST MARKING")  # fmt: skip
    _run(q, MissionTasks(q, roots))
    folder = roots.resolve("outputs:runs") / job_id / "eo"
    qa = json.loads((folder / "eo_qa.json").read_text())
    assert qa["job"]["licence"] == licence  # FR-SRC-004: carried to every output
    assert qa["job"]["marking"] == "TEST MARKING"  # NFR-SEC-005: the restricted mode's
    marks, pages = pages_marked(folder / "eo_report.pdf", "TEST MARKING")
    assert pages > 1
    assert marks == 2 * pages  # at the top and bottom of every page
    got = qa["ortho_out"]
    assert got["path"] == f"outputs:runs/{job_id}/eo/eo_ortho.tif"
    assert (got["crs"], got["format"], got["resampling"]) == ("EPSG:32636", "COG", "cubic")
    assert got["pixel_m"] == pytest.approx(qa["gsd_m"], rel=0.02)  # the image's own
    assert got["coverage"] > 0.5
    with rasterio.open(folder / "eo_ortho.tif") as dst:
        assert dst.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
        assert dst.tags()["GEOREG_LICENCE_ORDER_ID"] == "PO-7"
        assert dst.tags()["GEOREG_MARKING"] == "TEST MARKING"
        assert dst.crs == CRS.from_epsg(32636)
        assert dst.res == pytest.approx(got["resolution"])
        assert (dst.count, dst.dtypes[0]) == (1, "float32")
        with rasterio.open(share / "refs" / "ortho.tif") as ref:
            mine, truth = _on_reference(dst, ref), ref.read(1)
    with rasterio.open(folder / "eo.tif") as copy:  # the image copy carrying the RPC
        assert copy.tags()["GEOREG_MARKING"] == "TEST MARKING"
        assert copy.tags()["GEOREG_LICENCE_PROVIDER"] == "Example Imaging"
    # Made with the corrected RPC, it lies on the reference; the vendor's is 3 m off.
    ok = np.isfinite(mine) & np.isfinite(truth)
    assert ok.mean() > 0.3
    err = np.median(np.abs(mine[ok] - truth[ok]))
    assert err < 0.1 * np.std(truth[ok]), err
    assert sorted(p.name for p in folder.iterdir()) == ["eo.RPB", "eo.tif", "eo_ortho.tif",
                                                        "eo_qa.json", "eo_report.pdf"]  # fmt: skip


def _on_reference(dst: Any, ref: Any) -> np.ndarray:
    """``dst``'s first band resampled onto the grid of ``ref``, NaN outside."""
    out = np.full((ref.height, ref.width), np.nan, dtype=np.float32)
    rasterio.warp.reproject(
        np.where(dst.read_masks(1) > 0, dst.read(1), np.nan), out,
        src_transform=dst.transform, src_crs=dst.crs, dst_transform=ref.transform,
        dst_crs=ref.crs, src_nodata=np.nan, dst_nodata=np.nan,
        resampling=rasterio.enums.Resampling.bilinear,
    )  # fmt: skip
    return out


def test_an_unknown_crs_fails_the_image_for_good(roots: StorageRoots) -> None:
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, ortho_export={"crs": "EPSG:999999"})
    _run(q, MissionTasks(q, roots))
    images = q.status(job_id).images
    assert {i.state for i in images} == {ImageState.FAILED}
    assert all("unknown CRS" in i.message for i in images), [i.message for i in images]


def test_extra_outputs_that_fail_leave_the_rest(
    roots: StorageRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An image copy or orthophoto that cannot be made is noted in the QA JSON; the RPC
    files and the QA JSON are still written."""
    real = registration._write

    def no_copy(model: RpcModel, image: Path, fmt: RpcFormat, tags: Any, out: Path) -> float:
        if fmt is RpcFormat.GEOTIFF:
            raise RpcFormatError("eo.tif: not a GeoTIFF")
        return real(model, image, fmt, tags, out)

    def no_ortho(*a: Any, **kw: Any) -> Any:
        raise ValueError("an orthophoto of 9 x 9 pixels is too large")

    monkeypatch.setattr("georeg.jobs.registration._write", no_copy)
    monkeypatch.setattr("georeg.jobs.registration.write_ortho", no_ortho)
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, images=EO_ONLY, ortho_export={"crs": "EPSG:32636"})
    _run(q, MissionTasks(q, roots))
    assert q.status(job_id).state is JobState.DONE
    folder = roots.resolve("outputs:runs") / job_id / "eo"
    qa = json.loads((folder / "eo_qa.json").read_text())
    assert qa["rpc_out"]["image"] == {"error": "eo.tif: not a GeoTIFF"}
    assert qa["ortho_out"] == {"error": "an orthophoto of 9 x 9 pixels is too large"}
    assert sorted(p.name for p in folder.iterdir()) == ["eo.RPB", "eo_qa.json", "eo_report.pdf"]


def test_a_stopped_orthophoto_leaves_no_temporary_file(tmp_path: Path, share: Path) -> None:
    heights = HeightService.from_dem(Grid(DEM.astype(np.float32), DEM_T), None)

    def stop(done: float) -> None:
        raise TaskCancelledError("t")

    with pytest.raises(TaskCancelledError):
        write_ortho(share / "inputs" / "eo.tif", MODEL, heights, tmp_path / "o.tif",
                    crs="EPSG:32636", pixel_m=8.0, work=tmp_path, progress=stop)  # fmt: skip
    assert list(tmp_path.iterdir()) == []


def test_the_settings_fill_what_a_mission_leaves_open() -> None:
    """Lior, 12 Dec: masked or a no-data value, also chosen in the app's settings; a
    mission's own choice wins."""
    settings = Settings.model_validate({"ortho_export": {"outside": "nodata", "nodata": 0}})
    m = Mission.model_validate(_mission(ortho_export={"crs": "EPSG:4326"}))
    spec = m.with_settings(settings).ortho_export
    assert spec is not None
    assert (spec.outside, spec.nodata, spec.format) == ("nodata", 0.0, "COG")
    own = Mission.model_validate(_mission(ortho_export={"crs": "EPSG:4326", "outside": "mask",
                                                        "format": "GeoTIFF"}))  # fmt: skip
    spec = own.with_settings(settings).ortho_export
    assert spec is not None
    assert (spec.outside, spec.format) == ("mask", "GeoTIFF")
    assert Mission.model_validate(_mission()).with_settings(settings).ortho_export is None
    value_only = {"crs": "EPSG:4326", "nodata": -9999}
    spec = Mission.model_validate(_mission(ortho_export=value_only)).with_settings(Settings())
    assert spec.ortho_export is not None
    assert (spec.ortho_export.outside, spec.ortho_export.nodata) == ("nodata", -9999)
    assert Settings().ortho_export.outside == "mask"  # until someone changes it
    assert Settings().ortho_export.format == "COG"  # Lior, 12 Dec: unless asked for


def test_settings_are_changed_in_the_app(roots: StorageRoots) -> None:
    """GET and PUT /settings, with every change's author and time; the next mission takes
    the new values, and carries them so every worker sees the same."""
    q = MemoryOrchestrator()
    client = TestClient(create_app(q, roots, MemorySettings()), base_url="http://127.0.0.1:8000")
    now = client.get("/settings").json()
    assert now["settings"] == now["defaults"]
    assert now["settings"]["ortho_export"] == {"outside": "mask", "nodata": 0.0, "format": "COG"}
    change = {"settings": {"ortho_export": {"outside": "nodata", "nodata": 7}}, "by": "lior"}
    assert client.put("/settings", json=change).status_code == 200
    assert client.get("/settings").json()["settings"]["ortho_export"]["outside"] == "nodata"
    [last] = client.get("/settings/history").json()
    assert (last["by"], last["settings"]["ortho_export"]["nodata"]) == ("lior", 7)
    bad = {"settings": {"ortho_export": {"outside": "transparent"}}}
    assert client.put("/settings", json=bad).status_code == 422
    roots.folder("outputs").mkdir(exist_ok=True)
    body = _mission(images=[{"path": "inputs:eo.tif"}], ortho_export={"crs": "EPSG:4326"})
    job_id = client.post("/missions", json=body).json()["job_id"]
    stored = Mission.model_validate_json(q.payload(job_id)).ortho_export
    assert stored is not None
    assert (stored.outside, stored.nodata) == ("nodata", 7.0)


def test_an_orthophoto_with_its_options(roots: StorageRoots) -> None:
    """A pixel size set in metres becomes degrees in EPSG:4326; a no-data value instead of
    the mask; a plain striped GeoTIFF instead of the COG."""
    q = MemoryOrchestrator()
    spec = {"crs": "EPSG:4326", "pixel_m": 8.0, "outside": "nodata", "nodata": -9999,
            "format": "GeoTIFF-striped"}  # fmt: skip
    job_id = _submit(q, roots, images=EO_ONLY, ortho_export=spec)
    _run(q, MissionTasks(q, roots))
    folder = roots.resolve("outputs:runs") / job_id / "eo"
    got = json.loads((folder / "eo_qa.json").read_text())["ortho_out"]
    lat = 31.77
    assert got["resolution"][1] == pytest.approx(8.0 / 111_320, rel=1e-3)
    assert got["resolution"][0] == pytest.approx(8.0 / (111_320 * np.cos(np.radians(lat))),
                                                 rel=1e-2)  # fmt: skip
    assert (got["outside"], got["nodata"], got["format"]) == ("nodata", -9999, "GeoTIFF-striped")
    with rasterio.open(folder / "eo_ortho.tif") as dst:
        assert dst.nodata == -9999
        assert (dst.profile["tiled"], dst.overviews(1)) == (False, [])
        data = dst.read(1)
    assert (data == -9999).any()
    assert np.isfinite(data).all()


@pytest.mark.parametrize("bad", [{"crs": "32636"}, {"crs": "EPSG:4326", "pixel_m": 0},
                                 {"crs": "EPSG:4326", "pixel_m": "nan"}, {},
                                 {"crs": "EPSG:4326", "format": "PNG"}])  # fmt: skip
def test_ortho_options_are_checked(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Mission.model_validate(_mission(ortho_export=bad))


def test_a_failed_grade_exports_no_rpc(roots: StorageRoots) -> None:
    """FR-OUT-010: an image graded D or F gets its QA JSON and no corrected RPC."""
    q = MemoryOrchestrator()
    job_id = _submit(
        q,
        roots,
        vendor_ce90_m=0.001,  # every correction is "too large"
        ortho_export={"crs": "EPSG:32636"},
    )
    _run(q, MissionTasks(q, roots))
    folder = roots.resolve("outputs:runs") / job_id / "eo"
    qa = json.loads((folder / "eo_qa.json").read_text())
    assert qa["grade"] in {"D", "F"}
    assert qa["rpc_out"] is None
    assert qa["ortho_out"] is None  # not for a grade D or F, even when asked for
    assert qa["rpc_error"] is None  # none is due
    # D and F: the QA JSON and its report (which says no RPC was exported) only.
    assert sorted(p.name for p in folder.iterdir()) == ["eo_qa.json", "eo_report.pdf"]


def test_input_errors_fail_the_image_for_good(roots: StorageRoots, share: Path) -> None:
    q = MemoryOrchestrator()
    (share / "inputs" / "norpc.tif").write_bytes((share / "inputs" / "side.tif").read_bytes())
    m = Mission.model_validate(_mission(images=[
        {"path": "inputs:norpc.tif"},  # no RPC anywhere
        {"path": "elsewhere:eo.tif", "name": "away"},  # no such root here
        {"path": "inputs:eo.tif"},  # an unknown matcher
    ], matcher="no-such-matcher"))  # fmt: skip
    job_id = q.submit(m.job_spec())
    _run(q, MissionTasks(q, roots))
    images = {i.name: i for i in q.status(job_id).images}
    assert {i.state for i in images.values()} == {ImageState.FAILED}
    for name, error in (("norpc", "no RPC found"), ("away", "no storage root 'elsewhere'"),
                        ("eo", "no-such-matcher")):  # fmt: skip
        assert error in images[name].message, images[name].message


def _four_bands(share: Path) -> None:
    """``inputs/four.tif``: the scene in four bands, their colours unknown."""
    if not (share / "inputs" / "four.tif").exists():
        data = (1000.0 + 400.0 * texture((1000, 1000), seed=5)).astype(np.float32)
        open_rpc_image(share / "inputs" / "four.tif", BIASED, np.stack([data] * 4)).close()


@pytest.mark.parametrize("batches", [1, 3])
def test_an_image_of_unknown_colours_asks_which_bands(
    roots: StorageRoots, share: Path, batches: int
) -> None:
    """FR-ASK-001: four bands with no colours in the file or its metadata: the image asks,
    the job waits for it alone, and the answer is used and reported. Split into tile
    batches, it asks once: the batches leave their tiles to the register task."""
    _four_bands(share)
    q = MemoryOrchestrator()
    m = Mission.model_validate(_mission(images=[{"path": "inputs:four.tif"}], route="cpu",
                                        matcher="sift", adjustment="image",
                                        match_batches=batches))  # fmt: skip
    roots.folder("outputs").mkdir(exist_ok=True)
    job_id = q.submit(m.job_spec())
    tasks = MissionTasks(q, roots)
    _run(q, tasks)
    (image,) = q.status(job_id).images
    assert image.state is ImageState.ASKING
    (asked,) = q.questions(job_id)
    assert asked.ask == bands_question(4)
    assert (asked.ask.options[:3], asked.ask.suggestion) == (("3,2,1", "1,2,3", "1"), "3,2,1")
    q.answer(job_id, asked.id, "1", "lior")
    _run(q, tasks)
    s = q.status(job_id)
    assert s.images[0].state is ImageState.SUCCEEDED, s.images[0].message
    assert "four: bands answered '1' by lior" in s.events
    left = [e for e in s.events if "left to the register task" in e]
    assert len(left) == (3 if batches > 1 else 0)
    (qa,) = roots.folder("outputs").rglob("*_qa.json")
    assert "bands 1, as answered by the user" in json.loads(qa.read_text())["warnings"]


def test_an_answer_the_image_cannot_use_is_asked_again(roots: StorageRoots, share: Path) -> None:
    _four_bands(share)
    q = MemoryOrchestrator()
    m = Mission.model_validate(_mission(images=[{"path": "inputs:four.tif"}], route="cpu",
                                        matcher="sift", adjustment="image"))  # fmt: skip
    roots.folder("outputs").mkdir(exist_ok=True)
    job_id = q.submit(m.job_spec())
    tasks = MissionTasks(q, roots)
    _run(q, tasks)
    q.answer(job_id, q.questions(job_id)[0].id, "7", "lior")  # a free answer: no band 7
    _run(q, tasks)
    (again,) = q.questions(job_id)
    assert again.ask == bands_question(4, "7")
    assert again.ask.text.startswith("The answer '7' cannot be used.")
    q.answer(job_id, again.id, "3,2,1", "lior")
    _run(q, tasks)
    assert q.status(job_id).images[0].state is ImageState.SUCCEEDED


def test_a_joint_pair_waits_for_the_partners_band_answer(roots: StorageRoots, share: Path) -> None:
    """The image that matches the pair cannot read its partner's bands yet: it leaves the
    pair to the partner, which matches it once the user has answered."""
    _four_bands(share)
    q = MemoryOrchestrator()
    roots.folder("outputs").mkdir(exist_ok=True)
    images = [{"path": "inputs:eo.tif"}, {"path": "inputs:four.tif"}]
    m = Mission.model_validate(_mission(images=images, route="cpu", matcher="sift"))
    job_id = q.submit(m.job_spec())
    tasks = MissionTasks(q, roots)
    _run(q, tasks)
    (asked,) = q.questions(job_id)
    assert "eo: the tie points with four wait for its band answer" in q.status(job_id).events
    q.answer(job_id, asked.id, "1", "lior")
    _run(q, tasks)
    status = q.status(job_id)
    assert [i.state for i in status.images] == [ImageState.SUCCEEDED] * 2
    out = roots.resolve("outputs:runs") / job_id
    adj = json.loads((out / "eo" / "eo_qa.json").read_text())["adjustment"]
    assert (adj["mode"], adj["images"]) == ("joint", 2)
    assert adj["tie_points"] > 100  # the pair four matched for it


def test_a_joint_pair_waits_again_for_an_unusable_band_answer(
    roots: StorageRoots, share: Path
) -> None:
    """The image that matches the pair is tried again after the partner's answer, which
    cannot be used (no band 7): the pair is left to the partner again, not lost, and
    matched once the user gives an answer it can use."""
    _four_bands(share)
    q = MemoryOrchestrator()
    roots.folder("outputs").mkdir(exist_ok=True)
    images = [{"path": "inputs:eo.tif"}, {"path": "inputs:four.tif"}]
    m = Mission.model_validate(_mission(images=images, route="cpu", matcher="sift"))
    job_id = q.submit(m.job_spec())
    tasks = MissionTasks(q, roots)
    _run(q, tasks)
    q.answer(job_id, q.questions(job_id)[0].id, "7", "lior")
    retry = Lease("t", job_id, "eo", 0, REGISTER, 0, Resource.CPU, "w", 0.0, 2, 60.0)
    tasks.register(TaskContext(retry, Resource.CPU))
    _run(q, tasks)
    (again,) = q.questions(job_id)
    events = q.status(job_id).events
    assert not [e for e in events if "no tie points with four" in e]
    assert sum("eo: the tie points with four wait" in e for e in events) == 2
    q.answer(job_id, again.id, "1", "lior")
    _run(q, tasks)
    assert [i.state for i in q.status(job_id).images] == [ImageState.SUCCEEDED] * 2
    out = roots.resolve("outputs:runs") / job_id
    adj = json.loads((out / "eo" / "eo_qa.json").read_text())["adjustment"]
    assert (adj["mode"], adj["images"]) == ("joint", 2)
    assert adj["tie_points"] > 100


def test_a_pair_both_images_hold_counts_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a register task is tried again, both images of a pair can hold its tie points:
    the block takes them once."""
    taken: list[tuple[int, int, PairTies]] = []

    def capture(pairs: list[tuple[int, int, PairTies]], sigma: float) -> None:
        taken.extend(pairs)
        raise _TakenError

    monkeypatch.setattr(joint_mod, "block_ties", capture)
    ties = PairTies(*(np.zeros(3) for _ in dataclasses.fields(PairTies)))
    none = TiePoints.empty()
    a, b = (joint_mod.Member(n, None, none, 0, False, 1.0, 1.0, {o: ties})  # type: ignore[arg-type]
            for n, o in (("a", "b"), ("b", "a")))  # fmt: skip
    with pytest.raises(_TakenError):
        joint_mod.solve([a, b], huber_px=1.0)
    assert [(i, j) for i, j, _ in taken] == [(0, 1)]


class _TakenError(Exception):
    pass


def test_a_job_without_a_mission_fails_for_good(roots: StorageRoots) -> None:
    q = MemoryOrchestrator()
    job_id = q.submit(dataclasses.replace(Mission.model_validate(_mission()).job_spec(),
                                          payload="not json"))  # fmt: skip
    with pytest.raises(PermanentTaskError, match="no valid mission"):
        MissionTasks(q, roots).mission(job_id)


def test_a_repeated_export_is_done(roots: StorageRoots) -> None:
    """An export that wrote its outputs and cleaned up, then lost its lease before the queue
    heard of it, is tried again: the second try finds the QA JSON and is done."""
    q = MemoryOrchestrator(lease_s=3600.0)  # runs without compiled kernels in the coverage job
    job_id = _submit(q, roots)
    tasks = MissionTasks(q, roots)
    while (lease := q.claim("w", Resource.CPU)) is not None and lease.kind == REGISTER:
        tasks.register(TaskContext(lease, Resource.CPU))
        q.complete(lease)
    assert lease is not None
    tasks.export(TaskContext(lease, Resource.CPU))
    qa = roots.resolve("outputs:runs") / job_id / lease.image / f"{lease.image}_qa.json"
    before = qa.read_text()
    tasks.export(TaskContext(lease, Resource.CPU))  # the same task again
    assert qa.read_text() == before


def test_export_needs_the_register_report(roots: StorageRoots) -> None:
    q = MemoryOrchestrator()
    _submit(q, roots)
    lease = q.claim("w", Resource.CPU)  # nothing: register runs first, on the CPU route
    assert lease is not None
    assert lease.kind == REGISTER
    export = dataclasses.replace(lease, kind=EXPORT, stage=1)
    with pytest.raises(PermanentTaskError, match="left no report"):
        MissionTasks(q, roots).export(TaskContext(export, Resource.CPU))


def test_missions_are_cached_per_worker(roots: StorageRoots) -> None:
    q = MemoryOrchestrator()
    calls = 0
    payload = q.payload

    def counted(job_id: str) -> str:
        nonlocal calls
        calls += 1
        return payload(job_id)

    q.payload = counted  # type: ignore[method-assign]
    tasks = MissionTasks(q, roots)
    ids = [_submit(q, roots) for _ in range(20)]
    for job_id in ids:
        tasks.mission(job_id)
    tasks.mission(ids[-1])
    assert calls == 20
    tasks.mission(ids[0])  # dropped from the cache: read again
    assert calls == 21


def test_the_suppliers_rpc_file(share: Path, tmp_path: Path) -> None:
    inputs = share / "inputs"
    assert native_rpc(inputs / "eo.tif", None) is None  # embedded
    assert native_rpc(inputs / "side.tif", None) == ("side.RPB", RpcFormat.RPB)
    assert native_rpc(inputs / "eo.tif", tmp_path / "x_RPC.TXT") == ("x_RPC.TXT",
                                                                      RpcFormat.TEXT)  # fmt: skip
    for name, fmt in (("t_rpc.txt", RpcFormat.TEXT), ("RPC_t.XML", RpcFormat.DIMAP)):
        image = tmp_path / ("t.tif" if fmt is RpcFormat.TEXT else "IMG_t.tif")
        shutil.copyfile(inputs / "side.tif", image)
        (tmp_path / name).write_text(rpc_to_text(BIASED))
        found = native_rpc(image, None)
        if found is not None:  # GDAL associates the DIMAP file only in a DIMAP product
            assert found == (name, fmt)


# ------------------------------------------------------------------ through the API


def test_a_mission_through_the_api(roots: StorageRoots, share: Path) -> None:
    roots.folder("outputs").mkdir()
    q = MemoryOrchestrator()
    client = TestClient(create_app(q, roots), base_url="http://127.0.0.1:8000")
    body = _mission(images=[{"path": "inputs:eo.tif"}], route="cpu", matcher="sift")
    r = client.post("/missions", json=body)
    assert r.status_code == 201, r.text
    job_id = r.json()["job_id"]
    stop = threading.Event()
    tasks = MissionTasks(q, roots)
    threads = [threading.Thread(target=Worker(q, f"w-{r}", r, tasks.handlers(),
                                              poll_s=0.02).run, args=(stop,))
               for r in (Resource.GPU, Resource.CPU)]  # fmt: skip
    for t in threads:
        t.start()
    try:
        for _ in range(3000):
            if client.get(f"/jobs/{job_id}").json()["state"] == "done":
                break
            stop.wait(0.01)
    finally:
        stop.set()
        for t in threads:
            t.join()
    job = client.get(f"/jobs/{job_id}").json()
    assert job["state"] == "done"
    assert job["images"][0]["state"] == "succeeded"
    _assert_corrected(roots.resolve("outputs:runs") / job_id / "eo" / "eo.RPB", share)


def test_the_coordinator_sets_the_tile_batches(roots: StorageRoots) -> None:
    roots.folder("outputs").mkdir()
    q = MemoryOrchestrator()
    client = TestClient(create_app(q, roots, match_batches=2), base_url="http://127.0.0.1:8000")
    body = _mission(images=[{"path": "inputs:eo.tif"}], match_batches=50)  # not the user's
    r = client.post("/missions", json=body)
    assert r.status_code == 201, r.text
    job_id = r.json()["job_id"]
    assert Mission.model_validate_json(q.payload(job_id)).match_batches == 2
    with pytest.raises(ValueError, match="match_batches"):
        create_app(q, roots, match_batches=0)
    assert q.status(job_id).images[0].tasks_total == 4  # two batches, register, export


def test_the_api_refuses_a_mission_with_missing_files(roots: StorageRoots) -> None:
    client = TestClient(create_app(MemoryOrchestrator(), roots),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    body = _mission(images=[{"path": "inputs:eo.tif"}, {"path": "inputs:gone.tif"},
                            {"path": "nowhere:x.tif"}], ortho="refs:gone.tif")  # fmt: skip
    r = client.post("/missions", json=body)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "inputs:gone.tif: no such file" in detail
    assert "refs:gone.tif: no such file" in detail
    assert any("no storage root 'nowhere'" in d for d in detail)
    assert "output root outputs: no such folder" in detail  # not made yet
    assert client.post("/missions", json=_mission(owner="")).status_code == 422
    no_roots = TestClient(create_app(MemoryOrchestrator()), base_url="http://127.0.0.1:8000")
    r = no_roots.post("/missions", json=_mission())
    assert r.status_code == 422
    assert any("roots: none" in d for d in r.json()["detail"])


def test_a_folder_of_many_images_is_listed_once(tmp_path: Path) -> None:
    for i in range(12):
        (tmp_path / f"eo{i}.tif").touch()
    (tmp_path / "eo3.tif").unlink()
    (tmp_path / "eo5.tif").unlink()
    (tmp_path / "eo5.tif").mkdir()  # a folder is no image
    roots = StorageRoots({"inputs": tmp_path, "refs": tmp_path, "height": tmp_path,
                          "outputs": tmp_path})  # fmt: skip
    m = Mission.model_validate(_mission(images=[{"path": f"inputs:eo{i}.tif"} for i in range(12)],
                                        ortho="refs:eo0.tif", dem=["height:eo1.tif"]))  # fmt: skip
    assert missing_files(m, roots) == [
        "inputs:eo3.tif: no such file",
        "inputs:eo5.tif: no such file",
    ]


def test_the_api_refuses_a_mission_over_the_job_limits(
    roots: StorageRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots.folder("outputs").mkdir()
    monkeypatch.setattr("georeg.jobs.model.MAX_PAYLOAD_BYTES", 10)
    client = TestClient(create_app(MemoryOrchestrator(), roots),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    r = client.post("/missions", json=_mission(images=[{"path": "inputs:eo.tif"}]))
    assert r.status_code == 422
    assert "payload" in r.json()["detail"]


# ------------------------------------------------------------------ the command line


def test_worker_and_serve_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["worker", "--dsn", "u@h:1/d", "--root", f"inputs={tmp_path}"])
    assert (args.resource, args.root) == (None, [f"inputs={tmp_path}"])  # found at start
    assert parser.parse_args(["worker", "--dsn", "u@h:1/d", "--resource", "auto"]).resource == []
    with pytest.raises(SystemExit):
        parser.parse_args(["worker", "--dsn", "u@h:1/d", "--resource", "gpu-preferred"])
    args = parser.parse_args(["serve", "--workers", "cpu, cpu"])
    assert args.workers == [Resource.CPU]
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--workers", "tpu"])
    assert cli.main(["worker"]) == 1  # needs the shared queue: --dsn or --coordinator
    assert cli.main(["worker", "--dsn", "u@h:1/d", "--root", "bad"]) == 1


@pytest.mark.parametrize(("gpu", "expected"), [(True, ["node1/cpu", "node1/gpu"]),
                                                 (False, ["node1/cpu"])])  # fmt: skip
def test_serve_finds_the_machines_workers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gpu: bool, expected: list[str]
) -> None:
    seen: list[str] = []
    before = set(threading.enumerate())  # a worker an earlier test started may still be ending
    monkeypatch.setattr("georeg.coordinator.api.serve", lambda *a, **kw: seen.extend(
        t.name for t in set(threading.enumerate()) - before if "/" in t.name))  # fmt: skip
    monkeypatch.setattr("socket.gethostname", lambda: "node1")
    monkeypatch.setattr("georeg.compute.select_device",
                        type("D", (), {"is_gpu": gpu}))  # fmt: skip
    assert cli.main(["serve", "--root", f"inputs={tmp_path}", "--workers", "auto"]) == 0
    assert sorted(seen) == expected


def test_a_cpu_worker_registers_on_the_cpu() -> None:
    """A CPU worker may take a GPU-preferred task while no GPU is on line: it must not then
    run it on the machine's GPU, which a GPU worker may be using."""
    lease: Any = None  # _device reads the resource and the device only
    assert _device(TaskContext(lease, Resource.CPU)).kind == "cpu"
    assert _device(TaskContext(lease, Resource.GPU)).kind == select_device().kind  # the best


def test_detection_fails_cleanly_on_a_missing_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GEOREG_DEVICE", "cuda:7")
    monkeypatch.setattr("georeg.coordinator.api.serve", lambda *a, **kw: None)
    assert cli.main(["serve", "--root", f"inputs={tmp_path}", "--workers", "auto"]) == 1
    assert "or pass --resource" in capsys.readouterr().err


def test_serve_runs_workers_in_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def fake_serve(  # noqa: PLR0917 (serve's arguments)
        q: Orchestrator,
        host: str,
        port: int,
        roots: StorageRoots,
        settings: SettingsStore,
        library: object,
        audit: object,
        basemaps: bool,
        aois: object,
        access: object,
        connections: object,
        watch: object = None,
        workflows: object = None,
        tokens: object = None,
        heights: object = None,
        tls: object = None,
        own_folders: object = None,
        mcp_allow: object = (),
        deliveries: object = None,
        mcc_allow: object = (),
        reference_cache: object = None,
        restricted: object = None,
        downloads: object = None,
        worker_tokens: object = None,
        nodes: object = None,
        json_logs: bool = False,
        match_batches: object = 1,
        lead: object = None,
    ) -> None:
        seen["settings"] = settings
        seen["match_batches"] = match_batches
        seen["reference_cache"] = reference_cache
        seen["restricted"] = restricted
        seen["roots"] = roots
        # This test's workers only: an earlier test's (and their heartbeats) may still run
        seen["threads"] = [t.name for t in set(threading.enumerate()) - before
                           if "/" in t.name and not t.name.endswith("-heartbeat")]  # fmt: skip

    before = set(threading.enumerate())
    monkeypatch.setattr("georeg.coordinator.api.serve", fake_serve)
    monkeypatch.setattr("socket.gethostname", lambda: "node1")
    assert cli.main(["serve", "--root", f"inputs={tmp_path}", "--workers", "gpu,cpu",
                     "--reference-cache", "inputs:refs", "--match-batches", "8"]) == 0  # fmt: skip
    assert seen["match_batches"] == 8
    assert seen["roots"].names == ("inputs",)
    assert seen["reference_cache"] == "inputs:refs"
    assert seen["restricted"] is None
    assert isinstance(seen["settings"], MemorySettings)  # no database: in memory
    assert sorted(seen["threads"]) == ["node1/cpu", "node1/gpu"]


def _area(name: str, lon0: float, lat0: float, lon1: float, lat1: float) -> dict[str, Any]:
    ring = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
    return {
        "name": name,
        "geometry": {
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        },
    }


#: Two areas in the scene (about 420 and 300 px across), and one well outside it.
CENTRE = _area("centre", 35.2060, 31.7670, 35.2130, 31.7730)
CORNER = _area("corner", 35.2100, 31.7710, 35.2150, 31.7750)
AWAY = _area("away", 36.0, 31.0, 36.1, 31.1)


def test_an_aoi_mission_registers_each_area_of_each_image(roots: StorageRoots, share: Path) -> None:
    """Each area of each image is its own queue entry, folder and report; scope aoi gives
    the area's clip carrying an RPC with pixel (0, 0) at its corner, and its orthophoto."""
    q = MemoryOrchestrator()
    aoi = {"areas": [CENTRE, CORNER]}
    job_id = _submit(q, roots, images=list(EO_ONLY), aoi=aoi,
                     ortho_export={"crs": "EPSG:32636"})  # fmt: skip
    assert [i.name for i in q.status(job_id).images] == ["eo@centre", "eo@corner"]
    _run(q, MissionTasks(q, roots))
    out = roots.resolve("outputs:runs") / job_id
    for name in ("eo@centre", "eo@corner"):
        qa = json.loads((out / name / f"{name}_qa.json").read_text())
        assert qa["grade"] in {"A", "B"}, qa["reasons"]
        assert qa["aoi"]["scope"] == "aoi"
        assert qa["job"]["area"] == name.split("@")[1]
        clip = out / name / f"{name}.tif"
        assert qa["rpc_out"]["clip"]["path"].endswith(f"{name}/{name}.tif")
        r0, c0, rows, cols = qa["aoi"]["crop"].values()
        with open_image(clip) as dst, open_image(share / "inputs" / "eo.tif") as src:
            assert (dst.height, dst.width) == (rows, cols)
            np.testing.assert_array_equal(
                dst.read(1), src.read(1, window=rasterio.windows.Window(c0, r0, cols, rows))
            )
        # The clip's RPC is the true model, moved to the clip's corner.
        lon, lat, h = ground_points(MODEL, 400)
        clip_model = read_rpc(clip)
        got_l, got_s = clip_model.ground_to_image(lon, lat, h)
        want_l, want_s = MODEL.ground_to_image(lon, lat, h)
        inside = (want_l > r0) & (want_l < r0 + rows) & (want_s > c0) & (want_s < c0 + cols)
        assert inside.sum() > 10
        assert np.abs(got_l[inside] + r0 - want_l[inside]).max() < 0.3
        assert np.abs(got_s[inside] + c0 - want_s[inside]).max() < 0.3
        assert (out / name / f"{name}.RPB").exists()
        assert qa["ortho_out"]["path"].endswith(f"{name}_ortho.tif")


class _Unreadable(FileAuditLog):
    def _anchor(self, where: str, at: float) -> str | None:
        raise OSError("the log's disk is gone")


@pytest.mark.parametrize("kind", ["memory", "unreadable"])
def test_an_export_is_not_anchored_to_a_log_lost_or_unread(
    roots: StorageRoots, share: Path, tmp_path: Path, kind: str
) -> None:
    """A log kept in memory dies with the process, so its head is not noted; a log that
    cannot be read does not fail the export."""
    q = MemoryOrchestrator()
    audit: AuditLog = MemoryAuditLog() if kind == "memory" else _Unreadable(tmp_path / "a.jsonl")
    job_id = _submit(q, roots, images=list(EO_ONLY))
    _run(q, MissionTasks(q, roots, audit))
    assert q.status(job_id).state is JobState.DONE
    qa = json.loads((roots.resolve("outputs:runs") / job_id / "eo" / "eo_qa.json").read_text())
    assert "audit" not in qa
    assert audit.anchors() == {}


def test_an_aoi_focus_mission_writes_the_rpc_files_only(roots: StorageRoots, share: Path) -> None:
    """Scope aoi-focus: the whole image's RPC, fitted on the area; no copy of the whole image
    for each area, and the audit names the area's entry."""
    q, audit = MemoryOrchestrator(), MemoryAuditLog()
    job_id = _submit(q, roots, images=list(EO_ONLY),
                     aoi={"areas": [CENTRE], "scope": "aoi-focus"})  # fmt: skip
    _run(q, MissionTasks(q, roots, audit=audit))
    qa = json.loads((roots.resolve("outputs:runs") / job_id / "eo@centre" /
                     "eo@centre_qa.json").read_text())  # fmt: skip
    assert qa["grade"] in {"A", "B"}, qa["reasons"]
    assert qa["rpc_out"]["image"] is None
    assert qa["rpc_out"]["rpb"]["path"].endswith("eo@centre/eo@centre.RPB")
    assert [e.subject["image"] for e in audit.entries(action="image.exported")] == ["eo@centre"]


def test_an_aoi_focus_mission_matches_each_image_once(
    roots: StorageRoots, share: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scope aoi-focus matches the whole image for each area: the image's other areas read
    its kept tie points instead of matching again, and are fitted as before."""
    from georeg import pipeline  # noqa: PLC0415 (patched here only)

    calls: list[int] = []
    collect = pipeline.collect_tie_points

    def counted(*a: Any, **k: Any) -> Any:
        calls.append(1)
        return collect(*a, **k)

    monkeypatch.setattr(pipeline, "collect_tie_points", counted)
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, images=list(EO_ONLY),
                     aoi={"areas": [CENTRE, CORNER], "scope": "aoi-focus"})  # fmt: skip
    _run(q, MissionTasks(q, roots))
    assert q.status(job_id).state is JobState.DONE
    assert len(calls) == 1
    out = roots.resolve("outputs:runs") / job_id
    assert not (out / ".work").exists()  # the kept tie points go with the last area
    for unit in ("eo@centre", "eo@corner"):
        qa = json.loads((out / unit / f"{unit}_qa.json").read_text())
        assert qa["grade"] in {"A", "B"}, qa["reasons"]


def test_an_aoi_mission_is_checked(roots: StorageRoots, share: Path) -> None:
    def make(**kw: Any) -> Mission:
        return Mission.model_validate(_mission(**kw))

    one = {"areas": [CENTRE]}
    m = make(images=[{"path": "inputs:eo.tif"}, {"path": "inputs:side.tif"}], aoi=one)
    assert not m.joint  # each image on its own (Lior, 13 Dec)
    assert [u.name for u in m.units()] == ["eo@centre", "side@centre"]
    assert m.image("side@centre").name == "side"
    assert m.unit("eo@centre").area == m.aoi.areas[0]  # type: ignore[union-attr]
    for kw, match in [
        ({"aoi": {"areas": [CENTRE, CENTRE | {"name": "CENTRE"}]}}, "area names must be"),
        ({"aoi": one, "adjustment": "joint"}, "each image on its own"),
        (
            {
                "aoi": one,
                "ortho": None,
                "images": [{"path": "inputs:eo.tif"}, {"path": "inputs:side.tif"}],
            },
            "orthophoto",
        ),
        (
            {"aoi": {"areas": [CENTRE | {"geometry": {"type": "Point", "coordinates": [1, 2]}}]}},
            "Polygon",
        ),
        ({"aoi": {"areas": [CENTRE | {"name": "a/b"}]}}, "pattern"),
        ({"aoi": {"areas": []}}, "at least 1"),
        ({"aoi": one | {"scope": "image"}}, "aoi"),
        ({"aoi": one, "ortho": None}, "an AOI mission needs an orthophoto"),
        (
            {"aoi": {"areas": [_area("utm", 700000, 3500000, 700100, 3500100)]}},
            "in degrees",
        ),
    ]:
        with pytest.raises(ValidationError, match=match):
            make(**kw)


def test_an_aoi_missions_areas_are_capped_together(
    roots: StorageRoots, share: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each area may be under its own cap and all of them still too much for one job."""
    monkeypatch.setattr(mission_mod, "MAX_AREAS_BYTES", 300)
    areas = [CENTRE | {"name": f"a{k}"} for k in range(3)]
    with pytest.raises(ValidationError, match="over 300"):
        Mission.model_validate(_mission(aoi={"areas": areas}))


def test_an_area_off_the_image_fails_that_entry_only(roots: StorageRoots, share: Path) -> None:
    q = MemoryOrchestrator()
    job_id = _submit(q, roots, images=list(EO_ONLY), aoi={"areas": [CENTRE, AWAY]})
    _run(q, MissionTasks(q, roots))
    states = {i.name: (i.state, i.message) for i in q.status(job_id).images}
    assert states["eo@centre"][0] is ImageState.SUCCEEDED
    assert states["eo@away"][0] is ImageState.FAILED
    assert "AOI" in states["eo@away"][1]


# -------------------------------------------------------------- a mission that grows


def test_a_mission_that_grows_gives_each_image_its_own_ground() -> None:
    eo, side = ({"path": f"inputs:{n}.tif"} for n in ("eo", "side"))
    lacks = Mission.model_validate(_mission(images=[eo], adjustment="image", dem=[], geoid=None))
    first = lacks.growing(Ground(dem=("inputs:one.tif",), geoid="inputs:g.tif"))
    assert (first.dem, first.alone("eo").dem) == ((), ("inputs:one.tif",))
    assert not first.alone("eo").to_fetch
    added = Mission.model_validate(_mission(images=[side], adjustment="image", dem=[], geoid=None))
    both = first.with_more(added.growing(Ground()).images)
    assert both.with_more(both.images) == both  # each is there once
    spec = both.job_spec(fetch=True, only={"side"})
    assert [(i.name, [s.kind for s in i.stages]) for i in spec.images] == [
        ("side", [FETCH, REGISTER, EXPORT])]  # fmt: skip
    read = Mission.model_validate_json(spec.payload)
    assert [i.name for i in read.images] == ["eo", "side"]
    got = read.with_ground("side", Ground(dem=("inputs:two.tif",)))
    assert got.alone("side").dem == ("inputs:two.tif",)
    assert got.alone("eo").dem == ("inputs:one.tif",)
    assert {"inputs:one.tif", "inputs:two.tif", "inputs:g.tif"} <= set(got.inputs())
    assert [u.name for u in got.alone("side").units()] == ["side"]
    # A mission that does not grow is registered with as it is, and says nothing of ground.
    assert lacks.alone("eo") is lacks
    assert "ground" not in lacks.payload()


def test_a_mission_that_grows_keeps_to_what_can_be_added_to() -> None:
    def growing(**over: Any) -> Mission:
        return Mission.model_validate(_mission(images=EO_ONLY, adjustment="image") | over).growing()

    with pytest.raises(ValueError, match="on its own"):
        growing(adjustment=None)
    with pytest.raises(ValueError, match="no GCPs"):
        growing(gcps={"path": "inputs:g.csv"})
    m = growing()
    with pytest.raises(ValueError, match="has its own ground"):
        m._with(images=(*m.images, MissionImage(path="inputs:b.tif", name="b")))
    many = tuple(MissionImage(path=f"inputs:{i}.tif", name=f"i{i}", ground=Ground())
                 for i in range(mission_mod.MAX_GROWN))  # fmt: skip
    with pytest.raises(JobFullError):
        growing().with_more(many)
    with pytest.raises(ValueError, match="another image named eo"):
        growing().with_more([MissionImage(path="inputs:b/eo.tif", name="eo", ground=Ground())])
    areas = [_area("a", 35.2, 31.7, 35.3, 31.8), _area("b", 35.2, 31.7, 35.3, 31.8)]
    clipped = growing(aoi={"areas": areas}, adjustment=None)
    assert [u.name for u in clipped.alone("eo@b").units()] == ["eo@a", "eo@b"]


def test_a_worker_sees_an_image_added_and_its_ground_once_fetched(roots: StorageRoots) -> None:
    def growing(path: str, ground: Ground | None) -> Mission:
        m = Mission.model_validate(_mission(images=[{"path": path}], adjustment="image", dem=[],
                                            geoid=None, route="cpu"))  # fmt: skip
        return m.growing(ground)

    q = MemoryOrchestrator()
    here = Ground(dem=("inputs:dem.tif",))
    job_id = q.submit(growing("inputs:eo.tif", here).job_spec())
    tasks = MissionTasks(q, roots)
    lease = q.claim("m/cpu", Resource.CPU)
    assert lease is not None
    assert tasks.mission_of(lease).dem == here.dem
    side = dataclasses.replace(lease, image="side")
    with pytest.raises(PermanentTaskError, match="side is not in its job"):
        tasks.mission_of(side)
    new = growing("inputs:side.tif", Ground()).images
    q.extend(job_id, lambda now: Mission.model_validate_json(now).with_more(new)
             .job_spec(fetch=True, only={"side"}))  # fmt: skip
    with pytest.raises(PermanentTaskError, match="lacks its heights"):
        tasks.mission_of(side)
    later = Ground(dem=("inputs:later.tif",))
    q.change_payload(lease, lambda now: Mission.model_validate_json(now)
                     .with_ground("side", later).payload())  # fmt: skip
    assert tasks.mission_of(side).dem == later.dem
    assert tasks.mission_of(lease).dem == here.dem


def test_a_growing_job_keeps_room_for_what_its_fetches_add(monkeypatch: pytest.MonkeyPatch) -> None:
    body = _mission(images=EO_ONLY, adjustment="image", dem=[], geoid=None)
    m = Mission.model_validate(body).growing(Ground())
    new = [MissionImage(path="inputs:b.tif", name="b", ground=Ground())]
    size = len(m.joined(new).payload)
    monkeypatch.setattr(mission_mod, "MAX_PAYLOAD_BYTES", size + 2 * mission_mod.GROUND_BYTES)
    m.joined(new)
    monkeypatch.setattr(mission_mod, "MAX_PAYLOAD_BYTES", size + mission_mod.GROUND_BYTES)
    with pytest.raises(JobFullError):
        m.joined(new)


def test_a_report_in_a_growing_job_has_its_own_images_log() -> None:
    events = ["submitted by ana with 1 image", "eo: graded A", "eo2: graded B", "1 image added"]
    m = Mission.model_validate(_mission(images=EO_ONLY, adjustment="image"))
    assert m.log_of(m.unit("eo"), events) == events
    grows = m.growing()
    assert grows.log_of(grows.unit("eo"), events) == ["eo: graded A"]
