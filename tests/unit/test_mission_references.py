"""Missions that name a saved map-service connection take their orthophoto from it, fetched
by the coordinator at submission (georeg.coordinator.references; Lior, 14 Dec)."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from tests.unit.test_mcp import MODEL, _dem

from georeg.audit import MemoryAuditLog
from georeg.connectors.http import ServiceClient, UnreachableError
from georeg.connectors.library import MemoryConnectionStore, SavedConnection, new_id, seal
from georeg.connectors.reference import (
    Area,
    Reference,
    ReferenceSource,
    open_provider,
)
from georeg.connectors.vault import Vault
from georeg.coordinator import api, fetching, references
from georeg.coordinator.references import ELSEWHERE_S, UNCLAIMED_S, References
from georeg.geometry.rpc import gsd_m
from georeg.geometry.synthetic import open_rpc_image
from georeg.jobs.memory import MAX_ATTEMPTS, MemoryOrchestrator
from georeg.jobs.mission import Mission, MissionImage
from georeg.jobs.model import ImageSpec, JobFullError, JobSpec, Resource, StageSpec
from georeg.jobs.storage import StorageRoots


class Fake:
    """Stands in for the map service: writes a small orthophoto where asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[ReferenceSource, Area, Path]] = []
        self.error: Exception | None = None

    def __call__(self, source: ReferenceSource, area: Area, folder: Path, **kw: Any) -> Reference:
        self.calls.append((source, area, folder))
        return self.answer(source, area, folder, **kw)

    def answer(self, _: ReferenceSource, area: Area, folder: Path, **_kw: Any) -> Reference:
        if self.error is not None:
            raise self.error
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "ref-1.tif"
        at = from_origin(area.west, area.north, 1e-3, 1e-3)
        with rasterio.open(path, "w", driver="GTiff", width=8, height=8, count=1,
                           dtype="uint8", crs="EPSG:4326", transform=at) as dst:  # fmt: skip
            dst.write(np.zeros((1, 8, 8), np.uint8))
        return Reference(path, False, None, "z18", 4, 0, None)  # type: ignore[arg-type]


class App:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, *, cache: bool = True,
                 folder: str | None = "in:refs") -> None:  # fmt: skip
        open_rpc_image(root / "raw.tif", MODEL,
                       np.zeros((1, 1000, 1000), dtype=np.uint16)).close()  # fmt: skip
        _dem(root / "dem.tif")
        (root / "out").mkdir()
        self.roots = StorageRoots({"in": root})
        self.fake = Fake()
        monkeypatch.setattr(references, "fetch_reference", self.fake)
        self.links, self.vault = MemoryConnectionStore(), Vault.ephemeral()
        saved = SavedConnection.model_validate({
            "name": "Ortho", "cache_allowed": cache,
            "source": {"connection": {"url": "https://wmts.test/geo/wmts",
                                      "auth": {"kind": "basic", "username": "me",
                                               "password": "pw"}},
                       "layer": {"kind": "xyz", "template": "{z}/{x}/{y}.png"}},
        })  # fmt: skip
        self.cid = new_id()
        self.links.add(seal(saved, self.vault, self.cid), "admin", self.cid)
        self.log = MemoryAuditLog()
        self.orchestrator = MemoryOrchestrator()
        app = api.create_app(self.orchestrator, self.roots, audit=self.log,
                             connections=(self.links, self.vault),
                             reference_cache=folder)  # fmt: skip
        self.client = TestClient(app, base_url="http://127.0.0.1:8000")

    def fetch(self) -> None:
        """Run the queue's downloads, as the coordinator's thread does."""
        worker = self.client.app.state.fetcher.worker()  # type: ignore[attr-defined]
        while worker.run_once():
            pass
        worker.close()

    def submit(self, **over: Any) -> Any:
        key = over.pop("key", None)
        body = {"owner": "dana", "images": [{"path": "in:raw.tif"}], "ortho": None,
                "ortho_connection": self.cid, "dem": ["in:dem.tif"], "output": "in:out",
                "vendor_ce90_m": 5} | over  # fmt: skip
        headers = {} if key is None else {"Idempotency-Key": key}
        return self.client.post("/missions", json=body, headers=headers)


def test_a_mission_takes_its_orthophoto_from_a_saved_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    r = a.submit()
    assert r.status_code == 422
    assert "not yet acknowledged the terms of Ortho" in r.text  # FR-CON-007
    a.links.acknowledge(a.cid, "admin")
    r = a.submit()
    assert r.status_code == 201, r.text
    assert a.fake.calls == []  # queued at once, before anything is downloaded
    assert a.orchestrator.claim("w/cpu", Resource.CPU) is None  # nothing for a worker yet
    a.fetch()
    lease = a.orchestrator.claim("w/cpu", Resource.CPU)
    assert lease is not None
    assert lease.kind == "register"
    queued = json.loads(a.orchestrator.payload(r.json()["job_id"]))
    assert queued["ortho"] == f"in:refs/services/{a.cid}/ref-1.tif"
    assert queued["ortho_connection"] == a.cid
    [(source, area, _)] = a.fake.calls
    assert source.connection.auth is not None  # opened from the vault, with its password
    assert area.gsd_m == pytest.approx(gsd_m(MODEL, MODEL.height_off))
    lon, lat = MODEL.lon_off, MODEL.lat_off
    assert area.west < lon < area.east
    assert area.south < lat < area.north
    [fetched] = a.log.entries(action="reference.fetch")
    assert fetched.detail["kept"] is True
    assert "pw" not in json.dumps(fetched.detail)
    both = a.submit(ortho="in:dem.tif")
    assert both.status_code == 422
    assert "not both" in both.text
    unknown = a.submit(ortho_connection="0" * 32)
    assert unknown.status_code == 422
    assert "no saved connection" in unknown.text


def test_the_satellite_basemap_gives_an_orthophoto_once_its_warning_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    assert [c["basemap"] for c in a.client.get("/connections").json()] == [False]
    first = a.client.post("/basemap-reference")
    assert first.status_code == 200, first.text
    saved = first.json()
    assert saved["basemap"]
    assert saved["terms_acknowledged"]
    assert a.client.post("/basemap-reference").json()["id"] == saved["id"]  # the same one
    assert len(a.client.get("/connections").json()) == 2
    [entry] = a.log.entries(action="connection.acknowledge_terms")
    assert entry.detail == {"basemap_warning": "accepted"}
    r = a.submit(ortho_connection=saved["id"])
    assert r.status_code == 201, r.text
    a.fetch()
    [(source, _, folder)] = a.fake.calls
    assert folder.parent.name == "once"  # no copy outlives its job
    with ServiceClient(source.connection) as client:
        plan = open_provider(client, source.layer).plan(Area(34.78, 32.07, 34.79, 32.08, 0.3))
    assert plan.level.startswith("18 ")
    assert re.fullmatch(
        r"https://server\.arcgisonline\.com/ArcGIS/rest/services/World_Imagery/MapServer"
        r"/tile/18/\d+/\d+\?blankTile=false", plan.pieces[0].url)  # fmt: skip


def test_without_basemaps_the_satellite_map_is_not_let(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    saved = a.client.post("/basemap-reference").json()
    # The same server, started again with --no-basemap.
    app = api.create_app(a.orchestrator, a.roots, connections=(a.links, a.vault),
                         reference_cache="in:refs", basemaps=False)  # fmt: skip
    a.client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert a.client.post("/basemap-reference").status_code == 409
    assert [c["id"] for c in a.client.get("/connections").json()] == [a.cid]
    r = a.submit(ortho_connection=saved["id"])
    assert r.status_code == 422
    assert "online basemaps are off" in r.text
    assert a.fake.calls == []


def test_without_a_reference_folder_a_connection_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch, folder=None)
    a.links.acknowledge(a.cid, "admin")
    r = a.submit()
    assert r.status_code == 422
    assert "administrator chooses the folder" in r.text
    assert a.fake.calls == []


def test_a_file_that_may_not_be_kept_goes_with_its_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch, cache=False)
    a.links.acknowledge(a.cid, "admin")
    r = a.submit()
    assert r.status_code == 201, r.text
    job_id = r.json()["job_id"]
    a.fetch()
    stored = json.loads(a.orchestrator.payload(job_id))["ortho"]
    assert stored.startswith("in:refs/once/")
    folder = a.roots.resolve(stored).parent
    assert (folder / "job").read_text() == job_id
    refs = References(a.links, a.vault, a.roots, "in:refs")
    theirs = a.roots.resolve("in:refs/once/survey")  # a user's own, in a folder chosen later
    theirs.mkdir()
    os.utime(theirs, (0, 0))
    assert refs.sweep(lambda j: False) == 0  # still there: it may be re-run
    assert folder.exists()
    assert a.client.delete(f"/jobs/{job_id}").status_code == 204
    assert not folder.exists()  # gone with its job
    # A fetch no job claimed (its mission refused afterwards) goes after a while.
    orphan = a.roots.resolve("in:refs/once/" + "c" * 32)
    orphan.mkdir(parents=True)
    (orphan / "ref-1.tif").write_bytes(b"x")
    assert refs.sweep(lambda j: True) == 0
    old = orphan.stat().st_mtime - UNCLAIMED_S - 1
    os.utime(orphan, (old, old))
    assert refs.sweep(lambda j: True) == 1
    assert not orphan.exists()
    assert theirs.exists()


def test_another_servers_file_is_not_taken_for_left_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch, cache=False)  # its queue, in memory, knows its jobs only
    a.links.acknowledge(a.cid, "admin")
    job_id = a.submit().json()["job_id"]
    a.fetch()
    other = a.roots.resolve("in:refs/once/" + "d" * 32)
    other.mkdir()
    (other / "job").write_text("another-servers-job")
    a.client.delete(f"/jobs/{job_id}").raise_for_status()
    assert other.exists()
    old = other.stat().st_mtime - ELSEWHERE_S - 1
    os.utime(other, (old, old))
    a.client.delete(f"/jobs/{a.submit().json()['job_id']}").raise_for_status()
    assert not other.exists()


def test_refusals_say_what_to_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    missing = a.submit(images=[{"path": "in:typo.tif"}])
    assert missing.status_code == 422
    assert "in:typo.tif: no such file" in missing.text  # not "name the DEM tiles"

    a.fake.error = OSError(28, "No space left on device")  # the reference folder full
    r = a.submit()
    assert r.status_code == 201
    a.fetch()
    [image] = a.orchestrator.status(r.json()["job_id"]).images
    assert image.state == "failed"
    assert "fetch failed: Ortho: the orthophoto could not be written (OSError)" in image.message


def _two_images(a: App, root: Path) -> str:
    shutil.copy(root / "raw.tif", root / "raw2.tif")
    r = a.submit(images=[{"path": "in:raw.tif"}, {"path": "in:raw2.tif"}])
    assert r.status_code == 201, r.text
    return str(r.json()["job_id"])


def test_a_jobs_images_share_one_download_and_its_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    a.fake.error = OSError(28, "No space left on device")
    job_id = _two_images(a, tmp_path)
    a.fetch()
    status = a.orchestrator.status(job_id)
    assert [i.state for i in status.images] == ["failed", "failed"]
    assert len(a.fake.calls) == 1
    a.fake.error = None  # room was made: run again
    a.orchestrator.rerun(job_id)
    a.fetch()
    assert [i.stage for i in a.orchestrator.status(job_id).images] == [1, 1]
    assert len(a.fake.calls) == 2


def test_a_download_ends_when_its_job_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    monkeypatch.setattr(fetching, "TELL_S", 0.02)
    told: list[str] = []

    def slow(*args: Any, progress: Any, **_: object) -> Reference:
        progress(0.4)
        time.sleep(0.5)  # the heartbeat sends it
        [image] = a.orchestrator.status(job_id).images
        told.append(image.message)
        a.orchestrator.stop(job_id)
        time.sleep(0.5)
        progress(0.5)
        raise AssertionError("it was stopped")

    monkeypatch.setattr(a.fake, "answer", slow)
    job_id = a.submit().json()["job_id"]
    a.fetch()
    assert told == ["fetching the orthophoto from Ortho (40%)"]
    assert a.orchestrator.status(job_id).state == "stopped"
    assert json.loads(a.orchestrator.payload(job_id))["ortho"] is None


def test_a_mission_sent_again_with_its_key_is_one_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    first, again, other = (a.submit(key=k * 32).json()["job_id"] for k in "aab")
    assert first == again != other
    theirs = a.submit(key="a" * 32, owner="noa").json()["job_id"]
    changed = a.submit(key="a" * 32, vendor_ce90_m=6).json()["job_id"]
    assert len({first, other, theirs, changed}) == 4
    assert len(a.orchestrator.jobs()) == 4
    assert len(a.log.entries(action="mission.submit")) == 4
    assert a.submit(key="no spaces allowed").status_code == 422


def test_the_fetcher_runs_until_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    job_id = a.submit().json()["job_id"]
    fetcher = a.client.app.state.fetcher  # type: ignore[attr-defined]
    fetcher.start()
    fetcher.start()  # already on
    try:
        for _ in range(200):
            if a.orchestrator.status(job_id).images[0].stage == 1:
                break
            time.sleep(0.05)
    finally:
        fetcher.stop()
        fetcher.stop()
    assert a.orchestrator.status(job_id).images[0].stage == 1


def test_a_job_that_is_no_mission_has_nothing_to_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    stages = (StageSpec("fetch", Resource.COORDINATOR),)
    job_id = a.orchestrator.submit(JobSpec("dana", (ImageSpec("a", stages),)))
    a.fetch()
    assert "carries no mission" in a.orchestrator.status(job_id).images[0].message


def test_images_across_the_antimeridian_are_refused(tmp_path: Path) -> None:
    roots = StorageRoots({"in": tmp_path})
    rings = {"in:a.tif": [(179.9, 1.0), (-179.9, 1.0), (-179.9, 0.9), (179.9, 0.9)]}
    with (
        patch.object(references, "footprints", lambda paths: rings),
        pytest.raises(references.OrthoRefusedError, match="antimeridian"),
    ):
        references.images_bounds([MissionImage(path="in:a.tif")], roots)  # type: ignore[call-arg]


def test_a_service_out_of_reach_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    monkeypatch.setattr(fetching, "RETRY_S", 0.0)
    a.fake.error = UnreachableError("wmts.test: cannot be reached")
    job_id = _two_images(a, tmp_path)
    worker = a.client.app.state.fetcher.worker()  # type: ignore[attr-defined]
    assert worker.run_once()
    assert a.orchestrator.status(job_id).images[0].state != "failed"
    a.fake.error = None
    a.fetch()
    assert [i.stage for i in a.orchestrator.status(job_id).images] == [1, 1]
    a.fake.error, a.fake.calls = UnreachableError("wmts.test: cannot be reached"), []
    job_id = _two_images(a, tmp_path)
    a.fetch()
    assert [i.state for i in a.orchestrator.status(job_id).images] == ["failed", "failed"]
    assert len(a.fake.calls) <= 2 * MAX_ATTEMPTS - 1


def test_a_refusal_some_images_missed_does_not_outlive_a_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    a.fake.error = OSError(28, "No space left on device")
    job_id = _two_images(a, tmp_path)
    worker = a.client.app.state.fetcher.worker()  # type: ignore[attr-defined]
    assert worker.run_once()
    a.orchestrator.stop(job_id)  # before the second image is told
    a.fake.error = None
    a.orchestrator.rerun(job_id)
    a.fetch()
    assert [i.stage for i in a.orchestrator.status(job_id).images] == [1, 1]


def test_a_file_whose_job_was_deleted_meanwhile_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch, cache=False)
    a.links.acknowledge(a.cid, "admin")
    answer = a.fake.answer

    def deleted(*args: Any, **kw: Any) -> Reference:
        made = answer(*args, **kw)
        a.orchestrator.delete(job_id)
        return made

    monkeypatch.setattr(a.fake, "answer", deleted)
    job_id = a.submit().json()["job_id"]
    a.fetch()
    assert a.fake.calls
    assert not list((tmp_path / "refs/once").iterdir())


def test_a_download_outlasts_a_queue_out_of_reach_but_not_the_fetchers_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    monkeypatch.setattr(fetching, "TELL_S", 0.02)
    fetcher = a.client.app.state.fetcher  # type: ignore[attr-defined]
    renew, seen = a.orchestrator.renew, []

    def slow(*args: Any, progress: Any, **_: object) -> Reference:
        monkeypatch.setattr(a.orchestrator, "renew", down)
        progress(0.4)
        time.sleep(0.2)
        progress(0.4)
        monkeypatch.setattr(a.orchestrator, "renew", renew)
        seen.append("went on")
        fetcher._closing.set()
        progress(0.5)
        raise AssertionError("the fetcher was stopped")

    def down(*_: object) -> None:
        raise ConnectionError("the database restarts")

    monkeypatch.setattr(a.fake, "answer", slow)
    job_id = a.submit().json()["job_id"]
    assert fetcher.worker().run_once()
    assert seen == ["went on"]
    assert a.orchestrator.status(job_id).images[0].state == "running"  # queued again


def test_downloads_cut_off_are_cleared_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a = App(tmp_path, monkeypatch)
    refs = References(a.links, a.vault, a.roots, "in:refs")
    old = [tmp_path / "refs/services/x/.ref-1.a.part.tif", tmp_path / "refs/heights/.part-1/a.tif"]
    kept = [tmp_path / "refs/services/x/ref-1.tif", tmp_path / "refs/services/y/.ref-2.b.part.tif"]
    for f in (*old, *kept):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    for f in (old[0], old[1].parent, kept[0]):
        os.utime(f, (0, 0))
    refs.sweep_parts()
    assert not any(f.exists() for f in old)
    assert all(f.exists() for f in kept)


def test_an_image_added_to_a_job_gets_an_orthophoto_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch, cache=False)
    a.links.acknowledge(a.cid, "admin")
    add = a.client.app.state.workflows.submit  # type: ignore[attr-defined]
    job_id = "e" * 32

    def mission(name: str) -> Mission:
        return Mission.model_validate({
            "owner": "dana", "images": [{"path": "in:raw.tif", "name": name}], "ortho": None,
            "ortho_connection": a.cid, "dem": ["in:dem.tif"], "output": "in:out",
            "vendor_ce90_m": 5, "adjustment": "image"})  # fmt: skip

    def orthos() -> dict[str, str | None]:
        m = Mission.model_validate_json(a.orchestrator.payload(job_id))
        assert m.ortho is None
        return {i.name: i.ground.ortho if i.ground else "none" for i in m.images}

    add(mission("one"), job_id, join=False)
    assert orthos() == {"one": None}
    a.fetch()
    first = orthos()["one"]
    assert first
    add(mission("two"), job_id, join=True)
    a.fetch()
    both = orthos()
    assert both["one"] == first
    assert both["two"] not in {None, first}
    # One that cannot be had fails alone.
    a.fake.error = OSError(28, "No space left on device")
    add(mission("three"), job_id, join=True)
    a.fetch()
    states = {i.name: str(i.state) for i in a.orchestrator.status(job_id).images}
    assert states == {"one": "running", "two": "running", "three": "failed"}
    a.fake.error = None
    add(mission("three"), job_id, join=True)  # tried again
    a.fetch()
    assert orthos()["three"]


def test_a_request_cannot_set_an_images_own_ground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    image = {"path": "in:raw.tif", "ground": {"ortho": "in:dem.tif"}}
    (tmp_path / "o.tif").write_bytes(b"x")
    r = a.submit(images=[image], adjustment="image", ortho="in:o.tif", ortho_connection=None)
    assert r.status_code == 201, r.text
    assert "ground" not in a.orchestrator.payload(r.json()["job_id"])


def test_an_image_does_not_join_a_job_of_another_marking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    add = a.client.app.state.workflows.submit  # type: ignore[attr-defined]
    m = Mission.model_validate({
        "owner": "dana", "images": [{"path": "in:raw.tif"}], "ortho": None,
        "ortho_connection": a.cid, "dem": ["in:dem.tif"], "output": "in:out",
        "vendor_ce90_m": 5, "adjustment": "image"})  # fmt: skip
    spec = m.growing().model_copy(update={"marking": "SECRET"}).job_spec(fetch=True)
    job_id = a.orchestrator.submit(spec)
    with pytest.raises(JobFullError, match="marking"):
        add(m, job_id, join=True)
