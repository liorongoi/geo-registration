"""Missions that name a saved map-service connection take their orthophoto from it, fetched
by the coordinator at submission (georeg.coordinator.references; Lior, 14 Dec)."""

from __future__ import annotations

import json
import os
import re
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
from georeg.connectors.http import ServiceClient
from georeg.connectors.library import MemoryConnectionStore, SavedConnection, new_id, seal
from georeg.connectors.reference import (
    Area,
    AreaTooLargeError,
    Reference,
    ReferenceSource,
    open_provider,
)
from georeg.connectors.vault import Vault
from georeg.coordinator import api, references
from georeg.coordinator.basemap_reference import SATELLITE, fetch_satellite
from georeg.coordinator.references import ELSEWHERE_S, UNCLAIMED_S, References
from georeg.geometry.rpc import gsd_m
from georeg.geometry.synthetic import open_rpc_image
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.mission import MissionImage
from georeg.jobs.storage import StorageRoots


class Fake:
    """Stands in for the map service: writes a small orthophoto where asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[ReferenceSource, Area, Path]] = []
        self.error: Exception | None = None
        self.missing = 0

    def __call__(self, source: ReferenceSource, area: Area, folder: Path, **_: object) -> Reference:
        self.calls.append((source, area, folder))
        if self.error is not None:
            raise self.error
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "ref-1.tif"
        at = from_origin(area.west, area.north, 1e-3, 1e-3)
        with rasterio.open(path, "w", driver="GTiff", width=8, height=8, count=1,
                           dtype="uint8", crs="EPSG:4326", transform=at) as dst:  # fmt: skip
            dst.write(np.zeros((1, 8, 8), np.uint8))
        return Reference(path, False, None, "z18", 4, self.missing, None)  # type: ignore[arg-type]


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

    def submit(self, **over: Any) -> Any:
        body = {"owner": "dana", "images": [{"path": "in:raw.tif"}], "ortho": None,
                "ortho_connection": self.cid, "dem": ["in:dem.tif"], "output": "in:out",
                "vendor_ce90_m": 5} | over  # fmt: skip
        return self.client.post("/missions", json=body)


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


def test_a_service_with_no_picture_there_is_refused_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.links.acknowledge(a.cid, "admin")
    a.fake.missing = 4
    r = a.submit()
    assert r.status_code == 422
    assert "Ortho: it has no picture of the images' area" in r.text
    assert not list((tmp_path / "refs").rglob("*.tif"))  # asked again next time
    a.fake.missing = 3
    assert a.submit().status_code == 201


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


@pytest.mark.parametrize(
    ("missing", "zoom"),
    [({18: 0}, 18), ({18: 4, 17: 1}, 17), ({18: 3, 17: 4, 16: 4}, 18), ({17: 0}, 17)],
)
def test_the_satellite_map_steps_up_a_level_where_it_must(
    tmp_path: Path, missing: dict[int, int], zoom: int
) -> None:
    """``missing``: of 4 pieces at each level; a level not named is too large to fetch."""

    def fetch(source: ReferenceSource, _: Area, folder: Path) -> Reference:
        z = source.layer.max_zoom  # type: ignore[union-attr]
        if z not in missing:
            raise AreaTooLargeError("too large")
        path = folder / f"{z}.tif"
        path.touch()
        return Reference(path, False, None, str(z), 4, missing[z], None)  # type: ignore[arg-type]

    area = Area(34.0, 32.0, 34.1, 32.1, 0.3)
    ref = fetch_satellite(fetch, SATELLITE.source, area, tmp_path)
    assert ref.level == str(zoom)
    assert ref.path.exists()
    missing.clear()
    with pytest.raises(AreaTooLargeError):
        fetch_satellite(fetch, SATELLITE.source, area, tmp_path)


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
    assert r.status_code == 422
    assert "could not be written (OSError)" in r.text


def test_images_across_the_antimeridian_are_refused(tmp_path: Path) -> None:
    roots = StorageRoots({"in": tmp_path})
    rings = {"in:a.tif": [(179.9, 1.0), (-179.9, 1.0), (-179.9, 0.9), (179.9, 0.9)]}
    with (
        patch.object(references, "footprints", lambda paths: rings),
        pytest.raises(references.OrthoRefusedError, match="antimeridian"),
    ):
        references.images_bounds([MissionImage(path="in:a.tif")], roots)  # type: ignore[call-arg]
