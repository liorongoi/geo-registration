"""Heights fetched online: GLO-30 tiles and their geoid (georeg.connectors.online_heights),
and missions that take them (georeg.coordinator.height_source)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from tests.unit.test_mcp import MODEL

from georeg.audit import MemoryAuditLog
from georeg.connectors import online_heights
from georeg.connectors.online_heights import GEOID, GLO30, GLO90, HeightsError, OnlineHeights
from georeg.coordinator import api, fetching
from georeg.coordinator.height_source import image_area
from georeg.gcp_library import MemoryGcpLibrary
from georeg.geometry.height import Bounds, HeightService
from georeg.geometry.synthetic import open_rpc_image
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots
from georeg.parsers.rpc_write import rpc_to_rpb
from georeg.pipeline import footprint_bounds
from georeg.settings import Settings
from georeg.transforms import HeightShare, NoHeightsError, TransformError

POSTS = 60  # per degree: small tiles, laid out as GLO-30's
UNDULATION = 20.0


def _tif(path: Path, west: float, north: float, step: float, values: np.ndarray) -> bytes:
    with rasterio.open(path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0],
                       count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(west, north, step, step)) as dst:  # fmt: skip
        dst.write(values.astype(np.float32), 1)
    return path.read_bytes()


class Sites:
    """Stands in for the two download sites: land at ``land``, land held back at 30 m at
    ``held``, and sea everywhere else."""

    def __init__(self, tmp: Path, land: dict[tuple[int, int], float],
                 held: tuple[tuple[int, int], ...] = ()) -> None:  # fmt: skip
        d = 1 / POSTS
        self.files: dict[str, bytes] = {f"{GLO30}/tileList.txt": b"tiles"}
        for (lat, lon), height in land.items():
            # 1/7200 degree: half a GLO-30 post, by which its tiles are off the whole degree.
            self.files[online_heights.tile_url((lat, lon))] = _tif(
                tmp / "t.tif", lon - 1 / 7200, lat + 1 + 1 / 7200, d,
                np.full((POSTS, POSTS), height))  # fmt: skip
        for cell in held:
            self.files[online_heights.tile_url(cell, GLO90)] = b"coarse"
        geoid = _tif(tmp / "g.tif", -180, 90, 1.0, np.full((180, 360), UNDULATION))
        self.files[GEOID.url] = geoid
        self.geoid = replace(GEOID, size=len(geoid), sha256=hashlib.sha256(geoid).hexdigest())
        self.asked: Counter[str] = Counter()
        self.offline = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.offline:
            raise httpx.ConnectError("no route", request=request)
        self.asked[f"{request.method} {request.url}"] += 1
        body = self.files.get(str(request.url))
        return httpx.Response(404) if body is None else httpx.Response(200, content=body)

    def connect(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def _online(tmp_path: Path, sites: Sites, folder: str | None = "in:refs") -> OnlineHeights:
    (tmp_path / "share").mkdir(exist_ok=True)
    return OnlineHeights(StorageRoots({"in": tmp_path / "share"}), lambda: folder,
                         connect=sites.connect, geoid=sites.geoid)  # fmt: skip


@pytest.fixture(autouse=True)
def _no_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("georeg.data.fetch.BACKOFF_BASE", 0.0)


def test_cells_are_named_as_the_publisher_names_them() -> None:
    assert online_heights.tile_url((-35, -59)) == (  # benchmarks/datasets/heights.toml
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_S35_00_W059_00_DEM/"
        "Copernicus_DSM_COG_10_S35_00_W059_00_DEM.tif")  # fmt: skip
    assert online_heights.cells([(34.2, 31.5, 34.9, 32.1)]) == [(31, 34), (32, 34)]
    # At a tile's edge the posts next to it belong to the neighbour.
    assert online_heights.cells([(34.0, 31.5, 34.5, 31.6)]) == [(31, 33), (31, 34)]
    assert online_heights.cells([(179.5, 89.5, 180.0, 90.0)]) == [(89, 179)]
    with pytest.raises(HeightsError, match="more than 100"):
        online_heights.cells([(0.5, 0.5, 40.5, 40.5)])
    with pytest.raises(HeightsError, match="more than 100"):
        online_heights.cells((i + 0.4, 10.4, i + 0.6, 10.6) for i in range(101))


def test_tiles_and_geoid_are_fetched_once(tmp_path: Path) -> None:
    sites = Sites(tmp_path, {(31, 34): 100.0, (31, 35): 300.0})
    online = _online(tmp_path, sites)
    areas: list[Bounds] = [(34.5, 31.4, 34.6, 31.5), (35.1, 31.4, 35.2, 31.5)]
    got = online.mission_dem(areas)
    assert [Path(t).name for t in got.tiles] == [
        "Copernicus_DSM_COG_10_N31_00_E034_00_DEM.tif",
        "Copernicus_DSM_COG_10_N31_00_E035_00_DEM.tif",
    ]
    assert (got.geoid, got.downloaded) == ("in:refs/heights/us_nga_egm08_25.tif", 3)
    asked = sites.asked.copy()
    assert online.mission_dem(areas) == replace(got, downloaded=0)
    assert sites.asked == asked  # kept: nothing asked again, and no internet needed
    left = {p.name for p in (tmp_path / "share/refs/heights").iterdir()}
    assert left == {Path(p).name for p in (*got.tiles, got.geoid)}  # nothing half done


def test_sea_is_zero_above_the_geoid_with_no_seam(tmp_path: Path) -> None:
    sites = Sites(tmp_path, {(32, 35): 50.0})
    online = _online(tmp_path, sites)
    got = online.mission_dem([(34.5, 32.4, 35.5, 32.6)])
    assert [Path(t).name for t in got.tiles] == ["Copernicus_DSM_COG_10_N32_00_E035_00_DEM.tif",
                                                 "sea_N32_00_E034_00.tif"]  # fmt: skip
    share = tmp_path / "share"
    paths = [share / t.removeprefix("in:") for t in (*got.tiles, got.geoid)]
    heights = HeightService.from_files(paths[:-1], paths[-1], (34.5, 32.4, 35.5, 32.6))
    lon = np.linspace(34.5, 35.5, 2001)
    h = heights.heights(lon, np.full(lon.shape, 32.5))
    assert not np.isnan(h).any()
    assert h[lon < 34.95] == pytest.approx(UNDULATION)
    assert h[lon > 35.05] == pytest.approx(50.0 + UNDULATION)
    with pytest.raises(HeightsError, match="only sea"):
        online.mission_dem([(33.4, 32.4, 33.6, 32.6)])


def test_land_held_back_at_30_m_is_refused_not_taken_for_sea(tmp_path: Path) -> None:
    sites = Sites(tmp_path, {(40, 44): 900.0}, held=((40, 45),))
    with pytest.raises(HeightsError, match=r"does not publish .* N40_00_E045_00"):
        _online(tmp_path, sites).mission_dem([(44.5, 40.4, 45.5, 40.6)])
    assert not list((tmp_path / "share/refs/heights").glob("sea_*"))


def test_what_stops_a_fetch_is_said(tmp_path: Path) -> None:
    sites = Sites(tmp_path, {(31, 34): 1.0})
    area: list[Bounds] = [(34.4, 31.4, 34.6, 31.6)]
    with pytest.raises(HeightsError, match="administrator chooses"):
        _online(tmp_path, sites, None).mission_dem(area)
    with pytest.raises(HeightsError, match="nowhere"):
        _online(tmp_path, sites, "nowhere:x").mission_dem(area)
    online = _online(tmp_path, sites)
    assert online.check() is None
    sites.offline = True
    assert (
        online.check() == "copernicus-dem-30m.s3.amazonaws.com cannot be reached from this server"
    )
    with pytest.raises(HeightsError, match="cannot be reached from this server: try again"):
        online.mission_dem(area)
    sites.offline = False
    url = online_heights.tile_url((31, 34))
    good, sites.files[url] = sites.files[url], b"<html>Sign in to the network</html>"
    with pytest.raises(HeightsError, match="not a height tile"):
        online.mission_dem(area)
    sites.files[url] = good
    sites.files[GEOID.url] = sites.files[GEOID.url][::-1]  # the right size, other bytes
    with pytest.raises(HeightsError, match="download failed"):
        _online(tmp_path / "share", sites).mission_dem(area)
    (tmp_path / "share/file").write_bytes(b"")
    with pytest.raises(HeightsError, match="could not be written"):
        _online(tmp_path, sites, "in:file").mission_dem(area)


def test_another_answer_than_not_found_is_no_sea(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403)

    sites = Sites(tmp_path, {})
    monkeypatch.setattr(sites, "connect",
                        lambda: httpx.Client(transport=httpx.MockTransport(refuse)))  # fmt: skip
    online = _online(tmp_path, sites)
    with pytest.raises(HeightsError, match="answered 403"):
        online.mission_dem([(34.4, 31.4, 34.6, 31.6)])


def test_the_finest_tile_gives_the_grid(tmp_path: Path) -> None:
    sites = Sites(tmp_path, {(-51, 10): 1.0, (-50, 10): 2.0})
    got = _online(tmp_path, sites).mission_dem([(10.4, -50.1, 10.6, -49.9)])
    assert "_S50_" in got.tiles[0]
    assert "_S51_" in got.tiles[1]


def test_a_broken_sea_tile_is_not_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sites = Sites(tmp_path, {(32, 35): 50.0})
    monkeypatch.setattr(online_heights, "_write_sea", lambda path, _: path.write_bytes(b"II*"))
    with pytest.raises(HeightsError, match="free disk space"):
        _online(tmp_path, sites).mission_dem([(34.5, 32.4, 35.5, 32.6)])
    assert not list((tmp_path / "share/refs/heights").glob("sea_*"))


def test_a_mission_does_not_wait_long_for_anothers_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    online = _online(tmp_path, Sites(tmp_path, {(31, 34): 1.0}))
    monkeypatch.setattr(online_heights, "WAIT_S", 0.01)
    with online._lock, pytest.raises(HeightsError, match="another mission"):
        online.mission_dem([(34.4, 31.4, 34.6, 31.6)])
    told: list[float] = []

    def tell(share: float) -> None:  # a queued job waits its turn, until it is stopped
        told.append(share)
        raise LookupError

    with online._lock, pytest.raises(LookupError):
        online.mission_dem([(34.4, 31.4, 34.6, 31.6)], tell)
    assert told == [0.0]
    told.clear()
    online.mission_dem([(34.4, 31.4, 34.6, 31.6)], told.append)
    assert told == [0.5]


def test_a_mission_queued_before_online_heights_went_off_does_not_ask_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    a.client.put("/height-source", json={"source": "glo30"})
    job_id = a.submit().json()["job_id"]
    a.client.put("/height-source", json={"source": None})
    a.sites.asked.clear()
    a.fetch()
    assert "turned off" in a.orchestrator.status(job_id).images[0].message
    assert not a.sites.asked


def test_the_area_holds_what_the_worker_reads(tmp_path: Path) -> None:
    with open_rpc_image(tmp_path / "raw.tif", MODEL, np.zeros((1, 1000, 1000), np.uint16)) as src:
        w, s, e, n = footprint_bounds(src, MODEL)
    roots = StorageRoots({"in": tmp_path})
    area = image_area("in:raw.tif", None, roots)
    assert area[0] < w
    assert area[1] < s
    assert area[2] > e
    assert area[3] > n
    (tmp_path / "raw.RPB").write_text(rpc_to_rpb(MODEL))
    given = image_area("in:raw.tif", "in:raw.RPB", roots)
    assert given == pytest.approx(area, abs=1e-6)
    (tmp_path / "bad.tif").write_bytes(b"no image")
    with pytest.raises(HeightsError, match=r"in:bad\.tif: cannot be read"):
        image_area("in:bad.tif", None, roots)


def test_a_copy_open_elsewhere_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def in_use(_src: object, _dest: object) -> None:
        raise PermissionError(13, "in use")

    monkeypatch.setattr(os, "replace", in_use)
    src, dest = tmp_path / "a", tmp_path / "b"
    with pytest.raises(PermissionError):
        online_heights._place(src, dest)
    dest.write_bytes(b"there")
    online_heights._place(src, dest)
    assert dest.read_bytes() == b"there"


class App:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **over: Any) -> None:
        root = tmp_path / "share"
        root.mkdir()
        open_rpc_image(root / "raw.tif", MODEL, np.zeros((1, 1000, 1000), np.uint16)).close()
        (root / "ortho.tif").write_bytes(b"")
        (root / "out").mkdir()
        cell = (int(np.floor(MODEL.lat_off)), int(np.floor(MODEL.lon_off)))
        self.sites = Sites(tmp_path, {cell: 700.0})
        monkeypatch.setattr(OnlineHeights.__init__, "__kwdefaults__",
                            {"connect": self.sites.connect, "geoid": self.sites.geoid})  # fmt: skip
        self.log, self.orchestrator = MemoryAuditLog(), MemoryOrchestrator()
        app = api.create_app(self.orchestrator, StorageRoots({"in": root}), audit=self.log,
                             **({"reference_cache": "in:refs"} | over))  # fmt: skip
        self.client = TestClient(app, base_url="http://127.0.0.1:8000")

    def fetch(self) -> None:
        """Run the queue's downloads, as the coordinator's thread does."""
        worker = self.client.app.state.fetcher.worker()  # type: ignore[attr-defined]
        while worker.run_once():
            pass
        worker.close()

    def submit(self, **over: Any) -> Any:
        return self.client.post("/missions", json={
            "owner": "dana", "images": [{"path": "in:raw.tif"}], "ortho": "in:ortho.tif",
            "output": "in:out", "vendor_ce90_m": 5} | over)  # fmt: skip


def test_missions_take_online_heights_once_turned_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch)
    assert a.client.get("/height-source").json() == {"source": None, "offered": True}
    off = a.submit()
    assert off.status_code == 422
    assert "no height share is set up" in off.text
    assert not a.sites.asked  # nothing goes out until an administrator turns it on
    on = a.client.put("/height-source", json={"source": "glo30"})
    assert on.json() == {"source": "glo30", "offered": True, "problem": None}
    r = a.submit()
    assert r.status_code == 201, r.text
    a.fetch()
    queued = json.loads(a.orchestrator.payload(r.json()["job_id"]))
    assert queued["geoid"] == "in:refs/heights/us_nga_egm08_25.tif"
    assert all(t.startswith("in:refs/heights/Copernicus_DSM") for t in queued["dem"])
    [fetched] = a.log.entries(action="heights.fetch")
    assert fetched.detail == {"tiles": len(queued["dem"]), "downloaded": len(queued["dem"]) + 1}
    [changed] = a.log.entries(action="settings.change")
    assert changed.detail == {"height_source": {"from": None, "to": "glo30"}}
    a.sites.offline = True
    again = a.client.put("/height-source", json={"source": "glo30"}).json()
    assert "cannot be reached" in again["problem"]
    assert a.submit().status_code == 201  # the tiles are here
    assert a.client.put("/height-source", json={"source": None}).json()["problem"] is None
    assert a.submit().status_code == 422


def test_a_share_that_covers_a_part_is_never_bypassed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Share(HeightShare):
        error: TransformError = TransformError("the height share covers 99% of the area")

        def mission_dem(self, bounds: Bounds) -> tuple[tuple[str, ...], str | None]:
            raise self.error

    share = Share(None, StorageRoots(), None)
    monkeypatch.setattr(HeightShare, "terrain", True)
    a = App(tmp_path, monkeypatch, heights=share)
    a.client.put("/height-source", json={"source": "glo30"})
    a.sites.asked.clear()
    r = a.submit()
    assert r.status_code == 422
    assert "covers 99%" in r.text
    assert not a.sites.asked
    share.error = NoHeightsError("the height share has no tiles over the images")
    assert a.submit().status_code == 201


def test_proposed_points_take_online_heights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = MemoryGcpLibrary()
    a = App(tmp_path, monkeypatch, library=library)
    point = {"name": "p", "lon": MODEL.lon_off, "lat": MODEL.lat_off, "source": "gnss",
             "accuracy_m": 0.1}  # fmt: skip
    added = a.client.post("/gcp-library/site", json={"by": "dana", "points": [point]})
    assert added.status_code == 201, added.text
    ask = lambda: a.client.get("/gcp-library/site/proposals", params={"image": "in:raw.tif"})  # noqa: E731
    off = ask()
    assert off.status_code == 422
    assert "give the DEM" in off.text
    a.client.put("/height-source", json={"source": "glo30"})
    [found] = ask().json()
    assert found["height_used"] == pytest.approx(700.0 + UNDULATION)
    a.sites.offline = True
    shutil.rmtree(tmp_path / "share/refs")
    assert "cannot be reached" in ask().text


def test_settings_stay_readable_to_the_version_before() -> None:
    assert "height_source" not in Settings().model_dump_json()
    on = Settings(height_source="glo30")
    assert Settings.model_validate_json(on.model_dump_json()) == on


def test_a_failed_fetch_fails_the_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetching, "RETRY_S", 0.0)
    a = App(tmp_path, monkeypatch)
    a.client.put("/height-source", json={"source": "glo30"})
    a.sites.offline = True
    r = a.submit()
    assert r.status_code == 201, r.text  # queued: the download is its job's
    a.fetch()
    [image] = a.orchestrator.status(r.json()["job_id"]).images
    assert image.state == "failed"
    assert "cannot be reached from this server" in image.message


def test_restricted_mode_offers_no_online_heights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = App(tmp_path, monkeypatch, restricted=api.Restricted("M", ("10.0.0.0/8",)))
    assert a.client.get("/height-source").json() == {"source": None, "offered": False}
    assert a.client.put("/height-source", json={"source": "glo30"}).status_code == 409
    assert not a.sites.asked


@pytest.mark.network
def test_the_real_sites(tmp_path: Path) -> None:
    """Jerusalem's height, and the square of sea west of Tel Aviv, from the real sites."""
    online = OnlineHeights(StorageRoots({"in": tmp_path}), lambda: "in:refs")
    assert online.check() is None
    got = online.mission_dem([(35.2, 31.7, 35.3, 31.8)])
    paths = [tmp_path / t.removeprefix("in:") for t in (*got.tiles, got.geoid)]
    h = HeightService.from_files(paths[:-1], paths[-1], (35.2, 31.7, 35.3, 31.8))
    # The Temple Mount: 740 m above the sea, 18 to 20 m of undulation.
    assert float(h.heights(35.2354, 31.7781)) == pytest.approx(759, abs=10)
    with pytest.raises(HeightsError, match="does not publish"):
        online.mission_dem([(45.4, 40.4, 45.6, 40.6)])
    with pytest.raises(HeightsError, match="only sea"):
        online.mission_dem([(33.4, 32.4, 33.6, 32.6)])
