from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from georeg.audit import MemoryAuditLog
from georeg.coordinator import api
from georeg.coordinator.auth import LocalAdmin, Sessions, SignIn, User
from georeg.geometry.synthetic import open_rpc_image, scene_model
from georeg.jobs import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots
from georeg.watch import WatchService


class Directory:
    def authenticate(self, name: str, password: str) -> User | None:
        if password != f"{name}-pw":
            return None
        return User(name, name.title(), admin=name == "root")


class Parts:
    def __init__(self, tmp_path: Path) -> None:
        self.share = tmp_path / "share"
        (self.share / "incoming").mkdir(parents=True)
        for name in ("ortho.tif", "dem.tif"):
            (self.share / name).write_bytes(b"x")
        (tmp_path / "out").mkdir()
        roots = StorageRoots({"data": self.share, "out": tmp_path / "out"})
        self.log = MemoryAuditLog()
        self.queue = MemoryOrchestrator()
        access = api.Access(SignIn(Directory(), LocalAdmin(None)), Sessions(),
                            hosts=("georeg.example.test",), secure=False)  # fmt: skip
        app = api.create_app(self.queue, roots, audit=self.log, access=access)
        self.watch: WatchService = app.state.watch
        self.client = TestClient(app, base_url="http://georeg.example.test")

    def sign_in(self, name: str) -> None:
        self.client.cookies.clear()
        r = self.client.post("/login", json={"name": name, "password": f"{name}-pw"})
        assert r.status_code == 200

    def deliver(self, name: str) -> None:
        path = self.share / "incoming" / name
        data = np.random.default_rng(len(name)).integers(0, 255, (1, 32, 32), dtype=np.uint8)
        open_rpc_image(path, scene_model(), data).close()

    def scan_twice(self, fid: str) -> None:
        for _ in range(2):
            folder = self.watch.store.folder(fid)
            assert folder is not None
            self.watch.scan(folder)


PROFILE = {"ortho": "data:ortho.tif", "dem": ["data:dem.tif"], "output": "out:watch",
           "vendor_ce90_m": 5.0}  # fmt: skip
NEW: dict[str, Any] = {"name": "Deliveries", "folder": "data:incoming", "mode": "manual",
                       "interval_s": 60, "profile": PROFILE}  # fmt: skip
AREA = {"areas": [{"name": "site", "geometry": {"type": "Polygon", "coordinates": [
    [[34.0, 31.0], [34.1, 31.0], [34.1, 31.1], [34.0, 31.0]]]}}]}  # fmt: skip


@pytest.fixture
def parts(tmp_path: Path) -> Parts:
    return Parts(tmp_path)


def test_owner_defines_a_folder_and_submits_what_arrives(parts: Parts) -> None:
    c = parts.client
    parts.sign_in("dana")
    r = c.post("/watch-folders", json=NEW)
    assert r.status_code == 201, r.text
    fid = r.json()["id"]
    assert r.json()["owner"] == "dana"
    assert r.json()["state"] == "watching"
    parts.deliver("IMG_01.tif")
    parts.scan_twice(fid)
    [product] = c.get(f"/watch-folders/{fid}/products").json()
    assert product["state"] == "ready"
    assert c.get(f"/watch-folders/{fid}").json()["products"] == {"found": 1, "ready": 1}
    r = c.post(f"/watch-folders/{fid}/products/{product['id']}/submit", json={"aoi": AREA})
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    assert parts.queue.status(job_id).owner == "dana"
    r = c.post(f"/watch-folders/{fid}/products/{product['id']}/submit", json={})
    assert r.status_code == 409  # submitted already
    events = [n["event"] for n in c.get("/watch-notices").json()]
    assert events == ["queued", "arrived"]
    actions = [e.action for e in parts.log.entries()]
    assert {"watch.add", "watch.found", "watch.submit", "mission.submit"} <= set(actions)


def test_other_users_do_not_see_a_folder(parts: Parts) -> None:
    c = parts.client
    parts.sign_in("dana")
    fid = c.post("/watch-folders", json=NEW).json()["id"]
    parts.sign_in("erin")
    assert c.get("/watch-folders").json() == []
    assert c.get(f"/watch-folders/{fid}").status_code == 404
    assert c.post(f"/watch-folders/{fid}/pause").status_code == 404
    assert c.delete(f"/watch-folders/{fid}").status_code == 404
    assert c.get("/watch-notices").json() == []
    parts.sign_in("root")  # an administrator sees and changes every folder
    assert [f["id"] for f in c.get("/watch-folders").json()] == [fid]
    assert c.post(f"/watch-folders/{fid}/pause").json()["state"] == "paused"


def test_pause_resume_stop_change_and_delete(parts: Parts) -> None:
    c = parts.client
    parts.sign_in("dana")
    fid = c.post("/watch-folders", json=NEW).json()["id"]
    assert c.post(f"/watch-folders/{fid}/pause").json()["state"] == "paused"
    assert list(parts.watch.due()) == []
    assert c.post(f"/watch-folders/{fid}/resume").json()["state"] == "watching"
    assert c.post(f"/watch-folders/{fid}/stop").json()["state"] == "stopped"
    assert c.post(f"/watch-folders/{fid}/explode").status_code == 422
    changed = {**NEW, "name": "Renamed", "mode": "automatic"}
    r = c.put(f"/watch-folders/{fid}", json=changed)
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "Renamed"
    assert c.delete(f"/watch-folders/{fid}").status_code == 204
    assert c.get(f"/watch-folders/{fid}").status_code == 404


def test_refusals(parts: Parts) -> None:
    c = parts.client
    parts.sign_in("dana")
    assert c.post("/watch-folders", json={**NEW, "folder": "data:nothing"}).status_code == 422
    assert c.post("/watch-folders", json={**NEW, "folder": "nope:x"}).status_code == 422
    assert c.post("/watch-folders", json={**NEW, "mode": "automatic",
                                          "profile": None}).status_code == 422  # fmt: skip
    fid = c.post("/watch-folders", json=NEW).json()["id"]
    assert c.post("/watch-folders", json=NEW).status_code == 409  # the name is taken
    assert c.post(f"/watch-folders/{fid}/products/nope/submit", json={}).status_code == 404


def test_a_refused_product_says_why(parts: Parts) -> None:
    c = parts.client
    parts.sign_in("dana")
    fid = c.post("/watch-folders", json=NEW).json()["id"]
    parts.deliver("IMG_01.tif")
    parts.scan_twice(fid)
    [product] = c.get(f"/watch-folders/{fid}/products").json()
    (parts.share / "ortho.tif").unlink()
    r = c.post(f"/watch-folders/{fid}/products/{product['id']}/submit", json={})
    assert r.status_code == 422
    assert "ortho.tif" in r.json()["detail"]
    [again] = c.get(f"/watch-folders/{fid}/products").json()
    assert again["state"] == "failed"


def test_automatic_mode_submits_through_the_queue(parts: Parts) -> None:
    c = parts.client
    parts.sign_in("dana")
    fid = c.post("/watch-folders", json={**NEW, "mode": "automatic"}).json()["id"]
    parts.deliver("IMG_02.tif")
    parts.scan_twice(fid)
    [product] = c.get(f"/watch-folders/{fid}/products").json()
    assert product["state"] == "submitted"
    job = parts.queue.status(product["job_id"])
    assert job.owner == "dana"


def test_a_folder_never_reaches_another_users_results(parts: Parts, tmp_path: Path) -> None:
    c = parts.client
    parts.sign_in("dana")
    fid = c.post("/watch-folders", json=NEW).json()["id"]
    parts.deliver("IMG_01.tif")
    parts.scan_twice(fid)
    [product] = c.get(f"/watch-folders/{fid}/products").json()
    job_id = c.post(f"/watch-folders/{fid}/products/{product['id']}/submit",
                    json={}).json()["job_id"]  # fmt: skip
    (tmp_path / "out" / "watch" / job_id).mkdir(parents=True)
    parts.sign_in("erin")
    theirs = {**NEW, "name": "Peek", "folder": f"out:watch/{job_id}"}
    assert c.post("/watch-folders", json=theirs).status_code == 404
    profile = {**PROFILE, "ortho": f"out:watch/{job_id}/IMG_01/ortho.tif"}
    assert c.post("/watch-folders", json={**NEW, "profile": profile}).status_code == 404


def test_the_scanner_refuses_another_users_results(parts: Parts, tmp_path: Path) -> None:
    c = parts.client
    parts.sign_in("dana")
    fid = c.post("/watch-folders", json=NEW).json()["id"]
    parts.deliver("IMG_01.tif")
    parts.scan_twice(fid)
    [product] = c.get(f"/watch-folders/{fid}/products").json()
    job_id = c.post(f"/watch-folders/{fid}/products/{product['id']}/submit",
                    json={}).json()["job_id"]  # fmt: skip
    results = tmp_path / "out" / "watch" / job_id
    results.mkdir(parents=True)
    open_rpc_image(results / "out.tif", scene_model(),
                   np.zeros((1, 16, 16), np.uint8)).close()  # fmt: skip
    parts.sign_in("erin")  # watches the whole output folder, automatically
    wide = {**NEW, "name": "All", "folder": "out:watch", "mode": "automatic"}
    eid = c.post("/watch-folders", json=wide).json()["id"]
    parts.scan_twice(eid)
    assert c.get(f"/watch-folders/{eid}/products").json() == []  # never looked at
