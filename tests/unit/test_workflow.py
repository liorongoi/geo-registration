"""Mission workflows (georeg.workflow): the four modes, what each takes, what becomes of it,
and the routes."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pydantic
import pytest
from fastapi.testclient import TestClient

from georeg.audit import MemoryAuditLog
from georeg.connectors.library import MemoryConnectionStore, SavedConnection, new_id, seal
from georeg.connectors.stac import StacItem
from georeg.connectors.vault import Vault
from georeg.coordinator import api
from georeg.coordinator import image_search as routes
from georeg.coordinator.auth import LocalAdmin, Sessions, SignIn, User
from georeg.coordinator.image_search import DownloadsFolder
from georeg.geometry.synthetic import open_rpc_image, scene_model
from georeg.jobs import MemoryOrchestrator
from georeg.jobs.mission import MissionImage
from georeg.jobs.model import Resource
from georeg.jobs.storage import StorageRoots
from georeg.workflow import SETTLE_S, WorkflowIn, WorkflowService, _names, cover_of

ROOT = "https://stac.test/api/"
NOW = datetime(2026, 6, 30, 12, tzinfo=UTC)
PROFILE = {"ortho": "data:ortho.tif", "dem": ["data:dem.tif"], "output": "out:w",
           "vendor_ce90_m": 5.0}  # fmt: skip


def box(w: float, s: float, e: float, n: float) -> dict[str, Any]:
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


AREA = box(34.0, 31.0, 34.1, 31.1)


class Catalogue:
    """A STAC API that answers a search by its dates, as a real one does."""

    def __init__(self, image: bytes) -> None:
        self.items: list[dict[str, Any]] = []
        self.image, self.down, self.searches = image, False, 0

    def add(self, name: str, at: str, footprint: Any = AREA, **props: Any) -> None:
        self.items.append({
            "type": "Feature", "id": name, "collection": "c", "geometry": footprint,
            "properties": {"datetime": at, **props},
            "assets": {"image": {"href": f"{ROOT}files/{name}.tif", "roles": ["data"]}},
        })  # fmt: skip

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if self.down:
            return httpx.Response(503)
        if path == "/api/search":
            self.searches += 1
            body = json.loads(request.content)
            lo, hi = body["datetime"].split("/")
            mine = [i for i in self.items if lo <= i["properties"]["datetime"] <= hi]
            return httpx.Response(200, json={"features": mine, "links": []})
        if "/items/" in path:
            [found] = [i for i in self.items if i["id"] == path.rsplit("/", 1)[-1]]
            return httpx.Response(200, json=found)
        return httpx.Response(200, content=self.image)


class Directory:
    def authenticate(self, name: str, password: str) -> User | None:
        return User(name, name.title(), admin=name == "root") if password == "pw" else None


class Parts:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, held: bool = True,
                 sign_in: bool = False) -> None:  # fmt: skip
        self.share = tmp_path / "share"
        (self.share / "incoming").mkdir(parents=True)
        (tmp_path / "out").mkdir()
        for name in ("ortho.tif", "dem.tif"):
            (self.share / name).write_bytes(b"x")
        self.deliver("../scratch.tif")
        self.stac = Catalogue((self.share / "scratch.tif").read_bytes())
        monkeypatch.setattr(routes, "transport", lambda c, site: httpx.MockTransport(self.stac))
        links, vault = MemoryConnectionStore(), Vault.ephemeral()
        self.cid = new_id()
        saved = SavedConnection.model_validate({"name": "Archive", "source": {
            "connection": {"url": ROOT}, "layer": {"kind": "stac", "held": held}}})  # fmt: skip
        links.add(seal(saved, vault, self.cid), "admin", self.cid)
        links.acknowledge(self.cid, "admin")
        self.queue, self.log = MemoryOrchestrator(), MemoryAuditLog()
        access = api.Access(SignIn(Directory(), LocalAdmin(None)), Sessions(), secure=False)
        app = api.create_app(
            self.queue, StorageRoots({"data": self.share, "out": tmp_path / "out"}),
            audit=self.log, connections=(links, vault), access=access if sign_in else None,
            downloads=DownloadsFolder("data:downloads", 10**7),
        )  # fmt: skip
        self.service: WorkflowService = app.state.workflows
        self.now = NOW
        self.service.wall = lambda: self.now.timestamp()  # noqa: PLW0108 (now moves)
        self.client = TestClient(app, base_url="http://127.0.0.1")

    def deliver(self, name: str, seed: int | None = None) -> Path:
        path = self.share / "incoming" / name
        rng = np.random.default_rng(len(name) if seed is None else seed)
        open_rpc_image(path, scene_model(), rng.integers(0, 255, (1, 32, 32), np.uint8)).close()
        return path

    def add(self, **over: Any) -> str:
        body = {"name": "W", "interval_s": 3600, "profile": PROFILE, **over}
        r = self.client.post("/workflows", params={"by": "dana"}, json=body)
        assert r.status_code == 201, r.text
        return str(r.json()["id"])

    def search(self, mode: str, **over: Any) -> str:
        return self.add(mode=mode, search={"connection": self.cid, "area": AREA, **over})

    def later(self, seconds: float = 3600) -> None:
        self.now += timedelta(seconds=seconds)
        self.service.tick()

    def items(self, wid: str) -> dict[str, dict[str, Any]]:
        return {i["name"]: i for i in self.client.get(f"/workflows/{wid}/items").json()}

    def states(self, wid: str) -> dict[str, str]:
        return {n: i["state"] for n, i in self.items(wid).items()}

    def view(self, wid: str) -> dict[str, Any]:
        return next(w for w in self.client.get("/workflows").json() if w["id"] == wid)

    def until(self, ready: Callable[[], bool]) -> None:
        """Ticks, with no time passing, until the downloads (real threads) are in."""
        for _ in range(300):
            self.service.tick()
            if ready():
                return
            time.sleep(0.01)
        raise AssertionError("nothing came of it")

    def settled(self, wid: str) -> dict[str, str]:
        self.until(lambda: not {"found", "downloading"} & set(self.states(wid).values()))
        return self.states(wid)


@pytest.fixture
def parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Parts:
    return Parts(tmp_path, monkeypatch)


# ------------------------------------------------------------------------ folder


def test_a_folder_takes_only_what_arrives_and_no_movies(parts: Parts) -> None:
    parts.deliver("old.tif")
    wid = parts.add(mode="folder", folder="data:incoming")
    parts.service.tick()  # what is there already is left alone
    parts.deliver("new.tif", 5)
    (parts.share / "incoming" / "flight.MP4").write_bytes(b"movie")
    parts.later()
    assert parts.states(wid) == {}  # it may still be arriving
    parts.later(SETTLE_S + 1)  # looked at again soon, not an hour later
    assert parts.states(wid) == {"new.tif": "running"}
    image = parts.items(wid)["new.tif"]
    assert image["units"] == ["new"]
    status = parts.queue.status(image["job_id"])
    assert (status.owner, [i.name for i in status.images]) == ("dana", ["new"])
    again = parts.deliver("again.tif", 5)  # the same pixels under another name
    assert again.read_bytes() == (parts.share / "incoming" / "new.tif").read_bytes()
    parts.later()
    parts.later(SETTLE_S + 1)
    assert parts.states(wid)["again.tif"] == "duplicate"


def test_a_folder_may_take_what_is_there_and_says_what_has_no_rpc(parts: Parts) -> None:
    parts.deliver("old.tif")
    (parts.share / "incoming" / "quicklook.tif").write_bytes(b"no image")
    wid = parts.add(mode="folder", folder="data:incoming", existing=True)
    parts.service.tick()
    parts.later(SETTLE_S + 1)
    assert parts.states(wid) == {"old.tif": "running"}
    assert parts.view(wid)["note"] == "1 images left out: no RPC was found for them"


def test_an_unchanged_image_is_not_taken_again_after_its_time_changes(parts: Parts) -> None:
    path = parts.deliver("a.tif")
    wid = parts.add(mode="folder", folder="data:incoming", existing=True)
    parts.service.tick()
    parts.later(SETTLE_S + 1)
    os.utime(path, (1, 1))
    parts.later()
    parts.later(SETTLE_S + 1)
    assert sorted(i["state"] for i in parts.client.get(f"/workflows/{wid}/items").json()) == [
        "duplicate", "running"]  # fmt: skip


def test_a_workflow_never_takes_its_own_results(parts: Parts) -> None:
    wid = parts.add(mode="folder", folder="data:", existing=True,
                    profile={**PROFILE, "output": "data:incoming"})  # fmt: skip
    (parts.share / "incoming" / ("a" * 32) / "x").mkdir(parents=True)
    parts.deliver(f"{'a' * 32}/x/x.tif")
    parts.deliver("scene (1).tif", 3)
    parts.service.tick()
    parts.later(SETTLE_S + 1)
    assert parts.states(wid) == {"scratch.tif": "running", "scene (1).tif": "running"}
    item = parts.items(wid)["scene (1).tif"]
    assert (item["path"], item["units"]) == (
        "data:incoming/scene (1).tif",
        ["scene _1_"],
    )


@pytest.mark.skipif(os.name == "nt", reason="Windows drops the dot: the folder is Inc")
def test_a_file_whose_name_no_stored_path_holds_is_said(parts: Parts) -> None:
    (parts.share / "incoming" / "Inc.").mkdir()
    parts.deliver("Inc./x.tif")
    wid = parts.add(mode="folder", folder="data:incoming", existing=True)
    parts.service.tick()
    parts.later(SETTLE_S + 1)
    assert parts.states(wid) == {}
    assert "1 files left out" in parts.view(wid)["note"]


def test_a_file_that_cannot_be_read_holds_no_other(
    parts: Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read(path: Path) -> str:
        if path.name == "a.tif":
            raise PermissionError(path)
        return path.name

    monkeypatch.setattr("georeg.workflow.sha256_of", read)
    parts.deliver("a.tif")
    parts.deliver("b.tif")
    wid = parts.add(mode="folder", folder="data:incoming", existing=True)
    parts.service.tick()
    parts.later(SETTLE_S + 1)
    assert parts.states(wid) == {"b.tif": "running"}
    assert "1 files left out" in parts.view(wid)["note"]


def test_image_names_are_ones_a_mission_takes() -> None:
    paths = ["d:a/scene (1).tif", "d:b/scene (1).tif", "d:con.tif", "d:+x .tif", "d:" + "n" * 250]
    names = _names(paths)
    assert names == ["scene _1_", "scene _1__2", "_con", "_+x", "n" * 180]
    for path, name in zip(paths, names, strict=True):
        MissionImage(path=path, name=name)


def test_a_folder_gone_is_an_error_that_heals(parts: Parts) -> None:
    wid = parts.add(mode="folder", folder="data:incoming")
    (parts.share / "incoming").rename(parts.share / "away")
    parts.service.tick()
    assert "is not a folder" in parts.view(wid)["error"]
    (parts.share / "away").rename(parts.share / "incoming")
    parts.later()
    assert parts.view(wid)["error"] is None


# ------------------------------------------------------------------------ catalogues


def test_past_data_is_downloaded_registered_and_the_workflow_ends(parts: Parts) -> None:
    parts.stac.add("in", "2026-05-02T08:00:00Z", **{"eo:cloud_cover": 5})
    parts.stac.add("cloudy", "2026-05-02T08:00:00Z", **{"eo:cloud_cover": 80})
    parts.stac.add("before", "2026-05-01T07:59:00Z")  # the day, but not the hour
    parts.stac.add("half", "2026-05-03T08:00:00Z", box(34.0, 31.0, 34.05, 31.1))
    wid = parts.search("historic", start="2026-05-01T08:00:00Z", end="2026-05-31T00:00:00Z",
                       max_cloud=20, min_cover=60)  # fmt: skip
    assert parts.settled(wid) == {"in": "running"}
    item = parts.items(wid)["in"]
    assert item["path"] == "data:downloads/dana/c/in"
    assert item["info"]["cover"] == pytest.approx(100)
    assert parts.view(wid)["state"] == "active"  # its job still runs
    parts.queue.stop(item["job_id"])
    parts.later()
    assert parts.states(wid) == {"in": "failed"}
    assert parts.items(wid)["in"]["reason"] == "stopped"
    assert parts.view(wid)["state"] == "done"
    searches = parts.stac.searches
    parts.later()
    assert parts.stac.searches == searches  # nothing more to look for
    r = parts.client.post(f"/workflows/{wid}/items/{item['id']}/retry")
    assert r.status_code == 200
    assert parts.settled(wid) == {"in": "running"}  # from the files it already has
    assert parts.view(wid)["state"] == "active"


def test_an_archive_watch_takes_what_enters_even_if_taken_earlier(parts: Parts) -> None:
    parts.stac.add("there", "2026-06-29T08:00:00Z")
    wid = parts.search("online")
    parts.service.tick()
    assert parts.states(wid) == {}
    parts.stac.add("fresh", "2026-06-30T11:00:00Z")
    parts.stac.add("late", "2026-06-20T08:00:00Z")  # entered the archive ten days on
    parts.later(1800)
    assert parts.states(wid) == {}  # not due yet
    parts.later(1800)
    assert set(parts.settled(wid)) == {"fresh", "late"}


def test_what_entered_while_it_was_paused_is_found(parts: Parts) -> None:
    wid = parts.search("online")
    parts.service.tick()
    parts.client.post(f"/workflows/{wid}/pause")
    parts.stac.add("early", "2026-06-25T08:00:00Z")
    parts.later(45 * 86_400)
    parts.client.post(f"/workflows/{wid}/resume")
    parts.later()
    assert set(parts.settled(wid)) == {"early"}


def test_a_product_delivered_later_is_taken_then(
    parts: Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    wid = parts.search("online")
    parts.service.tick()
    parts.stac.add("ordered", "2026-06-30T11:00:00Z")
    assets = parts.stac.items[0].pop("assets")
    parts.stac.items[0]["assets"] = {}
    parts.later()
    assert parts.states(wid) == {"ordered": "listed"}
    parts.stac.items[0]["assets"] = assets
    parts.later()
    assert parts.settled(wid) == {"ordered": "running"}


def test_an_item_follows_its_job_through_trouble_and_a_rerun(
    parts: Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    wid = parts.add(mode="folder", folder="data:incoming", existing=True)
    parts.deliver("a.tif")
    parts.service.tick()
    parts.later(SETTLE_S + 1)
    item = parts.items(wid)["a.tif"]
    with monkeypatch.context() as m:

        def unreachable(job_id: str) -> None:
            raise RuntimeError(job_id)

        m.setattr(parts.service, "images_of", unreachable)
        parts.later()
        assert parts.states(wid) == {"a.tif": "running"}
    parts.queue.stop(item["job_id"])
    parts.later()
    assert parts.states(wid) == {"a.tif": "failed"}
    assert parts.client.post(f"/jobs/{item['job_id']}/rerun").status_code == 204
    assert parts.states(wid) == {"a.tif": "running"}
    parts.queue.stop(item["job_id"])
    parts.later()
    parts.client.post(f"/workflows/{wid}/stop")
    r = parts.client.post(f"/workflows/{wid}/items/{item['id']}/retry")
    assert (r.status_code, r.json()["detail"]) == (409, "W is stopped: resume it first")


def test_past_then_new_goes_on_until_its_end(parts: Parts) -> None:
    parts.stac.add("past", "2026-01-15T08:00:00Z")
    wid = parts.search("hybrid", start="2026-01-01T00:00:00Z", end="2026-07-01T00:00:00Z")
    assert set(parts.settled(wid)) == {"past"}
    parts.stac.add("next", "2026-06-30T12:30:00Z")
    parts.later()
    assert set(parts.settled(wid)) == {"past", "next"}
    [job_id] = {i["job_id"] for i in parts.items(wid).values()}
    parts.queue.stop(job_id)
    parts.later()
    assert parts.view(wid)["state"] == "active"
    parts.stac.add("after", "2026-07-01T09:00:00Z")
    parts.later(86_400)
    assert parts.view(wid)["state"] == "done"
    assert "after" not in parts.states(wid)


def test_radar_is_ignored_and_what_passes_the_limit_is_listed(parts: Parts) -> None:
    parts.stac.add("radar", "2026-05-04T08:00:00Z", **{"sar:product_type": "GRD"})
    for day in (1, 2, 3):
        parts.stac.add(f"day{day}", f"2026-05-0{day}T08:00:00Z")
    wid = parts.search("historic", start="2026-05-01T00:00:00Z", end="2026-05-31T00:00:00Z",
                       max_past=2)  # fmt: skip
    assert parts.settled(wid) == {"day3": "running", "day2": "running", "day1": "listed"}
    ids = {n: i["id"] for n, i in parts.items(wid).items()}
    assert parts.client.post(f"/workflows/{wid}/items/{ids['day1']}/retry").status_code == 200
    assert parts.settled(wid)["day1"] == "running"


def test_a_search_only_catalogue_lists_what_it_finds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts = Parts(tmp_path, monkeypatch, held=False)
    parts.stac.add("a", "2026-05-01T08:00:00Z")
    wid = parts.search("historic", start="2026-05-01T00:00:00Z", end="2026-05-31T00:00:00Z")
    assert parts.settled(wid) == {"a": "listed"}
    assert parts.view(wid)["counts"] == {"listed": 1, "unseen": 1}


def test_a_catalogue_down_is_tried_again_and_loses_nothing(parts: Parts) -> None:
    wid = parts.search("historic", start="2026-05-01T00:00:00Z", end="2026-05-31T00:00:00Z")
    parts.stac.add("a", "2026-05-01T08:00:00Z")
    parts.stac.down = True
    parts.service.tick()
    assert parts.view(wid)["error"]
    assert parts.view(wid)["state"] == "active"
    parts.stac.down = False
    parts.later()
    assert set(parts.settled(wid)) == {"a"}


def test_a_search_cut_short_is_split_by_date(parts: Parts, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("georeg.workflow.SEARCH_LIMIT", 3)
    for day in range(1, 9):
        parts.stac.add(f"d{day}", f"2026-05-0{day}T08:00:00Z")
    wid = parts.search("historic", start="2026-05-01T00:00:00Z", end="2026-05-31T00:00:00Z")
    parts.service.tick()
    assert len(parts.states(wid)) == 8
    assert parts.view(wid)["note"] is None


def test_a_download_forgotten_by_a_restart_is_asked_for_again(parts: Parts) -> None:
    parts.stac.add("a", "2026-05-01T08:00:00Z")
    wid = parts.search("historic", start="2026-05-01T00:00:00Z", end="2026-05-31T00:00:00Z")
    w = parts.service.store.get(wid)
    assert w is not None
    parts.service.check(w)
    [item] = parts.service.store.items(wid)  # as the store has it after the restart
    parts.service.store.update_item(item.id, lambda i: replace(i, state="downloading"))
    assert parts.settled(wid) == {"a": "running"}


# ------------------------------------------------------------------------ coverage, rules


def test_cover_is_a_share_of_the_area() -> None:
    assert cover_of(AREA)(AREA) == pytest.approx(100)
    assert cover_of(AREA)(box(34.0, 31.0, 34.025, 31.1)) == pytest.approx(25, abs=0.5)
    assert cover_of(AREA)(box(10, 10, 11, 11)) == 0


@pytest.mark.parametrize("bad", [
    None, 7, [], {}, {"type": "Polygon"}, {"type": "Polygon", "coordinates": "x"},
    {"type": "Polygon", "coordinates": [[["a", "b"]]]}, {"type": "Point", "coordinates": []},
])  # fmt: skip
def test_a_footprint_that_is_none_is_unknown(bad: object) -> None:
    assert cover_of(AREA)(bad) is None


def test_an_item_with_no_footprint_or_date_is_kept(parts: Parts) -> None:
    from georeg.workflow import CatalogueSearch, wanted  # noqa: PLC0415

    bare = StacItem.from_json({"type": "Feature", "id": "x", "properties": {}})
    s = CatalogueSearch(connection=parts.cid, area=AREA, min_cover=100)
    assert wanted([bare], s, NOW) == [(bare, None)]


@pytest.mark.parametrize("bad", [
    {"mode": "folder"},
    {"mode": "online", "folder": "data:incoming"},
    {"mode": "historic", "search": {}},
    {"mode": "hybrid", "search": {}},
    {"mode": "online", "search": {"start": "2026-01-01T00:00:00Z"}},
    {"mode": "online", "search": {"end": "2026-01-01T00:00:00"}},  # no time zone
    {"mode": "online", "search": {"area": {"type": "Polygon", "coordinates": [[[999, 0]]]}}},
    {"mode": "folder", "folder": "data:incoming", "interval_s": 1},
    {"mode": "folder", "folder": "data:incoming", "profile": {**PROFILE, "owner": "x"}},
])  # fmt: skip
def test_a_workflow_that_cannot_run_is_refused(bad: dict[str, Any]) -> None:
    body = {"name": "W", "profile": PROFILE, **bad}
    if "search" in bad:
        body["search"] = {"connection": "0" * 32, "area": AREA, **bad["search"]}
    with pytest.raises(pydantic.ValidationError):
        WorkflowIn.model_validate(body)


# ------------------------------------------------------------------------ the routes


def test_pause_stop_seen_and_delete(parts: Parts) -> None:
    wid = parts.add(mode="folder", folder="data:incoming")
    c = parts.client
    parts.service.tick()
    assert c.post(f"/workflows/{wid}/pause").json()["state"] == "paused"
    parts.deliver("m.tif")
    parts.later()
    parts.later()
    assert parts.states(wid) == {}
    c.post(f"/workflows/{wid}/resume")
    parts.later()
    parts.later()
    item = parts.items(wid)["m.tif"]
    retry = f"/workflows/{wid}/items/{item['id']}/retry"
    assert c.post(retry).status_code == 409  # it did not fail
    parts.queue.stop(item["job_id"])
    parts.later()
    assert parts.view(wid)["counts"]["unseen"] == 1
    assert c.post(f"/workflows/{wid}/seen").status_code == 204
    assert parts.view(wid)["counts"]["unseen"] == 0
    assert c.post(f"/workflows/{wid}/stop").json()["state"] == "stopped"
    assert c.delete(f"/workflows/{wid}").status_code == 204
    assert c.get(f"/workflows/{wid}/items").status_code == 404
    actions = {e.action for e in parts.log.entries()}
    assert {"workflow.add", "workflow.found", "workflow.pause", "workflow.delete"} <= actions


def test_bad_requests_say_why(parts: Parts) -> None:
    def post(by: str = "dana", **over: Any) -> httpx.Response:
        body = {"name": "W", "mode": "folder", "folder": "data:incoming", "profile": PROFILE}
        return parts.client.post("/workflows", params={"by": by}, json=body | over)

    assert post(folder="data:nowhere").status_code == 422
    assert post(by="\x00").status_code == 422
    assert post().status_code == 201
    assert post().status_code == 409  # the name is taken


def test_users_see_only_their_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parts = Parts(tmp_path, monkeypatch, sign_in=True)

    def sign_in(name: str) -> None:
        parts.client.cookies.clear()
        r = parts.client.post("/login", json={"name": name, "password": "pw"})
        assert r.status_code == 200

    sign_in("dana")
    wid = parts.add(mode="folder", folder="data:incoming")
    assert parts.view(wid)["owner"] == "dana"
    sign_in("erin")
    assert parts.client.get("/workflows").json() == []
    for method, path in (("GET", "items"), ("POST", "pause"), ("POST", "seen"), ("DELETE", "")):
        r = parts.client.request(method, f"/workflows/{wid}/{path}".rstrip("/"))
        assert r.status_code == 404, path
    sign_in("root")
    assert [w["id"] for w in parts.client.get("/workflows").json()] == [wid]
    parts.service.tick()
    parts.deliver("m.tif")
    parts.later()
    parts.later()
    parts.queue.stop(parts.items(wid)["m.tif"]["job_id"])
    parts.later()
    for name, unseen in (("root", 1), ("dana", 0)):  # an administrator looking in changes nothing
        sign_in(name)
        assert parts.client.post(f"/workflows/{wid}/seen").status_code == 204
        assert parts.view(wid)["counts"]["unseen"] == unseen


# ------------------------------------------------------------------------ its one job


def arrive(parts: Parts, *names: str) -> None:
    for name in names:
        parts.deliver(name, sum(map(ord, name)))
    parts.later()
    parts.later(SETTLE_S + 1)


def work(parts: Parts, *, fail: str = "") -> None:
    """Run every task in the queue as done, or failed for the image ``fail``."""
    while (lease := parts.queue.claim("m/gpu", Resource.GPU)
           or parts.queue.claim("m/cpu", Resource.CPU)):  # fmt: skip
        if lease.image == fail:
            parts.queue.fail(lease, "no match", retry=False)
        else:
            parts.queue.complete(lease)


def test_each_image_found_joins_the_workflows_job(parts: Parts) -> None:
    wid = parts.add(mode="folder", folder="data:incoming")
    parts.service.tick()
    assert parts.view(wid)["job_id"] == ""  # none until there is an image
    arrive(parts, "a.tif")
    job_id = parts.view(wid)["job_id"]
    work(parts)
    parts.later()
    assert parts.states(wid) == {"a.tif": "done"}
    assert parts.queue.status(job_id).state == "done"
    (parts.share / "incoming" / "day2").mkdir()
    arrive(parts, "b.tif", "day2/a.tif")  # a name the job has already
    assert [j.job_id for j in parts.queue.jobs()] == [job_id]
    status = parts.queue.status(job_id)
    assert {i.name: str(i.state) for i in status.images} == {
        "a": "succeeded", "b": "waiting", "a_2": "waiting"}  # fmt: skip
    work(parts, fail="b")
    parts.later()
    done = {i["units"][0]: (i["state"], i["reason"]) for i in
            parts.client.get(f"/workflows/{wid}/items").json()}  # fmt: skip
    assert done == {"a": ("done", None), "a_2": ("done", None),
                    "b": ("failed", "register failed: no match")}  # fmt: skip
    # Tried again, the image starts over in the same job.
    failed = parts.items(wid)["b.tif"]
    parts.client.post(f"/workflows/{wid}/items/{failed['id']}/retry").raise_for_status()
    parts.service.tick()
    assert len(parts.queue.status(job_id).images) == 3
    work(parts)
    parts.service.tick()
    assert parts.states(wid)["b.tif"] == "done"


def test_a_deleted_job_is_followed_by_another(parts: Parts) -> None:
    wid = parts.add(mode="folder", folder="data:incoming")
    parts.service.tick()
    arrive(parts, "a.tif")
    job_id = parts.view(wid)["job_id"]
    parts.queue.delete(job_id)
    arrive(parts, "b.tif")
    assert parts.states(wid) == {"a.tif": "failed", "b.tif": "running"}
    assert "deleted" in parts.items(wid)["a.tif"]["reason"]
    new = parts.view(wid)["job_id"]
    assert new != job_id  # an id of its own: workers may still hold what they knew
    assert [i.name for i in parts.queue.status(new).images] == ["b"]
    gone = parts.items(wid)["a.tif"]
    parts.client.post(f"/workflows/{wid}/items/{gone['id']}/retry").raise_for_status()
    parts.service.tick()
    assert [[i.name for i in j.images] for j in parts.queue.jobs()] == [["b", "a"]]


def test_a_full_job_is_followed_by_another(parts: Parts, monkeypatch: pytest.MonkeyPatch) -> None:
    wid = parts.add(mode="folder", folder="data:incoming")
    parts.service.tick()
    monkeypatch.setattr("georeg.jobs.mission.MAX_GROWN", 2)
    arrive(parts, "a.tif", "b.tif", "c.tif", "d.tif")
    jobs = [[i.name for i in j.images] for j in parts.queue.jobs()]
    assert [len(names) for names in jobs] == [2, 2]
    assert sorted(n for names in jobs for n in names) == ["a", "b", "c", "d"]
    assert parts.view(wid)["job_id"] == parts.queue.jobs()[1].job_id
    assert set(parts.states(wid).values()) == {"running"}


@pytest.mark.parametrize("over", [
    {"ortho": None}, {"adjustment": "joint"}, {"gcps": {"path": "data:g.csv"}},
])  # fmt: skip
def test_a_workflow_registers_each_image_on_its_own(parts: Parts, over: dict[str, Any]) -> None:
    r = parts.client.post("/workflows", json={"name": "W", "mode": "folder",
                          "folder": "data:incoming", "profile": PROFILE | over})  # fmt: skip
    assert r.status_code == 422


def test_an_image_refused_when_tried_again_keeps_its_name_in_the_job(parts: Parts) -> None:
    for folder in ("one", "two"):
        (parts.share / "incoming" / folder).mkdir()
    wid = parts.add(mode="folder", folder="data:incoming")
    parts.service.tick()
    arrive(parts, "one/img.tif")
    work(parts, fail="img")
    parts.service.tick()
    (parts.share / "incoming/one/img.tif").unlink()
    [old] = parts.client.get(f"/workflows/{wid}/items").json()
    parts.client.post(f"/workflows/{wid}/items/{old['id']}/retry").raise_for_status()
    parts.service.tick()
    arrive(parts, "two/img.tif")
    found = {i["path"]: (i["state"], i["units"]) for i in
             parts.client.get(f"/workflows/{wid}/items").json()}  # fmt: skip
    assert found == {"data:incoming/one/img.tif": ("failed", ["img"]),
                     "data:incoming/two/img.tif": ("running", ["img_2"])}  # fmt: skip
    [job] = parts.queue.jobs()
    assert [(i.name, str(i.state)) for i in job.images] == [("img", "failed"),
                                                            ("img_2", "waiting")]  # fmt: skip
