"""Image search on STAC catalogues (SRS FR-SRC-001 to 004): search, previews, and downloads
of held products only, with their licence tag (georeg.connectors.image_search and
georeg.coordinator.image_search)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pydantic
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from georeg.audit import MemoryAuditLog
from georeg.connectors import image_search as search_mod
from georeg.connectors.http import Connection, ConnectorError, ServiceClient
from georeg.connectors.image_search import (
    SearchRequest,
    download,
    folder_name,
    item,
    licence_of,
    preview,
    product_assets,
    safe_name,
    search,
    summary,
)
from georeg.connectors.library import MemoryConnectionStore, SavedConnection, new_id, seal
from georeg.connectors.reference import StacLayer
from georeg.connectors.stac import StacItem
from georeg.connectors.vault import Vault
from georeg.coordinator import api
from georeg.coordinator import image_search as routes
from georeg.coordinator.image_search import DownloadsFolder
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots
from georeg.parsers.metadata import LICENCE_FILE, read_metadata

ROOT = "https://stac.test/api/"
CID = "0" * 32
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20


def feature(n: int, **props: Any) -> dict[str, Any]:
    return {
        "type": "Feature", "id": f"scene-{n}", "collection": "archive",
        "bbox": [34.0, 31.0, 34.1, 31.1],
        "geometry": {"type": "Polygon", "coordinates": [[[34.0, 31.0], [34.1, 31.0],
                                                         [34.1, 31.1], [34.0, 31.0]]]},
        "properties": {"datetime": "2026-05-01T08:00:00Z", **props},
        "assets": {
            "thumbnail": {"href": f"{ROOT}thumbs/{n}.png", "roles": ["thumbnail"]},
            "image": {"href": f"{ROOT}files/{n}/IMG.TIF?sig=1", "roles": ["data"]},
            "rpc": {"href": f"https://cdn.test/files/{n}/IMG_RPC.TXT", "roles": ["metadata"]},
            "s3": {"href": f"s3://bucket/{n}.tif", "roles": ["data"]},
        },
    }  # fmt: skip


class Server:
    """A STAC API on ``stac.test`` (its files partly on ``cdn.test``)."""

    def __init__(self, items: list[dict[str, Any]], page: int = 2) -> None:
        self.items, self.page = items, page
        self.requests: list[httpx.Request] = []
        self.file = b"pixels" * 10

    def __call__(self, request: httpx.Request) -> httpx.Response:  # noqa: PLR0911
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/api/search":
            return self._page(json.loads(request.content), 0)
        if path == "/api/search":  # the next page
            return self._page({}, int(request.url.params["at"]))
        if path.startswith("/api/collections/archive/items/"):
            wanted = path.rsplit("/", 1)[-1]
            found = [i for i in self.items if i["id"] == wanted]
            return httpx.Response(200, json=found[0]) if found else httpx.Response(404)
        if path.startswith("/api/thumbs/"):
            return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        if "/files/" in path:
            return httpx.Response(200, content=self.file)
        if path in ("/api", "/api/"):
            return httpx.Response(200, json={"type": "Catalog", "id": "test"})
        return httpx.Response(404)

    def _page(self, body: dict[str, Any], at: int) -> httpx.Response:
        if body:
            self.body = body
        page: dict[str, Any] = {"features": self.items[at : at + self.page], "links": []}
        if at + self.page < len(self.items):
            page["links"].append({"rel": "next", "href": f"{ROOT}search?at={at + self.page}"})
        return httpx.Response(200, json=page)


def client(server: Server) -> ServiceClient:
    conn = Connection.model_validate({"url": ROOT, "auth": {"kind": "token", "token": "tk"}})
    return ServiceClient(conn, transport=httpx.MockTransport(server), retries=0)


def req(**over: Any) -> SearchRequest:
    return SearchRequest.model_validate({"connection": CID, "bbox": [34, 31, 35, 32], **over})


def test_search_pages_and_matches_cloud_angle_and_sensor() -> None:
    items = [feature(1, **{"eo:cloud_cover": 5, "view:off_nadir": 10, "platform": "WorldView-3"}),
             feature(2, **{"eo:cloud_cover": 50, "platform": "worldview-3"}),
             feature(3, **{"view:off_nadir": -40, "platform": "worldview-3"}),
             feature(4, **{"platform": "pleiades-neo-3"}),
             feature(5)]  # fmt: skip
    server = Server(items)
    with client(server) as c:
        found = list(search(c, StacLayer(collections=("archive",)), req(
            start="2026-01-01", end="2026-06-30", max_cloud=20, max_off_nadir=30,
            sensors=["worldview-3"])))  # fmt: skip
    assert [i.id for i in found] == ["scene-1"]
    assert server.body == {"limit": 100, "collections": ["archive"], "bbox": [34, 31, 35, 32],
                           "datetime": "2026-01-01T00:00:00Z/2026-06-30T23:59:59Z"}  # fmt: skip
    assert len(server.requests) == 3  # three pages


def test_an_unstated_value_is_kept_and_the_limit_holds() -> None:
    server = Server([feature(n) for n in range(5)])
    with client(server) as c:
        found = list(search(c, StacLayer(), req(max_cloud=10, limit=3)))
    assert [i.id for i in found] == ["scene-0", "scene-1", "scene-2"]
    assert summary(found[0], held=False)["cloud_cover"] is None


@pytest.mark.parametrize("bad", [
    {"bbox": None},
    {"intersects": {"type": "Point", "coordinates": [0, 0]}, "bbox": None},
    {"intersects": {"type": "Polygon", "coordinates": []}},  # both
    {"bbox": [34, 32, 35, 31]},
    {"start": "2026-02-01", "end": "2026-01-01"},
    {"max_cloud": 101},
])  # fmt: skip
def test_a_bad_search_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(pydantic.ValidationError):
        req(**bad)


def test_only_the_catalogues_collections_are_searched() -> None:
    with pytest.raises(ValueError, match="not one of this catalogue's"):
        req(collections=["other"]).body(StacLayer(collections=("archive",)))
    assert req(collections=["b"]).body(StacLayer())["collections"] == ["b"]


def test_not_a_stac_answer_is_a_plain_error() -> None:
    with (
        ServiceClient(Connection.model_validate({"url": ROOT}), retries=0,
                      transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[1])))
        as c,
        pytest.raises(ConnectorError, match="not a STAC search answer"),
    ):  # fmt: skip
        list(search(c, StacLayer(), req()))


def test_an_item_is_read_again_from_the_catalogue() -> None:
    server = Server([feature(1)])
    with client(server) as c:
        got = item(c, StacLayer(), "archive", "scene-1")
        assert got.id == "scene-1"
        with pytest.raises(ConnectorError):
            item(c, StacLayer(), "archive", "scene-9")
        with pytest.raises(ConnectorError, match="not a STAC"):
            item(c, StacLayer(), "..", "scene-1")
        with pytest.raises(ConnectorError, match="not one of"):
            item(c, StacLayer(collections=("x",)), "archive", "scene-1")
        assert preview(c, got).content == PNG


def test_a_preview_must_be_a_picture() -> None:
    server = Server([feature(1)])
    with client(server) as c:
        got = item(c, StacLayer(), "archive", "scene-1")
        bad = StacItem.from_json({**feature(1), "assets": {
            "thumbnail": {"href": f"{ROOT}files/1/x.html", "roles": ["thumbnail"]}}})  # fmt: skip
        with pytest.raises(ConnectorError, match="not image/png"):
            preview(c, bad)
        with pytest.raises(ConnectorError, match="has no preview"):
            preview(c, StacItem.from_json({**feature(1), "assets": {}}))
    assert product_assets(got) == ["image", "rpc"]  # no picture, nothing off the web


def test_a_download_keeps_credentials_home_and_writes_the_licence(tmp_path: Path) -> None:
    server = Server([feature(1, providers=[{"name": "Host", "roles": ["host"]},
                                           {"name": "Example Imaging", "roles": ["producer"]}],
                                license="proprietary")])  # fmt: skip
    with client(server) as c:
        got = item(c, StacLayer(), "archive", "scene-1")
        names = download(c, got, tmp_path / "p", catalogue="Vendor", max_bytes=1000)
    assert names == ["IMG.TIF", "IMG_RPC.TXT"]
    assert (tmp_path / "p" / "IMG.TIF").read_bytes() == server.file
    tag = json.loads((tmp_path / "p" / LICENCE_FILE).read_text())
    assert tag == {"provider": "Example Imaging", "licence": "proprietary", "order_id": None,
                   "item": "scene-1", "collection": "archive"}  # fmt: skip
    sent = {r.url.host: r.headers.get("authorization") for r in server.requests}
    assert sent == {"stac.test": "Bearer tk", "cdn.test": None}


def test_a_download_stops_at_its_size(tmp_path: Path) -> None:
    server = Server([feature(1)])
    seen: list[int] = []
    with client(server) as c, pytest.raises(ConnectorError, match="past the size limit"):
        download(c, item(c, StacLayer(), "archive", "scene-1"), tmp_path / "p",
                 catalogue="Vendor", max_bytes=70, progress=seen.append)  # fmt: skip
    assert seen == [60]  # the first file whole; the second passed the limit
    assert not (tmp_path / "p" / "IMG_RPC.TXT").exists()


def test_names_and_licences() -> None:
    assert safe_name("../..\\x y") == "x_y"
    assert safe_name("...") == "_"
    assert folder_name("scene-1") == "scene-1"
    assert folder_name("scene:001") != folder_name("scene 001")
    assert folder_name("scene:001").startswith("scene_001-")
    plain = StacItem.from_json(feature(1, **{"order:id": "PO-1"}))
    assert licence_of(plain, "Vendor") == {"provider": "Vendor", "licence": None,
                                           "order_id": "PO-1"}  # fmt: skip


def test_the_register_stage_reads_the_licence_file(tmp_path: Path) -> None:
    path = tmp_path / "img.tif"
    at = from_origin(34, 31, 1e-4, 1e-4)
    with rasterio.open(path, "w", driver="GTiff", width=4, height=4, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=at) as dst:  # fmt: skip
        dst.write(np.zeros((1, 4, 4), np.uint8))
    (tmp_path / LICENCE_FILE).write_text(json.dumps(
        {"provider": "Example Imaging", "licence": 7, "order_id": " PO-2 "}))  # fmt: skip
    with rasterio.open(path) as src:
        meta = read_metadata(src)
    assert (meta.provider, meta.licence, meta.order_id) == ("Example Imaging", None, "PO-2")
    (tmp_path / LICENCE_FILE).write_text("not json")
    with rasterio.open(path) as src:
        assert read_metadata(src).provider is None


# ------------------------------------------------------------------------ the routes


class App:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, *, held: bool = True,
                 downloads: str | None = "in:downloads", ack: bool = True) -> None:  # fmt: skip
        self.server = Server([feature(1, **{"eo:cloud_cover": 3}), feature(2)])
        monkeypatch.setattr(routes, "transport",
                            lambda conn, site: httpx.MockTransport(self.server))  # fmt: skip
        self.links, self.vault = MemoryConnectionStore(), Vault.ephemeral()
        self.cid = self._add("Vendor", {"kind": "stac", "held": held}, ack)
        self.map = self._add("Ortho", {"kind": "xyz", "template": "{z}/{x}/{y}.png"}, ack)
        self.log = MemoryAuditLog()
        self.roots = StorageRoots({"in": root})
        app = api.create_app(MemoryOrchestrator(), self.roots, audit=self.log,
                             connections=(self.links, self.vault),
                             downloads=None if downloads is None else DownloadsFolder(
                                 downloads, 1000))  # fmt: skip
        self.client = TestClient(app, base_url="http://127.0.0.1:8000")

    def _add(self, name: str, layer: dict[str, Any], ack: bool) -> str:
        saved = SavedConnection.model_validate({"name": name, "source": {
            "connection": {"url": ROOT, "auth": {"kind": "token", "token": "tk"}},
            "layer": layer}})  # fmt: skip
        cid = new_id()
        self.links.add(seal(saved, self.vault, cid), "admin", cid)
        if ack:
            self.links.acknowledge(cid, "admin")
        return cid

    def search(self, cid: str | None = None, **over: Any) -> httpx.Response:
        body = {"connection": cid or self.cid, "bbox": [34, 31, 35, 32], **over}
        return self.client.post("/image-search", json=body)

    def download(self, n: int = 1) -> httpx.Response:
        return self.client.post("/image-search/downloads", json={
            "connection": self.cid, "collection": "archive", "item": f"scene-{n}"})  # fmt: skip

    def wait(self, did: str) -> dict[str, Any]:
        for _ in range(200):
            d = self.client.get(f"/image-search/downloads/{did}").json()
            if d["state"] in ("done", "failed"):
                return d  # type: ignore[no-any-return]
            time.sleep(0.02)
        raise AssertionError("the download did not end")


def test_search_shows_footprints_and_previews(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = App(tmp_path, monkeypatch)
    listed = app.client.get("/image-search/catalogues").json()
    assert listed == {"downloads": True, "catalogues": [
        {"id": app.cid, "name": "Vendor", "held": True, "terms_acknowledged": True}]}  # fmt: skip
    r = app.search(max_cloud=10)
    assert r.status_code == 200
    body = r.json()
    assert body["catalogue"] == "Vendor"
    assert body["downloads"] is True
    first = body["items"][0]
    assert first["id"] == "scene-1"
    assert first["footprint"]["type"] == "Polygon"
    assert first["preview"]
    assert first["downloadable"]
    assert first["cloud_cover"] == 3
    pic = app.client.get(f"/image-search/{app.cid}/preview",
                         params={"collection": "archive", "item": "scene-1"})  # fmt: skip
    assert pic.status_code == 200
    assert pic.content == PNG
    assert pic.headers["content-type"] == "image/png"
    actions = [e.action for e in app.log.entries()]
    assert "image.search" in actions
    assert "image.preview" in actions


def test_a_map_service_or_unacknowledged_terms_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = App(tmp_path, monkeypatch)
    assert app.search(collections=["x"]).status_code == 200  # the catalogue names none
    assert app.search(app.map).status_code == 409
    assert app.search("f" * 32).status_code == 409
    unacked = App(tmp_path / "b", monkeypatch, ack=False)
    r = unacked.search()
    assert r.status_code == 409
    assert "terms" in r.json()["detail"]


def test_a_held_product_is_downloaded_with_its_licence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = App(tmp_path, monkeypatch)
    r = app.download()
    assert r.status_code == 202
    d = app.wait(r.json()["id"])
    assert d["state"] == "done", d
    assert d["folder"] == "in:downloads/local/archive/scene-1"
    folder = tmp_path / "downloads" / "local" / "archive" / "scene-1"
    assert sorted(p.name for p in folder.iterdir()) == ["IMG.TIF", "IMG_RPC.TXT", LICENCE_FILE]
    assert not list(folder.parent.glob(".*"))  # the partial folder is gone
    again = app.download()
    assert again.status_code == 409
    assert "already downloaded" in again.json()["detail"]
    assert [x["id"] for x in app.client.get("/image-search/downloads").json()] == [d["id"]]
    ended = [e for e in app.log.entries() if e.action == "image.download"]
    assert ended[0].outcome == "ok"


def test_a_failed_download_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = App(tmp_path, monkeypatch)
    app.server.file = b"x" * 2000  # past the 1000-byte limit
    d = app.wait(app.download().json()["id"])
    assert d["state"] == "failed"
    assert "past the size limit" in d["error"]
    assert not (tmp_path / "downloads" / "local" / "archive").exists() or not list(
        (tmp_path / "downloads" / "local" / "archive").iterdir())  # fmt: skip


def test_search_only_catalogues_and_no_folder_download_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = App(tmp_path, monkeypatch, held=False)
    assert app.search().json()["items"][0]["downloadable"] is False
    r = app.download()
    assert r.status_code == 409
    assert "search only" in r.json()["detail"]
    off = App(tmp_path / "b", monkeypatch, downloads=None)
    assert off.search().json()["downloads"] is False
    assert off.download().status_code == 409
    assert off.client.get("/image-search/downloads").status_code == 409


def test_a_stac_catalogue_is_no_orthophoto(monkeypatch: pytest.MonkeyPatch) -> None:
    from georeg.connectors.reference import open_provider  # noqa: PLC0415

    server = Server([])
    with client(server) as c, pytest.raises(ConnectorError, match="not an orthophoto"):
        open_provider(c, StacLayer())
    assert search_mod.PAGE == 100
