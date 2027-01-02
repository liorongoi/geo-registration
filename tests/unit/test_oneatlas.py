"""Airbus OneAtlas as an image catalogue (georeg.connectors.oneatlas), against made-up
answers shaped as Airbus documents them (Lior, 14 Dec 2026: build from the docs)."""

from __future__ import annotations

import io
import json
import time
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient

from georeg.audit import MemoryAuditLog
from georeg.connectors.http import Connection, ConnectorError, ServiceClient
from georeg.connectors.image_search import (
    SearchRequest,
    download,
    search,
    search_whole,
    summary,
    unpack,
)
from georeg.connectors.image_search import item as catalogue_item
from georeg.connectors.library import (
    HIDDEN,
    MemoryConnectionStore,
    SavedConnection,
    merge_hidden,
    new_id,
    same_service,
    seal,
)
from georeg.connectors.oneatlas import COLLECTION, item
from georeg.connectors.reference import OneAtlasLayer
from georeg.connectors.vault import Vault
from georeg.coordinator import api
from georeg.coordinator import image_search as routes
from georeg.coordinator.image_search import DownloadsFolder
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots
from georeg.parsers.metadata import LICENCE_FILE

SEARCH = "https://search.oneatlas.test/"
DATA = "https://data.oneatlas.test"
ACCESS = "https://access.oneatlas.test"
TOKEN_URL = "https://auth.oneatlas.test/auth/realms/IDP/protocol/openid-connect/token"
DELIVERIES = f"{DATA}/api/v1/contracts/c1/deliveries"
JPEG = b"\xff\xd8\xff" + b"0" * 20


def feature(n: int, **props: Any) -> dict[str, Any]:
    ring = [[34.0, 31.0], [34.1, 31.0], [34.1, 31.1], [34.0, 31.0]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"id": f"pneo-{n}", "acquisitionDate": "2026-05-01T08:00:00Z",
                           "constellation": "PNEO", "resolution": 0.3, **props},
            "_links": {"quicklook": {"href": f"{ACCESS}/ql/{n}.jpg"}}}  # fmt: skip


def product_zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buffer.getvalue()


class Airbus:
    """The sign-in, search, data and download hosts."""

    def __init__(self, features: list[dict[str, Any]], page: int = 100) -> None:
        self.features, self.page = features, page
        self.requests: list[httpx.Request] = []
        self.product = product_zip({"PNEO/IMG.JP2": b"pixels", "PNEO/RPC.XML": b"<rpc/>"})

    def __call__(self, r: httpx.Request) -> httpx.Response:  # noqa: PLR0911
        self.requests.append(r)
        url = str(r.url).split("?")[0]
        if url == TOKEN_URL:
            self.token_form = parse_qs(r.content.decode())
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        if r.headers.get("authorization") != "Bearer tok" and r.url.host != "elsewhere.test":
            return httpx.Response(401)
        if url == f"{SEARCH}api/v2/opensearch":
            body = json.loads(r.content)
            self.body = body
            size = body["itemsPerPage"]
            at = (body["startPage"] - 1) * size
            page = self.features[at : at + size]
            return httpx.Response(200, json={"type": "FeatureCollection", "features": page})
        if url == DELIVERIES:
            return httpx.Response(200, json={"items": [
                {"productId": "pneo-1", "_links": {"download": {"href": f"{ACCESS}/dl/1"}}},
                {"id": "no-link"}], "_links": {"next": {"href": f"{DELIVERIES}?page=2"}}}
                if "page=2" not in str(r.url) else
                {"items": [{"properties": {"id": "pneo-9"},
                            "_links": {"download": [{"href": f"{ACCESS}/dl/9"}]}}]})  # fmt: skip
        if url.startswith(f"{ACCESS}/ql/"):
            return httpx.Response(200, content=JPEG, headers={"content-type": "image/jpeg"})
        if url.startswith(f"{ACCESS}/dl/"):
            return httpx.Response(200, content=self.product)
        return httpx.Response(404)


def connection(**over: Any) -> dict[str, Any]:
    return {"url": SEARCH, "signed_origins": [DATA, ACCESS],
            "auth": {"kind": "api_key_grant", "token_url": TOKEN_URL, "api_key": "key-1"},
            **over}  # fmt: skip


def client(server: Airbus) -> ServiceClient:
    return ServiceClient(Connection.model_validate(connection()),
                         transport=httpx.MockTransport(server), retries=0)  # fmt: skip


LAYER = OneAtlasLayer(deliveries_url=DELIVERIES)  # type: ignore[arg-type]


def req(**over: Any) -> SearchRequest:
    return SearchRequest.model_validate({"connection": "0" * 32, "bbox": [34, 31, 35, 32],
                                         **over})  # fmt: skip


def test_the_api_key_is_exchanged_and_the_signed_hosts_get_the_token() -> None:
    server = Airbus([feature(1, cloudCover=2.5, incidenceAngle=11.9), feature(2)])
    with client(server) as c:
        found = list(search(c, LAYER, req(start="2026-01-01", end="2026-06-30")))
        c.get("https://elsewhere.test/x")
    assert server.token_form == {"grant_type": ["api_key"], "apikey": ["key-1"],
                                 "client_id": ["IDP"]}  # fmt: skip
    assert server.body == {
        "itemsPerPage": 100, "startPage": 1,
        "geometry": {"type": "Polygon",
                     "coordinates": [[[34, 31], [35, 31], [35, 32], [34, 32], [34, 31]]]},
        "acquisitionDate": "[2026-01-01T00:00:00.000Z,2026-06-30T23:59:59.999Z]"}  # fmt: skip
    sent = {r.url.host: r.headers.get("authorization") for r in server.requests}
    assert sent["data.oneatlas.test"] == "Bearer tok"
    assert sent["elsewhere.test"] is None  # not a signed origin
    first = summary(found[0], held=True)
    assert first["id"] == "pneo-1"
    assert first["cloud_cover"] == 2.5
    assert first["sensor"] == "PNEO"
    assert first["gsd"] == 0.3
    assert first["preview"]
    assert first["downloadable"]  # a delivery names it
    assert not summary(found[1], held=True)["downloadable"]


def test_pages_and_the_incidence_angle_limit() -> None:
    features = [feature(n, incidenceAngle=10 + n) for n in range(5)]
    server = Airbus(features)
    import georeg.connectors.oneatlas as oa  # noqa: PLC0415

    with pytest.MonkeyPatch.context() as m:
        m.setattr(oa, "PAGE", 2)
        with client(server) as c:
            found = list(search(c, OneAtlasLayer(), req(max_off_nadir=12.5)))
    assert [i.id for i in found] == ["pneo-0", "pneo-1", "pneo-2"]


def test_a_delivered_product_is_downloaded_and_unpacked(tmp_path: Path) -> None:
    server = Airbus([])
    with client(server) as c:
        got = item(c, LAYER, "pneo-9")  # on the second page of deliveries
        assert got.collection == COLLECTION
        names = download(c, got, tmp_path / "p", catalogue="OneAtlas", max_bytes=10_000)
        with pytest.raises(ConnectorError, match="not among"):
            item(c, LAYER, "pneo-2")
        with pytest.raises(ConnectorError, match="not among"):
            item(c, OneAtlasLayer(), "pneo-1")  # search only: nothing delivered
    assert names == ["PNEO/IMG.JP2", "PNEO/RPC.XML"]
    assert (tmp_path / "p" / "PNEO" / "IMG.JP2").read_bytes() == b"pixels"
    assert not list((tmp_path / "p").glob("*.zip"))
    assert not (tmp_path / "p" / "9").exists()
    tag = json.loads((tmp_path / "p" / LICENCE_FILE).read_text())
    assert tag["provider"] == "Airbus"


@pytest.mark.parametrize("bad", ["../x", "/abs", "a/../../x", "C:/x", "a\\..\\x", ".hidden/x"])
def test_an_archive_cannot_write_outside(tmp_path: Path, bad: str) -> None:
    (tmp_path / "a.zip").write_bytes(product_zip({bad: b"x"}))
    with pytest.raises(ConnectorError, match="outside"):
        unpack(tmp_path / "a.zip", tmp_path / "out", 100, set())


@pytest.mark.parametrize("bad", ["Taken.TIF", LICENCE_FILE.upper()])
def test_an_archive_cannot_replace_a_file(tmp_path: Path, bad: str) -> None:
    (tmp_path / "a.zip").write_bytes(product_zip({bad: b"x"}))
    with pytest.raises(ConnectorError, match="twice"):
        unpack(tmp_path / "a.zip", tmp_path / "out", 100, {"taken.tif"})


def test_only_an_archive_asset_is_unpacked_and_counted_unpacked(tmp_path: Path) -> None:
    server = Airbus([])
    seen: list[int] = []
    with client(server) as c:
        got = item(c, LAYER, "pneo-1")
        names = download(c, got, tmp_path / "p", catalogue="OneAtlas", max_bytes=10_000,
                         progress=seen.append)  # fmt: skip
        plain = replace(got, assets={"product": replace(got.assets["product"], roles=("data",))})
        kept = download(c, plain, tmp_path / "q", catalogue="OneAtlas", max_bytes=10_000)
        # the budget counts the unpacked files, not the zip as well
        tight = len(server.product) + 5
        assert download(c, got, tmp_path / "r", catalogue="OneAtlas", max_bytes=tight)
    assert names == ["PNEO/IMG.JP2", "PNEO/RPC.XML"]
    assert seen[-1] == len(b"pixels") + len(b"<rpc/>")  # the files, not the zip
    assert kept == ["1"]  # a zip not marked an archive stays as it came


def test_an_archive_stops_at_its_size(tmp_path: Path) -> None:
    (tmp_path / "a.zip").write_bytes(product_zip({"big": b"x" * 200}))
    with pytest.raises(ConnectorError, match="size limit"):
        unpack(tmp_path / "a.zip", tmp_path / "out", 100, set())


def test_the_key_is_kept_only_for_the_same_hosts() -> None:
    old = Connection.model_validate(connection())
    assert same_service(old, Connection.model_validate(connection()))
    more = Connection.model_validate(connection(signed_origins=[DATA, ACCESS, "https://x.test"]))
    assert not same_service(old, more)

    def saved(conn: dict[str, Any]) -> SavedConnection:
        return SavedConnection.model_validate({"name": "OneAtlas", "source": {
            "connection": conn, "layer": {"kind": "oneatlas"}}})  # fmt: skip

    hidden = connection(auth={"kind": "api_key_grant", "token_url": TOKEN_URL,
                              "api_key": HIDDEN})  # fmt: skip
    kept = merge_hidden(saved(hidden), saved(connection()))
    auth = kept.source.connection.auth
    assert auth is not None
    assert auth.api_key.get_secret_value() == "key-1"  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="sign-in changed"):
        merge_hidden(saved({**hidden, "signed_origins": [DATA, ACCESS, "https://x.test"]}),
                     saved(connection()))  # fmt: skip


def test_the_routes_search_preview_and_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = Airbus([feature(1), feature(2)])
    monkeypatch.setattr(routes, "transport", lambda conn, site: httpx.MockTransport(server))
    links, vault = MemoryConnectionStore(), Vault.ephemeral()
    body = SavedConnection.model_validate({"name": "OneAtlas", "source": {
        "connection": connection(),
        "layer": {"kind": "oneatlas", "deliveries_url": DELIVERIES}}})  # fmt: skip
    cid = new_id()
    links.add(seal(body, vault, cid), "admin", cid)
    links.acknowledge(cid, "admin")
    app = api.create_app(MemoryOrchestrator(), StorageRoots({"in": tmp_path}),
                         audit=MemoryAuditLog(), connections=(links, vault),
                         downloads=DownloadsFolder("in:downloads", 10_000))  # fmt: skip
    web = TestClient(app, base_url="http://127.0.0.1:8000")
    listed = web.get("/image-search/catalogues").json()["catalogues"]
    assert listed[0]["held"] is True
    found = web.post("/image-search", json={"connection": cid, "bbox": [34, 31, 35, 32]})
    assert [i["downloadable"] for i in found.json()["items"]] == [True, False]
    pic = web.get(f"/image-search/{cid}/preview", params={"collection": COLLECTION,
                                                         "item": "pneo-2"})  # fmt: skip
    assert pic.status_code == 200
    assert pic.content == JPEG  # an archive item: its quicklook from the search
    gone = web.get(f"/image-search/{cid}/preview", params={"collection": COLLECTION,
                                                          "item": "pneo-7"})  # fmt: skip
    assert gone.status_code == 404
    assert "search again" in gone.json()["detail"]
    other = web.post("/image-search", json={"connection": cid, "bbox": [34, 31, 35, 32],
                                            "collections": ["sentinel-2-l2a"]})  # fmt: skip
    assert other.status_code == 422
    wanted = {"connection": cid, "collection": COLLECTION, "item": "pneo-1"}
    started = web.post("/image-search/downloads", json=wanted)
    assert started.status_code == 202
    for _ in range(200):
        d = web.get(f"/image-search/downloads/{started.json()['id']}").json()
        if d["state"] in ("done", "failed"):
            break
        time.sleep(0.02)
    assert d["state"] == "done", d
    product = tmp_path / "downloads" / "local" / COLLECTION / "pneo-1"
    assert (product / "PNEO" / "IMG.JP2").exists()


def test_a_search_serves_when_the_deliveries_fail() -> None:
    server = Airbus([feature(1)])
    broken = OneAtlasLayer(deliveries_url=f"{DATA}/missing")  # type: ignore[arg-type]
    with client(server) as c:
        found = list(search(c, broken, req()))
        with pytest.raises(ConnectorError):  # a workflow's: it looks again later instead
            search_whole(c, broken, req())
        with pytest.raises(ConnectorError, match="collections"):
            catalogue_item(c, LAYER, "sentinel-2-l2a", "pneo-1")
    assert [i.id for i in found] == ["pneo-1"]
    assert "product" not in found[0].assets


def test_the_search_reads_at_most_max_items() -> None:
    import georeg.connectors.oneatlas as oa  # noqa: PLC0415

    server = Airbus([feature(n) for n in range(4)], page=2)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(oa, "PAGE", 2)
        with client(server) as c:
            found = list(oa.search(c, OneAtlasLayer(), req(), max_items=2))
    assert len(found) == 2  # one page at most
