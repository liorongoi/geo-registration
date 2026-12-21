"""A saved map service in the app: its layers listed before it is saved, the folder for
fetched orthophotos, and its tiles on the map (georeg.coordinator.service_tiles)."""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.warp import transform

from georeg.audit import MemoryAuditLog
from georeg.connectors import http as connector_http
from georeg.connectors.http import Connection, ServiceClient
from georeg.connectors.library import HIDDEN, MemoryConnectionStore, SavedConnection, seal
from georeg.connectors.reference import XyzLayer, open_provider
from georeg.connectors.vault import Vault
from georeg.coordinator import api, service_tiles
from georeg.coordinator.auth import LocalAdmin, Sessions, SignIn, User
from georeg.coordinator.references import References
from georeg.coordinator.review import EMPTY_TILE, tile_bounds
from georeg.coordinator.service_tiles import draw
from georeg.jobs import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots

AUTH = "Basic " + base64.b64encode(b"dana:pass word").decode()
#: A tile matrix set in UTM 36N: 256-pixel tiles of 40 m and 10 m pixels.
_TOP = (600000.0, 3700000.0)
WMTS = """<?xml version="1.0"?>
<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1"
  xmlns:xlink="http://www.w3.org/1999/xlink" version="1.0.0">
<Contents><Layer><ows:Title>Ortho 2026</ows:Title><ows:Identifier>ortho</ows:Identifier>
<Style isDefault="true"><ows:Identifier>default</ows:Identifier></Style>
<Format>image/png</Format><TileMatrixSetLink><TileMatrixSet>utm</TileMatrixSet>
</TileMatrixSetLink></Layer>
<TileMatrixSet><ows:Identifier>utm</ows:Identifier>
<ows:SupportedCRS>urn:ogc:def:crs:EPSG::32636</ows:SupportedCRS>
{matrices}</TileMatrixSet></Contents></Capabilities>""".format(matrices="".join(
    f"<TileMatrix><ows:Identifier>{i}</ows:Identifier><ScaleDenominator>{px / 0.00028}"
    f"</ScaleDenominator><TopLeftCorner>{_TOP[0]} {_TOP[1]}</TopLeftCorner><TileWidth>256"
    f"</TileWidth><TileHeight>256</TileHeight><MatrixWidth>{n}</MatrixWidth>"
    f"<MatrixHeight>{n}</MatrixHeight></TileMatrix>"
    for i, px, n in ((0, 40.0, 40), (1, 10.0, 160))))  # fmt: skip
WMS = """<WMT_MS_Capabilities version="1.1.1"><Service><Name>x</Name></Service><Capability>
<Request><GetMap><Format>image/jpeg</Format><Format>image/png</Format></GetMap></Request>
<Layer><SRS>EPSG:3857</SRS><Layer><Name>ortho</Name><Title>Ortho</Title></Layer></Layer>
</Capability></WMT_MS_Capabilities>"""


def _picture(east: np.ndarray, north: np.ndarray) -> bytes:
    """A pixel's place, as its colour: red goes with easting, green with northing (UTM)."""
    red = (east - _TOP[0]) / 400000 * 255
    green = (_TOP[1] - north) / 400000 * 255
    rgb = np.stack([red, green, np.full_like(red, 128)], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8), "RGB").save(buf, "PNG")
    return buf.getvalue()


class Service:
    """A WMTS and a WMS that want a user name, a password and an extra parameter."""

    def __init__(self) -> None:
        self.seen: list[httpx.Request] = []
        self.down = False

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.seen.append(req)
        q = {k.lower(): v for k, v in req.url.params.items()}
        if self.down:
            return httpx.Response(503)
        if req.headers.get("authorization") != AUTH or q.get("sitekey") != "k-123":
            return httpx.Response(401)
        if q["request"] == "GetCapabilities":
            return httpx.Response(200, text=WMTS if q["service"] == "WMTS" else WMS)
        if q["request"] == "GetTile":
            px = (40.0, 10.0)[int(q["tilematrix"])]
            at = (np.arange(256) + 0.5) * px
            east = _TOP[0] + int(q["tilecol"]) * 256 * px + at
            north = _TOP[1] - int(q["tilerow"]) * 256 * px - at
            return httpx.Response(200, content=_picture(*np.meshgrid(east, north)))
        x0, y0, x1, y1 = (float(v) for v in q["bbox"].split(","))
        w, h = int(q["width"]), int(q["height"])
        xs, ys = np.meshgrid(x0 + (np.arange(w) + 0.5) * (x1 - x0) / w,
                             y1 - (np.arange(h) + 0.5) * (y1 - y0) / h)  # fmt: skip
        e, n = transform("EPSG:3857", "EPSG:32636", xs.ravel(), ys.ravel())
        return httpx.Response(200, content=_picture(np.reshape(e, (h, w)), np.reshape(n, (h, w))))


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Service:
    found = Service()
    real = httpx.Client

    def client(**kw: Any) -> httpx.Client:
        return real(**{**kw, "transport": httpx.MockTransport(found)})

    monkeypatch.setattr(connector_http.httpx, "Client", client)
    return found


CONN = {"url": "https://maps.test/wmts",
        "auth": {"kind": "basic", "username": "dana", "password": "pass word"},
        "add_ons": {"sitekey": "k-123"}}  # fmt: skip
LAYERS = {
    "wmts": {"kind": "wmts", "layer": "ortho", "tile_matrix_set": "utm"},
    "wms": {"kind": "wms", "layer": "ortho", "version": "1.1.1"},
}


def _new(kind: str = "wmts", **over: object) -> dict[str, Any]:
    return {"name": f"Site {kind}", "source": {"connection": CONN, "layer": LAYERS[kind]},
            "test_point": [34.9, 32.1]} | over  # fmt: skip


def _client(tmp_path: Path, **over: Any) -> TestClient:
    app = api.create_app(MemoryOrchestrator(), StorageRoots({"out": tmp_path}), **over)
    return TestClient(app, base_url="http://127.0.0.1:8000")


def _saved(client: TestClient, kind: str = "wmts", **over: object) -> str:
    r = client.post("/connections", json=_new(kind, **over))
    assert r.status_code == 201, r.text
    assert r.json()["test"]["ok"], r.json()["test"]
    cid: str = r.json()["id"]
    client.post(f"/connections/{cid}/acknowledge-terms")
    return cid


def _tile_at(lon: float, lat: float, z: int) -> tuple[int, int, int]:
    n = 1 << z
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return z, int((lon + 180) / 360 * n), int(y)


# ------------------------------------------------------- the layers, before saving


def test_layers_are_listed_before_a_service_is_saved(tmp_path: Path, service: Service) -> None:
    client = _client(tmp_path)
    r = client.post("/connection-layers", json={"connection": CONN, "kind": "wmts"})
    assert r.status_code == 200, r.text
    assert [x["name"] for x in r.json()["layers"]] == ["ortho"]
    assert r.json()["tile_matrix_sets"] == {"utm": "urn:ogc:def:crs:EPSG::32636"}
    r = client.post("/connection-layers", json={"connection": CONN, "kind": "wms"})
    assert r.json()["version"] == "1.1.1"  # what the service speaks, though 1.3.0 was asked
    assert r.json()["layers"][0]["crs"] == ["EPSG:3857"]
    assert client.get("/connections").json() == []  # nothing is kept

    wrong = CONN | {"auth": {"kind": "basic", "username": "dana", "password": "no"}}
    r = client.post("/connection-layers", json={"connection": wrong, "kind": "wmts"})
    assert r.status_code == 502
    assert "user name, password or token was refused" in r.json()["detail"]
    assert "k-123" not in r.text


def test_the_log_never_holds_a_request(
    tmp_path: Path, service: Service, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)  # the root logger, as the MCP server sets it
    assert _saved(_client(tmp_path))
    assert "k-123" not in caplog.text


def test_layers_of_a_saved_service_use_its_stored_secrets(tmp_path: Path, service: Service) -> None:
    client = _client(tmp_path)
    cid = _saved(client)
    shown = client.get(f"/connections/{cid}").json()["source"]["connection"]
    assert shown["auth"]["password"] == HIDDEN
    body = {"connection": shown, "kind": "wmts"}
    assert client.post("/connection-layers", json=body).status_code == 422
    assert client.post("/connection-layers", json=body | {"saved": cid}).status_code == 200
    # Never to another host: they must be entered again.
    n = len(service.seen)
    moved = body | {"saved": cid, "connection": shown | {"url": "https://elsewhere.test/wmts"}}
    assert client.post("/connection-layers", json=moved).status_code == 422
    assert client.post("/connection-layers", json=body | {"saved": "0" * 32}).status_code == 404
    assert len(service.seen) == n


# ------------------------------------------------------------------------ the folder


def test_the_reference_folder_is_chosen_in_the_app(tmp_path: Path) -> None:
    log = MemoryAuditLog()
    client = _client(tmp_path, audit=log)
    assert client.get("/reference-folder").json() == {
        "folder": None, "fixed": False, "lasting": False}  # fmt: skip
    (tmp_path / "refs").mkdir()
    r = client.put("/reference-folder", json={"folder": "out:refs"})
    assert r.json()["folder"] == "out:refs"
    assert list((tmp_path / "refs").iterdir()) == []  # the write check leaves nothing
    assert client.get("/settings").json()["settings"]["reference_folder"] == "out:refs"
    [change] = log.entries(action="settings.change")
    assert change.detail == {"reference_folder": {"from": None, "to": "out:refs"}}
    for bad in ("out:none", "nowhere:refs", "out:../x"):
        r = client.put("/reference-folder", json={"folder": bad})
        assert r.status_code == 422, bad
        assert str(tmp_path) not in r.text
        # The settings route asks the same of it.
        r = client.put("/settings", json={"settings": {"reference_folder": bad}})
        assert r.status_code == 422, bad
    client.put("/settings", json={"settings": {}}).raise_for_status()
    assert client.get("/reference-folder").json()["folder"] is None
    fixed = _client(tmp_path, reference_cache="out:refs")
    assert fixed.get("/reference-folder").json()["fixed"]
    assert fixed.put("/reference-folder", json={"folder": "out:refs"}).status_code == 409


def test_files_in_a_folder_used_before_are_still_removed(tmp_path: Path) -> None:
    past = ["out:new", "out:old", "gone:x"]
    refs = References(None, None, StorageRoots({"out": tmp_path}), None,  # type: ignore[arg-type]
                      chosen=lambda: "out:new", past=lambda: past)  # fmt: skip
    assert refs.folder == "out:new"
    for f in ("new", "old"):
        d = tmp_path / f / "once" / ("a" * 32)
        d.mkdir(parents=True)
        (d / "job").write_text("j1")
    assert refs.sweep(lambda j: True) == 2
    fixed = References(None, None, StorageRoots({"out": tmp_path}), "out:line",  # type: ignore[arg-type]
                       chosen=lambda: "out:new")  # fmt: skip
    assert fixed.folder == "out:line"


# ------------------------------------------------------------------------- the tiles


@pytest.mark.parametrize("kind", ["wmts", "wms"])
def test_a_tile_shows_the_service_in_its_place(tmp_path: Path, service: Service, kind: str) -> None:
    client = _client(tmp_path)
    cid = _saved(client, kind)
    z, x, y = _tile_at(34.9, 32.1, 13)
    r = client.get(f"/connections/{cid}/tiles/{z}/{x}/{y}.png")
    assert r.status_code == 200, r.text
    assert r.headers["cache-control"] == "private, max-age=3600"
    got = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA")).astype(float)
    assert got.shape == (256, 256, 4)
    assert (got[4:-4, 4:-4, 3] == 255).all()
    # The colour at each corner and the centre is that of the place it shows.
    w, _, e, n = tile_bounds(z, x, y)
    px = (e - w) / 256
    for row, col in ((8, 8), (8, 247), (128, 128), (247, 8), (247, 247)):
        [east], [north] = transform("EPSG:3857", "EPSG:32636",
                                    [w + (col + 0.5) * px], [n - (row + 0.5) * px])  # fmt: skip
        want = ((east - _TOP[0]) / 400000 * 255, (_TOP[1] - north) / 400000 * 255)
        assert got[row, col, :2] == pytest.approx(want, abs=1.6)
    asked = [q for q in service.seen if "GetTile" in str(q.url) or "GetMap" in str(q.url)]
    assert all(q.headers["authorization"] == AUTH for q in asked)


def test_a_tile_on_the_maps_own_grid_is_shown_as_it_is() -> None:
    pixels = np.random.default_rng(1).integers(0, 256, (256, 256, 3), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "PNG")
    fake = httpx.MockTransport(
        lambda _: httpx.Response(200, content=buf.getvalue(), headers={"content-type": "image/png"})
    )
    with ServiceClient(
        Connection.model_validate({"url": "https://maps.test/"}), transport=fake
    ) as c:
        z, x, y = _tile_at(34.9, 32.1, 14)
        tile = draw(c, open_provider(c, XyzLayer(template="{z}/{x}/{y}.png")), z, x, y)
    assert tile is not None
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(tile)))[..., :3], pixels)


def test_tiles_open_the_service_once_and_stay_few_when_zoomed_out(
    tmp_path: Path, service: Service
) -> None:
    client = _client(tmp_path)
    cid = _saved(client)
    service.seen.clear()
    for dx in range(3):
        z, x, y = _tile_at(34.9, 32.1, 14)
        assert client.get(f"/connections/{cid}/tiles/{z}/{x + dx}/{y}.png").status_code == 200
    asked = [q.url.params["REQUEST"] for q in service.seen]
    assert asked.count("GetCapabilities") == 1
    # Far out, hundreds of the service's finest-only tiles would be needed: none is asked for.
    n = len(service.seen)
    z, x, y = _tile_at(34.9, 32.1, 5)
    r = client.get(f"/connections/{cid}/tiles/{z}/{x}/{y}.png")
    assert (r.status_code, r.content) == (200, EMPTY_TILE)
    r = client.get(f"/connections/{cid}/tiles/14/0/0.png")  # outside its grid
    assert (r.status_code, r.content) == (200, EMPTY_TILE)
    assert len(service.seen) == n
    assert client.get(f"/connections/{cid}/tiles/1/2/0.png").status_code == 422


def test_tiles_are_refused_until_the_terms_allow_and_say_little_when_it_fails(
    tmp_path: Path, service: Service
) -> None:
    client = _client(tmp_path)
    cid = client.post("/connections", json=_new(cache_allowed=False)).json()["id"]
    z, x, y = _tile_at(34.9, 32.1, 14)
    url = f"/connections/{cid}/tiles/{z}/{x}/{y}.png"
    r = client.get(url)
    assert r.status_code == 409
    assert "not yet acknowledged the terms" in r.text
    client.post(f"/connections/{cid}/acknowledge-terms")
    service.down = True
    r = client.get(url)
    assert r.status_code == 502
    assert "maps.test" not in r.text  # the address is for administrators
    service.down = False
    assert client.get(url).status_code == 502  # not asked again at once
    changed = _new(cache_allowed=False, name="Renamed")
    client.put(f"/connections/{cid}", json=changed)  # a change opens it afresh
    r = client.get(url)
    assert (r.status_code, r.headers["cache-control"]) == (200, "no-store")
    client.delete(f"/connections/{cid}")
    assert client.get(url).status_code == 409


def test_a_failed_service_is_asked_again_after_a_while(tmp_path: Path, service: Service) -> None:
    links, vault, cid = MemoryConnectionStore(), Vault.ephemeral(), "a" * 32
    links.add(seal(SavedConnection.model_validate(_new()), vault, cid), "root", cid)
    links.acknowledge(cid, "root")
    now = [100.0]
    refs = References(links, vault, StorageRoots({"out": tmp_path}), None)
    tiles = service_tiles.ServiceTiles(refs, clock=lambda: now[0])
    at = _tile_at(34.9, 32.1, 14)
    service.down = True
    with pytest.raises(connector_http.ConnectorError):
        tiles.tile(cid, *at)
    service.down = False
    now[0] += service_tiles.RETRY_S
    assert tiles.tile(cid, *at)[0] is not None


def test_a_service_that_keeps_failing_is_left_alone_for_a_while(
    tmp_path: Path, service: Service
) -> None:
    client = _client(tmp_path)
    cid = _saved(client, "wms")
    z, x, y = _tile_at(34.9, 32.1, 14)
    url = f"/connections/{cid}/tiles/{z}/{x}/{y}.png"
    assert client.get(url).status_code == 200
    service.down = True
    n = len(service.seen)
    assert [client.get(url).status_code for _ in range(6)] == [502] * 6
    assert len(service.seen) - n == service_tiles.MAX_FAILED


# --------------------------------------------------------------------------- who may


class Directory:
    def authenticate(self, name: str, password: str) -> User | None:
        return User(name, name.title(), admin=name == "root") if password == "pw" else None


def test_users_see_the_service_but_do_not_set_it_up(tmp_path: Path, service: Service) -> None:
    access = api.Access(SignIn(Directory(), LocalAdmin(None)), Sessions(),
                        hosts=("georeg.example.test",), secure=False)  # fmt: skip
    app = api.create_app(MemoryOrchestrator(), StorageRoots({"out": tmp_path}), access=access)
    client = TestClient(app, base_url="http://georeg.example.test")
    z, x, y = _tile_at(34.9, 32.1, 14)
    assert client.get(f"/connections/{'a' * 32}/tiles/{z}/{x}/{y}.png").status_code == 401
    client.post("/login", json={"name": "root", "password": "pw"})
    cid = _saved(client)
    client.cookies.clear()
    client.post("/login", json={"name": "dana", "password": "pw"})
    assert client.get(f"/connections/{cid}/tiles/{z}/{x}/{y}.png").status_code == 200
    n = len(service.seen)
    body = {"connection": CONN, "kind": "wmts"}
    assert client.post("/connection-layers", json=body).status_code == 403
    assert client.put("/reference-folder", json={"folder": "out:refs"}).status_code == 403
    assert client.get("/reference-folder").status_code == 200
    assert len(service.seen) == n
    assert not re.search("maps.test|k-123", json.dumps(client.get("/connections").json()))
