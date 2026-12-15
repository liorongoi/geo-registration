"""The MCP server (georeg.coordinator.mcp_server): an outside MCP client finds
image_to_ground and ground_to_image, calls them with a token a signed-in user issued, and
a point round-trips (the Phase 4 gate); tokens, the allow-list, who sees what, and the
audit log."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, ClassVar

import httpx2
import numpy as np
import pytest
import rasterio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from rasterio.transform import from_origin

from georeg.audit import MemoryAuditLog
from georeg.connectors.height import HeightConfig, update_index
from georeg.coordinator import api
from georeg.coordinator.auth import LocalAdmin, Sessions, SignIn, User
from georeg.coordinator.tokens import MAX_PER_OWNER, MemoryTokenStore, TokenIn, Tokens
from georeg.geometry.rpc import COEFFS, SCALARS, RpcModel
from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots
from georeg.parsers.rpc_write import rpc_to_rpb
from georeg.transforms import HeightShare

HOST = "georeg.example.test"
MODEL = scene_model(scene=SMALL_SCENE)


def _shifted(model: RpcModel, dl: float, ds: float) -> RpcModel:
    """The same model moved by (dl, ds) pixels: a stand-in for a corrected RPC."""
    scalars = {k: getattr(model, k) for k in SCALARS}
    scalars["line_off"] += dl
    scalars["samp_off"] += ds
    return RpcModel.from_coefficients(dict(zip(COEFFS, model.coeffs.T, strict=True)), **scalars)


REFINED = _shifted(MODEL, 3.0, -2.0)


class Directory:
    PASSWORDS: ClassVar[dict[str, str]] = {"dana": "dana-pw", "noa": "noa-pw", "root": "root-pw"}

    def authenticate(self, name: str, password: str) -> User | None:
        if self.PASSWORDS.get(name) != password:
            return None
        return User(name, name.title(), admin=name == "root")


def _dem(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=400, height=400, count=1,
                       dtype="float32", crs="EPSG:4326",
                       transform=from_origin(35.19, 31.79, 1e-4, 1e-4)) as dst:  # fmt: skip
        dst.write(np.full((1, 400, 400), 420.0, np.float32))


class Site:
    def __init__(self, root: Path, *, allow: tuple[str, ...] = ()) -> None:
        self.root = root
        rng = np.random.default_rng(3)
        open_rpc_image(root / "raw.tif", MODEL,
                       rng.integers(0, 4000, (1, 1000, 1000), dtype=np.uint16)).close()  # fmt: skip
        _dem(root / "height" / "glo30" / "dem.tif")
        (root / "out").mkdir()
        self.roots = StorageRoots({"in": root})
        config = HeightConfig.model_validate(
            {"folders": [{"name": "glo30", "folder": "in:height/glo30", "datum": "ellipsoid"}]}
        )
        update_index(config.folders[0], self.roots, root / "cache")
        self.log = MemoryAuditLog()
        self.orchestrator = MemoryOrchestrator()
        access = api.Access(SignIn(Directory(), LocalAdmin(None)), Sessions(), hosts=(HOST,),
                            secure=False)  # fmt: skip
        self.app: FastAPI = api.create_app(
            self.orchestrator, self.roots, audit=self.log, access=access,
            heights=HeightShare(config, self.roots, root / "cache"), mcp_allow=allow,
        )  # fmt: skip
        self.client = TestClient(self.app, base_url=f"http://{HOST}")

    def sign_in(self, name: str) -> None:
        self.client.cookies.clear()
        r = self.client.post("/login", json={"name": name, "password": f"{name}-pw"})
        assert r.status_code == 200, r.text

    def token(self, name: str) -> str:
        self.sign_in(name)
        r = self.client.post("/mcp-tokens", json={"name": "test agent", "days": 7})
        assert r.status_code == 201, r.text
        return str(r.json()["token"])

    def job(self, owner: str) -> str:
        """A finished mission of ``owner``'s: its image ``raw`` has a corrected RPC."""
        self.sign_in(owner)
        mission = {"owner": owner, "images": [{"path": "in:raw.tif"}],
                   "ortho": "in:height/glo30/dem.tif", "dem": ["in:height/glo30/dem.tif"],
                   "output": "in:out", "vendor_ce90_m": 5}  # fmt: skip
        r = self.client.post("/missions", json=mission)
        assert r.status_code == 201, r.text
        job_id = str(r.json()["job_id"])
        folder = self.root / "out" / job_id / "raw"
        folder.mkdir(parents=True)
        qa = {"grade": {"grade": "B"}, "provisional": False,
              "rpc_out": {"rpb": {"path": f"in:out/{job_id}/raw/raw.RPB"}, "clip": None},
              "job": {"job_id": job_id, "exported_at": "2026-12-14T10:00:00Z",
                      "licence": {"provider": None, "order_id": "PO-7"}}}  # fmt: skip
        (folder / "raw_qa.json").write_text(json.dumps(qa), encoding="utf-8")
        (folder / "raw.RPB").write_text(rpc_to_rpb(REFINED), encoding="ascii")
        return job_id


async def _session(app: FastAPI, token: str | None, address: str, work: Any) -> Any:
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    transport = httpx2.ASGITransport(app=app, client=(address, 4000))
    http = httpx2.AsyncClient(transport=transport, base_url=f"http://{HOST}", headers=headers)
    async with (
        app.router.lifespan_context(app),
        http,
        Client(streamable_http_client(f"http://{HOST}/mcp", http_client=http)) as c,
    ):
        return await work(c)


def run(site: Site, token: str | None, work: Any, address: str = "127.0.0.1") -> Any:
    return asyncio.run(_session(site.app, token, address, work))


def _answer(result: Any) -> dict[str, Any]:
    assert not result.is_error, result.content
    return dict(result.structured_content)


@pytest.fixture
def site(tmp_path: Path) -> Site:
    return Site(tmp_path)


def test_an_outside_client_finds_the_tools_and_a_point_round_trips(site: Site) -> None:
    job_id = site.job("dana")
    token = site.token("dana")
    pixels = [{"line": 120.5, "sample": 340.25}, {"line": 800.0, "sample": 66.0}]

    async def work(c: Client) -> tuple[Any, ...]:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        image = {"job": job_id, "unit": "raw"}
        ground = await c.call_tool(
            "image_to_ground", {"image": image, "points": pixels, "datum": "ellipsoid"}
        )
        g = _answer(ground)
        back = await c.call_tool(
            "ground_to_image",
            {
                "image": image,
                "datum": "ellipsoid",
                "points": [
                    {"lat": p["lat"], "lon": p["lon"], "height": p["height"]} for p in g["points"]
                ],
            },
        )
        original = await c.call_tool(
            "image_to_ground",
            {"image": {**image, "rpc": "original"}, "points": pixels[:1], "datum": "ellipsoid"},
        )
        datums = await c.call_tool("height_datums", {})
        return tools, g, _answer(back), _answer(original), _answer(datums)

    tools, g, back, original, datums = run(site, token, work)
    assert {"image_to_ground", "ground_to_image", "height_datums"} <= set(tools)
    schema = tools["image_to_ground"].input_schema
    assert {"image", "points", "datum"} <= set(schema["required"])
    assert tools["ground_to_image"].output_schema is not None
    # The corrected RPC, said so (FR-XFM-005), with heights from the terrain.
    assert g["rpc"]["kind"] == "refined"
    assert g["rpc"]["job"] == job_id
    assert (g["rpc"]["grade"], g["rpc"]["area"]) == ("B", None)
    assert g["rpc"]["exported_at"] == "2026-12-14T10:00:00Z"
    assert g["rpc"]["licence"]["order_id"] == "PO-7"
    for p in g["points"]:
        assert p["height_source"] == "glo30"
        assert abs(p["height"] - 420.0) < 0.05
    for want, got in zip(pixels, back["points"], strict=True):
        assert got["inside"]
        assert abs(got["line"] - want["line"]) < 0.01
        assert abs(got["sample"] - want["sample"]) < 0.01
    # The supplier's RPC puts the same pixel elsewhere on the ground.
    assert original["rpc"]["kind"] == "original"
    assert original["points"][0]["lat"] != g["points"][0]["lat"]
    assert datums == {"datums": ["ellipsoid"], "terrain": True}
    # Every call is in the audit log, as the user and the agent.
    calls = [e for e in site.log.entries(100, None, None) if e.action.startswith("mcp.")]
    actions = {e.action for e in calls}
    assert {"mcp.token.issued", "mcp.image_to_ground", "mcp.ground_to_image"} <= actions
    used = [e for e in calls if e.action == "mcp.image_to_ground"]
    assert {(e.actor, e.detail["agent"], e.detail["points"]) for e in used} == {
        ("dana", "test agent", 2),
        ("dana", "test agent", 1),
    }


def test_an_image_by_path_and_refusals_in_plain_words(site: Site) -> None:
    token = site.token("dana")

    async def work(c: Client) -> list[Any]:
        calls = [
            ("image_to_ground", {"image": {"path": "in:raw.tif"},
                                 "points": [{"line": 10, "sample": 10, "height": 400}],
                                 "datum": "ellipsoid"}),
            ("image_to_ground", {"image": {"path": "in:raw.tif", "rpc": "original"},
                                 "points": [{"line": 10, "sample": 10}], "datum": "egm96"}),
            ("image_to_ground", {"image": {"path": "in:missing.tif", "rpc": "original"},
                                 "points": [{"line": 10, "sample": 10}], "datum": "ellipsoid"}),
            ("image_to_ground", {"image": {"job": "0" * 32, "unit": "raw"},
                                 "points": [{"line": 10, "sample": 10}], "datum": "ellipsoid"}),
            ("ground_to_image", {"image": {"path": "in:raw.tif", "rpc": "original"},
                                 "points": [{"lat": 31.77, "lon": 35.21, "height": 1},
                                            {"lat": 31.77, "lon": 35.21}],
                                 "datum": "ellipsoid"}),
            ("image_to_ground", {"image": {"path": "in:raw.tif", "rpc": "refined"},
                                 "points": [{"line": 10, "sample": 10}], "datum": "ellipsoid"}),
        ]  # fmt: skip
        return [await c.call_tool(name, args) for name, args in calls]

    ok, datum, missing, job, mixed, bad = run(site, token, work)
    assert bad.is_error  # the arguments do not fit: refused by the SDK, and logged
    assert _answer(ok)["rpc"] == {**_answer(ok)["rpc"], "kind": "original", "job": None}
    for refused, words in ((datum, "vertical datum"), (missing, "cannot be read"),
                           (job, "no job"), (mixed, "every point or for none")):  # fmt: skip
        assert refused.is_error
        text = refused.content[0].text
        assert words in text
        assert str(site.root) not in text
    refused = [e for e in site.log.entries(100, None, None)
               if e.outcome == "refused" and e.action == "mcp.image_to_ground"]  # fmt: skip
    assert len(refused) == 4  # once each, the SDK's own refusal too
    assert any("rpc" not in e.subject and e.detail["agent"] == "test agent" for e in refused)
    assert all(len(e.detail["grant"]) == 32 for e in refused)  # the token's id, not redacted


def test_users_see_only_their_own_results(site: Site) -> None:
    job_id = site.job("dana")
    noa, root = site.token("noa"), site.token("root")
    args = {"image": {"job": job_id, "unit": "raw"}, "datum": "ellipsoid",
            "points": [{"line": 1, "sample": 1, "height": 0}]}  # fmt: skip
    rpb = {"image": {"path": f"in:out/{job_id}/raw/raw.tif", "rpc_file":
                     f"in:out/{job_id}/raw/raw.RPB", "rpc": "original"},
           "datum": "ellipsoid", "points": [{"line": 1, "sample": 1, "height": 0}]}  # fmt: skip

    async def work(c: Client) -> tuple[Any, Any]:
        return await c.call_tool("image_to_ground", args), await c.call_tool("image_to_ground", rpb)

    by_noa = run(site, noa, work)
    assert all(r.is_error for r in by_noa)
    assert "no job" in by_noa[0].content[0].text
    assert "no file" in by_noa[1].content[0].text
    by_root = run(site, root, work)  # an administrator's agent: never admin rights
    assert all(r.is_error for r in by_root)
    assert "no job" in by_root[0].content[0].text


def test_tokens_and_the_allow_list(tmp_path: Path) -> None:
    site = Site(tmp_path, allow=("10.20.0.0/16",))

    async def tools(c: Client) -> list[str]:
        return [t.name for t in (await c.list_tools()).tools]

    # No token, a wrong one, or one from outside the allowed networks: refused.
    for token, address in ((None, "127.0.0.1"), ("grt_nope", "127.0.0.1")):
        with pytest.raises(BaseException):  # noqa: B017,PT011 (the SDK's own error group)
            run(site, token, tools, address)
    token = site.token("dana")
    assert "image_to_ground" in run(site, token, tools, "10.20.3.4")
    with pytest.raises(BaseException):  # noqa: B017,PT011
        run(site, token, tools, "192.0.2.7")
    # The list shows tokens, never their secret; their owner or an admin removes them.
    listed = site.client.get("/mcp-tokens").json()
    assert [t["name"] for t in listed] == ["test agent"]
    assert "token" not in listed[0]
    assert "sha256" not in listed[0]
    site.sign_in("noa")
    assert site.client.get("/mcp-tokens").json() == []
    assert site.client.delete(f"/mcp-tokens/{listed[0]['id']}").status_code == 404
    site.sign_in("root")
    assert len(site.client.get("/mcp-tokens").json()) == 1
    assert site.client.delete(f"/mcp-tokens/{listed[0]['id']}").status_code == 204
    with pytest.raises(BaseException):  # noqa: B017,PT011
        run(site, token, tools)
    # Issuing needs a signed-in user.
    site.client.cookies.clear()
    assert site.client.post("/mcp-tokens", json={"name": "x"}).status_code == 401
    assert site.client.post("/mcp", json={}).status_code == 403  # no address: not allowed


def test_token_rules() -> None:
    now = [1000.0]
    tokens = Tokens(MemoryTokenStore(), clock=lambda: now[0])
    dana = User("dana", "Dana")
    secret, token = tokens.issue(dana, TokenIn(name="agent", days=1))
    assert secret.startswith("grt_")
    assert secret not in json.dumps(token.view())
    assert tokens.check(secret) == token
    assert tokens.check(secret + "x") is None
    assert tokens.check("Bearer " + secret) is None
    now[0] += 86_401
    assert tokens.check(secret) is None  # ended
    for _ in range(MAX_PER_OWNER):
        tokens.issue(dana, TokenIn(name="agent"))
    with pytest.raises(ValueError, match="remove one"):
        tokens.issue(dana, TokenIn(name="agent"))
    with pytest.raises(ValueError, match="pattern"):
        TokenIn(name="bad\nname")
    with pytest.raises(ValueError, match="less than or equal"):
        TokenIn(name="agent", days=91)


def test_serve_takes_the_height_share_and_the_allow_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from georeg.cli import main  # noqa: PLC0415

    seen: dict[str, Any] = {}

    def fake_serve(*_: object, heights: object, mcp_allow: object, **__: object) -> None:
        seen.update(heights=heights, allow=mcp_allow)

    monkeypatch.setattr(api, "serve", fake_serve)
    config = tmp_path / "height.json"
    config.write_text(
        json.dumps({"folders": [{"name": "glo30", "folder": "in:glo30", "datum": "ellipsoid"}]})
    )
    root = ["--root", f"in={tmp_path}"]
    assert main(["serve", *root, "--height", str(config), "--height-cache", str(tmp_path),
                 "--mcp-allow", "10.20.0.0/16"]) == 0  # fmt: skip
    assert isinstance(seen["heights"], HeightShare)
    assert seen["heights"].datums == ("ellipsoid",)
    assert seen["allow"] == ("10.20.0.0/16",)
    assert main(["serve", *root, "--height", str(config)]) == 1  # no cache folder
    assert main(["serve", *root, "--mcp-allow", "not-a-network"]) == 1


def test_forwarded_addresses_are_checked_against_the_allow_list() -> None:
    from georeg.coordinator.mcp_server import _Gate  # noqa: PLC0415

    gate = _Gate(lambda *_: None, Tokens(MemoryTokenStore()), ("10.20.0.0/16",),  # type: ignore[arg-type]
                 ("192.0.2.10",))  # fmt: skip

    def scope(peer: str, forwarded: str | None = None) -> dict[str, Any]:
        headers = [] if forwarded is None else [(b"x-forwarded-for", forwarded.encode())]
        return {"type": "http", "client": (peer, 1), "headers": headers}

    assert gate.allowed(scope("127.0.0.1"))  # this machine
    assert gate.allowed(scope("10.20.1.1"))
    assert not gate.allowed(scope("198.51.100.7"))
    assert gate.allowed(scope("192.0.2.10", "198.51.100.7, 10.20.5.5"))  # via NGINX
    assert not gate.allowed(scope("192.0.2.10", "10.20.5.5, 198.51.100.7"))
    assert not gate.allowed(scope("192.0.2.10", "127.0.0.1"))  # a claim, not this machine
    assert not gate.allowed(scope("127.0.0.1", "198.51.100.7"))  # a local NGINX
    assert not gate.allowed(scope("198.51.100.7", "10.20.5.5"))  # not a proxy: not trusted
