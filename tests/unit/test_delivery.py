"""MCP client mode (georeg.coordinator.delivery): targets on the site's network only,
results sent automatically or on demand with the files each target takes, retried on
failure, shown per image and logged; and one real round trip to an MCP server."""

from __future__ import annotations

import base64
import ipaddress
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from tests.unit.test_mcp import Site

from georeg.coordinator.delivery import (
    HIDDEN,
    MAX_ATTEMPTS,
    DeliveryError,
    DeliveryService,
    MemoryDeliveryStore,
    check_address,
    fill,
    mcp_call,
    mcp_tools,
)
from georeg.jobs.model import Resource

NETS = (ipaddress.ip_network("10.30.0.0/16"),)


class FakeTarget:
    """A target MCP server's tool, as calls to it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, str, dict[str, Any]]] = []
        self.fail: str | None = None

    def call(self, url: str, token: str | None, tool: str, arguments: dict[str, Any]) -> str:
        self.calls.append((url, token, tool, arguments))
        if self.fail is not None:
            raise DeliveryError(self.fail)
        return "stored"

    def tools(self, url: str, token: str | None) -> dict[str, Any]:
        return {"receive_result": {"type": "object"}}


def _site(tmp_path: Path) -> tuple[Site, DeliveryService, FakeTarget, list[float]]:
    site = Site(tmp_path)
    sender: DeliveryService = site.app.state.delivery
    fake = FakeTarget()
    now = [time.time()]
    sender.allow = NETS
    sender.call, sender.list_tools = fake.call, fake.tools
    sender.resolve = lambda host: {"target.site.test": ["10.30.1.2"]}[host]
    sender.wall = lambda: now[0]
    return site, sender, fake, now


def _finish(site: Site, job_id: str) -> None:
    """Run every task of the queue to its end, and give the result a full QA JSON."""
    q = site.orchestrator
    for resource in (Resource.CPU, Resource.GPU, Resource.CPU, Resource.GPU):
        while (lease := q.claim("w", resource)) is not None:
            q.complete(lease)
    folder = site.root / "out" / job_id / "raw"
    qa = json.loads((folder / "raw_qa.json").read_text(encoding="utf-8"))
    qa |= {"image": "raw", "grade": "B", "ce90_m": 2.5,
           "job": {**qa["job"], "image": "in:raw.tif", "ortho": "in:height/glo30/dem.tif",
                   "dem": ["in:height/glo30/dem.tif"], "geoid": None, "area": None}}  # fmt: skip
    (folder / "raw_qa.json").write_text(json.dumps(qa), encoding="utf-8")


def _target(**over: Any) -> dict[str, Any]:
    return {"name": "archive", "url": "http://target.site.test:8080/mcp", "token": "tok-1",
            "tool": "receive_result", "results": ["rpc", "qa"], "mode": "automatic",
            "arguments": {"job": "{job_id}", "image": "{unit}", "files": "{files}",
                          "note": "grade {grade} for {unit}"}} | over  # fmt: skip


def test_addresses_only_on_the_sites_networks() -> None:
    with pytest.raises(DeliveryError, match="client mode is off"):
        check_address("http://10.30.0.5/mcp", ())
    check_address("http://10.30.0.5/mcp", NETS)
    with pytest.raises(DeliveryError, match="outside the site"):
        check_address("http://192.0.2.7/mcp", NETS)
    with pytest.raises(DeliveryError, match="outside the site"):  # one address out is enough
        check_address("http://t.test/mcp", NETS, lambda _: ["10.30.0.5", "192.0.2.7"])
    with pytest.raises(DeliveryError, match="cannot be found"):
        check_address("http://t.test/mcp", NETS, lambda _: [])


def test_placeholders() -> None:
    values = {"job_id": "j1", "unit": "raw", "grade": "B", "files": [{"name": "a"}],
              "ce90_m": None}  # fmt: skip
    template = {"a": "{files}", "b": ["{job_id}", "id {job_id}/{unit} {ce90_m}"], "c": 3,
                "d": "{other}"}  # fmt: skip
    assert fill(template, values) == {"a": [{"name": "a"}], "b": ["j1", "id j1/raw "], "c": 3,
                                      "d": "{other}"}  # fmt: skip


def test_an_automatic_target_receives_each_verified_image(tmp_path: Path) -> None:
    site, sender, fake, now = _site(tmp_path)
    site.sign_in("dana")
    r = site.client.post("/mcp-targets", json=_target())
    assert r.status_code == 201, r.text
    tid = r.json()["id"]
    assert r.json()["token"] == HIDDEN
    assert r.json()["test"]["ok"]
    now[0] += 1
    job_id = site.job("dana")
    other = site.job("noa")  # another user's job: not dana's target's
    assert sender.tick() == 0  # nothing has passed verification yet
    _finish(site, job_id)
    _finish(site, other)
    assert sender.tick() == 1
    [(url, token, tool, args)] = fake.calls
    assert (url, token, tool) == ("http://target.site.test:8080/mcp", "tok-1", "receive_result")
    assert (args["job"], args["image"], args["note"]) == (job_id, "raw", "grade B for raw")
    files = {f["kind"] + ":" + f["name"]: f for f in args["files"]}
    assert set(files) == {"rpc:raw.RPB", "qa:raw_qa.json"}
    assert b"lineOffset" in base64.b64decode(files["rpc:raw.RPB"]["content_base64"])
    assert sender.tick() == 0  # sent once only
    site.sign_in("dana")
    [d] = site.client.get(f"/jobs/{job_id}/deliveries").json()["deliveries"]
    assert (d["target"], d["state"], d["attempts"]) == ("archive", "sent", 1)
    assert d["files"] == [f"in:out/{job_id}/raw/raw.RPB", f"in:out/{job_id}/raw/raw_qa.json"]
    sent = [e for e in site.log.entries(100, None, None) if e.action == "mcc.send"]
    assert [(e.actor, e.outcome, e.detail["target"]) for e in sent] == [("dana", "ok", "archive")]
    # The token never shows; another user does not see the target.
    assert "tok-1" not in json.dumps(site.client.get("/mcp-targets").json())
    site.sign_in("noa")
    assert site.client.get("/mcp-targets").json()["targets"] == []
    assert site.client.post(f"/mcp-targets/{tid}/test").status_code == 404


def test_on_demand_with_retries_and_the_report(tmp_path: Path) -> None:
    site, sender, fake, now = _site(tmp_path)
    job_id = site.job("dana")
    _finish(site, job_id)
    site.sign_in("dana")
    spec = _target(mode="on_demand", results=["report"])
    tid = site.client.post("/mcp-targets", json=spec).json()["id"]
    assert sender.tick() == 0  # on demand: nothing goes by itself
    fake.fail = "the target refused: disk full"
    r = site.client.post(f"/mcp-targets/{tid}/send", json={"job_id": job_id})
    assert r.status_code == 202, r.text
    assert sender.tick() == 1
    [d] = site.client.get(f"/jobs/{job_id}/deliveries").json()["deliveries"]
    assert (d["state"], d["error"]) == ("queued", "the target refused: disk full")
    assert sender.tick() == 0  # waits before the next attempt
    for _ in range(MAX_ATTEMPTS - 1):
        now[0] += 3600
        sender.tick()
    [d] = site.client.get(f"/jobs/{job_id}/deliveries").json()["deliveries"]
    assert (d["state"], d["attempts"]) == ("failed", MAX_ATTEMPTS)
    fake.fail = None  # pressing Send again starts over
    site.client.post(f"/mcp-targets/{tid}/send", json={"job_id": job_id, "unit": "raw"})
    assert sender.tick() == 1
    pdf = fake.calls[-1][3]["files"][0]
    assert (pdf["kind"], pdf["mime_type"]) == ("report", "application/pdf")
    assert base64.b64decode(pdf["content_base64"]).startswith(b"%PDF")
    # Another user's job cannot be sent through dana's target.
    noas = site.job("noa")
    site.sign_in("dana")
    r = site.client.post(f"/mcp-targets/{tid}/send", json={"job_id": noas})
    assert r.status_code == 404


def test_target_rules(tmp_path: Path) -> None:
    site, sender, _, _ = _site(tmp_path)
    site.sign_in("dana")
    assert site.client.post("/mcp-targets", json=_target(scope="all")).status_code == 403
    out = site.client.post("/mcp-targets", json=_target(url="http://192.0.2.7/mcp"))
    assert out.status_code == 422
    assert "outside the site" in out.text
    assert site.client.post("/mcp-targets", json=_target(token=HIDDEN)).status_code == 422
    tid = site.client.post("/mcp-targets", json=_target()).json()["id"]
    kept = site.client.put(f"/mcp-targets/{tid}", json=_target(token=HIDDEN, name="archive 2"))
    assert kept.status_code == 200, kept.text
    target = sender.store.target(tid)
    assert target is not None
    assert target.spec["token"] != "tok-1"  # sealed at rest
    moved = _target(token=HIDDEN, url="http://10.30.9.9/mcp")
    assert site.client.put(f"/mcp-targets/{tid}", json=moved).status_code == 422
    site.sign_in("root")
    assert site.client.post("/mcp-targets", json=_target(scope="all")).status_code == 201
    assert len(site.client.get("/mcp-targets").json()["targets"]) == 2
    sender.allow = ()
    off = site.client.post("/mcp-targets", json=_target(name="x"))
    assert "client mode is off" in off.text


def test_serve_takes_the_client_networks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from georeg.cli import main  # noqa: PLC0415
    from georeg.coordinator import api  # noqa: PLC0415

    seen: dict[str, Any] = {}
    monkeypatch.setattr(api, "serve", lambda *_, mcc_allow, **__: seen.update(allow=mcc_allow))
    root = ["--root", f"in={tmp_path}"]
    assert main(["serve", *root, "--mcc-allow", "10.30.0.0/16"]) == 0
    assert seen["allow"] == ("10.30.0.0/16",)
    assert main(["serve", *root, "--mcc-allow", "nowhere"]) == 1


def test_a_real_mcp_target(tmp_path: Path) -> None:
    """A watch-folder-style automatic delivery reaches a real MCP server over HTTP."""
    import uvicorn  # noqa: PLC0415
    from mcp.server import MCPServer  # noqa: PLC0415

    received: list[dict[str, Any]] = []
    target = MCPServer("archive")

    @target.tool()
    def receive_result(job: str, files: list[dict[str, Any]]) -> str:
        received.append({"job": job, "files": files})
        return f"kept {len(files)} files"

    app = target.streamable_http_app(stateless_http=True, json_response=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.02)
        url = f"http://127.0.0.1:{port}/mcp"
        assert "receive_result" in mcp_tools()(url, None)
        answer = mcp_call()(url, None, "receive_result", {"job": "j", "files": [{"a": 1}]})
        assert answer == "kept 1 files"
        assert received == [{"job": "j", "files": [{"a": 1}]}]
        with pytest.raises(DeliveryError, match="refused"):
            mcp_call()(url, None, "receive_result", {"job": "j"})  # files missing
        with pytest.raises(DeliveryError, match="cannot be reached"):
            mcp_call()(f"http://127.0.0.1:{port}/nothing", None, "receive_result", {})
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_the_store_keeps_one_delivery_per_image() -> None:
    from georeg.coordinator.delivery import Delivery  # noqa: PLC0415

    store = MemoryDeliveryStore()
    d = Delivery("a" * 32, "t", "j", "raw", "dana", "queued", 1.0, next_at=1.0)
    assert store.add_delivery(d)
    assert not store.add_delivery(Delivery("b" * 32, "t", "j", "raw", "dana", "queued", 2.0))
    assert store.sent_keys("t") == {("j", "raw")}
    assert [x.id for x in store.due(5.0)] == [d.id]
