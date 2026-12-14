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
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from tests.unit.test_mcp import Site

from georeg.connectors.library import HIDDEN
from georeg.coordinator.delivery import (
    CALL_TIMEOUT_S,
    MAX_ATTEMPTS,
    DeliveryError,
    DeliveryService,
    allowed_addresses,
    check_address,
    fill,
    guarded,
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
    qa = _qa(site, job_id)
    _qa(site, job_id, image="raw", grade="B", ce90_m=2.5,
        job={**qa["job"], "image": "in:raw.tif", "ortho": "in:height/glo30/dem.tif",
             "dem": ["in:height/glo30/dem.tif"], "geoid": None, "area": None})  # fmt: skip


def _qa(site: Site, job_id: str, **changes: Any) -> dict[str, Any]:
    """Change the image's QA JSON; returns it as it now is."""
    path = site.root / "out" / job_id / "raw" / "raw_qa.json"
    qa = json.loads(path.read_text(encoding="utf-8")) | changes
    path.write_text(json.dumps(qa), encoding="utf-8")
    return qa


def _exported(site: Site, job_id: str, at: float) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at))
    _qa(site, job_id, job={**_qa(site, job_id)["job"], "exported_at": stamp})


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


def test_a_real_mcp_target() -> None:
    """Deliveries reach a real MCP server over HTTP."""
    received: list[dict[str, Any]] = []
    target = MCPServer("archive")

    @target.tool()
    def receive_result(job: str, files: list[dict[str, Any]]) -> str:
        received.append({"job": job, "files": files})
        return f"kept {len(files)} files"

    server, thread, port = _serve(target)
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        assert "receive_result" in mcp_tools()(url, None)
        answer = mcp_call()(url, None, "receive_result", {"job": "j", "files": [{"a": 1}]})
        assert answer == "kept 1 files"
        assert received == [{"job": "j", "files": [{"a": 1}]}]
        with pytest.raises(DeliveryError, match="refused"):
            mcp_call()(url, None, "receive_result", {"job": "j"})  # files missing
        with pytest.raises(DeliveryError, match="cannot be reached") as down:
            mcp_call()(f"http://127.0.0.1:{port}/nothing", None, "receive_result", {})
        assert down.value.unreachable
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _serve(target: MCPServer) -> tuple[uvicorn.Server, threading.Thread, int]:
    open_host = TransportSecuritySettings(enable_dns_rebinding_protection=False)  # any name
    app = target.streamable_http_app(stateless_http=True, json_response=True,
                                     transport_security=open_host)  # fmt: skip
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    return server, thread, port


def test_the_address_checked_is_the_one_connected_to() -> None:
    """A name is looked up once, checked, and that address connected to: a name that
    changes after the check cannot lead outside (DNS rebinding)."""
    target = MCPServer("archive")

    @target.tool()
    def ping() -> str:
        return "pong"

    server, thread, port = _serve(target)
    local = (ipaddress.ip_network("127.0.0.0/8"),)
    url = f"http://archive.site.test:{port}/mcp"  # a name no DNS knows: only our lookup
    try:

        def pinned(to: str) -> Any:
            return mcp_call(lambda: guarded(lambda h: allowed_addresses(h, local, lambda _: [to])))

        inside = pinned("127.0.0.1")
        assert inside(url, None, "ping", {}) == "pong"
        outside = pinned("192.0.2.7")
        with pytest.raises(DeliveryError, match="outside the site"):
            outside(url, None, "ping", {})
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_arming_paths_only_and_final_refusals(tmp_path: Path) -> None:
    site, sender, fake, now = _site(tmp_path)
    early = site.job("dana")  # submitted before the target, verified after it was set up
    old = site.job("dana")
    _finish(site, old)  # verified before: never sent by itself
    _exported(site, old, now[0] - 60)
    site.sign_in("dana")
    now[0] += 10
    paths_only = _target(arguments={"where": "{paths}"}, results=["rpc", "report"])
    tid = site.client.post("/mcp-targets", json=paths_only).json()["id"]
    _finish(site, early)
    _exported(site, early, now[0] + 5)
    assert sender.tick() == 1
    [(_, _, _, args)] = fake.calls
    assert {p["name"] for p in args["where"]} == {"raw.RPB", "raw_report.pdf"}
    assert all("content_base64" not in p for p in args["where"])
    assert (site.root / "out" / early / "raw" / "raw_report.pdf").is_file()  # made for it
    [skipped] = site.client.get(f"/jobs/{old}/deliveries").json()["deliveries"]
    assert skipped["state"] == "skipped"
    assert sender.tick() == 0  # not looked at again
    # Switched off: Send is refused; a provisional result fails at once, not six times.
    off = site.client.put(f"/mcp-targets/{tid}", json=paths_only | {"token": HIDDEN,
                                                                    "enabled": False})  # fmt: skip
    assert off.status_code == 200, off.text
    assert site.client.post(f"/mcp-targets/{tid}/send", json={"job_id": early}).status_code == 409
    on = _target(name="b", mode="on_demand")
    t2 = site.client.post("/mcp-targets", json=on).json()["id"]
    _qa(site, early, provisional=True)
    site.client.post(f"/mcp-targets/{t2}/send", json={"job_id": early})
    sender.tick()
    d = next(d for d in site.client.get(f"/jobs/{early}/deliveries").json()["deliveries"]
             if d["target_id"] == t2)  # fmt: skip
    assert (d["state"], d["attempts"]) == ("failed", 1)
    assert "provisional" in d["error"]


def test_a_send_cut_short_is_taken_up_again(tmp_path: Path) -> None:
    site, sender, fake, now = _site(tmp_path)
    job_id = site.job("dana")
    _finish(site, job_id)
    site.sign_in("dana")
    tid = site.client.post("/mcp-targets", json=_target(mode="on_demand")).json()["id"]
    [d] = site.client.post(f"/mcp-targets/{tid}/send", json={"job_id": job_id}).json()["deliveries"]
    stuck = sender.store.delivery(d["id"])
    assert stuck is not None
    # The sender stopped mid-way: its claim lapses, and the delivery is due again.
    assert sender.store.claim(replace(stuck, state="sending", attempts=1,
                                      next_at=now[0] + 2 * CALL_TIMEOUT_S), 0)  # fmt: skip
    assert sender.tick() == 0
    assert not sender.store.claim(replace(stuck, state="sending", attempts=1), 0)  # one sender
    now[0] += 3 * CALL_TIMEOUT_S
    assert sender.tick() == 1
    assert sender.store.delivery(d["id"]).state == "sent"  # type: ignore[union-attr]
    assert len(fake.calls) == 1


def test_a_link_out_of_the_jobs_folder_is_not_followed(tmp_path: Path) -> None:
    site, sender, fake, _ = _site(tmp_path)
    mine, theirs = site.job("dana"), site.job("noa")
    _finish(site, mine)
    link = site.root / "out" / mine / "raw" / "link.RPB"
    link.symlink_to(site.root / "out" / theirs / "raw" / "raw.RPB")
    qa = _qa(site, mine)
    _qa(site, mine, rpc_out={**qa["rpc_out"], "rpb": {"path": f"in:out/{mine}/raw/link.RPB"}})
    site.sign_in("dana")
    tid = site.client.post("/mcp-targets", json=_target(mode="on_demand")).json()["id"]
    site.client.post(f"/mcp-targets/{tid}/send", json={"job_id": mine})
    sender.tick()
    [d] = site.client.get(f"/jobs/{mine}/deliveries").json()["deliveries"]
    assert (d["state"], d["error"]) == (
        "failed",
        f"in:out/{mine}/raw/link.RPB is not in the job's folder",
    )
    assert fake.calls == []
