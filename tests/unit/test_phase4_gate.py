"""The Phase 4 gate, as far as one machine shows it: a delivery dropped in a watch folder
reaches an internal MCP target with no user action, and an outside MCP client finds
image_to_ground and ground_to_image and gets a point back within tolerance
(test_mcp.test_an_outside_client_finds_the_tools_and_a_point_round_trips). The benchmark
on an air-gapped install is run on the benchmark machine."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server import MCPServer
from tests.unit.test_delivery import _serve
from tests.unit.test_mission import _run, _test_layout, share  # noqa: F401 (fixtures)

from georeg.coordinator import api
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.registration import MissionTasks
from georeg.jobs.storage import StorageRoots

PROFILE = {"ortho": "refs:ortho.tif", "dem": ["height:dem.tif"], "output": "outputs:runs",
           "vendor_ce90_m": 10, "route": "cpu", "matcher": "sift"}  # fmt: skip


@pytest.mark.e2e
def test_a_watched_delivery_reaches_an_internal_mcp_target(
    share: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    received: list[dict[str, Any]] = []
    target = MCPServer("archive")

    @target.tool()
    def receive_result(job: str, image: str, grade: str, files: list[dict[str, Any]]) -> str:
        received.append({"job": job, "image": image, "grade": grade, "files": files})
        return "kept"

    server, thread, port = _serve(target)
    try:
        drop = tmp_path / "drop"
        (drop / "in").mkdir(parents=True)
        (tmp_path / "out").mkdir()
        names = ("inputs", "refs", "height")
        roots = StorageRoots({n: share / n for n in names}
                             | {"outputs": tmp_path / "out", "drop": drop})  # fmt: skip
        q = MemoryOrchestrator()
        app = api.create_app(q, roots, mcc_allow=("127.0.0.0/8",))
        client = TestClient(app, base_url="http://127.0.0.1:8000")
        r = client.post("/mcp-targets", json={
            "name": "Archive", "url": f"http://127.0.0.1:{port}/mcp", "tool": "receive_result",
            "arguments": {"job": "{job_id}", "image": "{image}", "grade": "{grade}",
                          "files": "{files}"},
            "results": ["rpc", "qa"], "mode": "automatic"})  # fmt: skip
        assert r.status_code == 201, r.text
        watched = {"name": "Deliveries", "folder": "drop:in", "mode": "automatic",
                   "profile": PROFILE}  # fmt: skip
        r = client.post("/watch-folders", json=watched)
        assert r.status_code == 201, r.text
        shutil.copyfile(roots.resolve("inputs:eo.tif"), drop / "in" / "eo.tif")  # the delivery

        watcher, sender = app.state.watch, app.state.delivery
        [folder] = watcher.store.folders()
        watcher.scan(folder)  # first seen
        [product] = watcher.scan(folder)  # unchanged since: taken
        assert product.state == "submitted", product.reason
        _run(q, MissionTasks(q, roots))
        assert sender.tick() == 1
        [got] = received
        assert (got["job"], got["image"], got["grade"]) == (product.job_id, "drop:in/eo.tif", "A")
        assert {f["name"] for f in got["files"]} >= {"eo.RPB", "eo_qa.json"}
        [d] = client.get(f"/jobs/{product.job_id}/deliveries").json()["deliveries"]
        assert (d["state"], d["target"]) == ("sent", "Archive")
    finally:
        server.should_exit = True
        thread.join(timeout=10)
