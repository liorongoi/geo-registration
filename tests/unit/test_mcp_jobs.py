"""The MCP server's job tools (georeg.coordinator.mcp_jobs): an agent browses folders and
images, queues a mission as its token's user, follows and stops it, and fetches its
results; never another user's."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from tests.unit.test_mcp import Site, _answer, run


@pytest.fixture
def site(tmp_path: Path) -> Site:
    return Site(tmp_path)


def _mission() -> dict[str, Any]:
    return {"images": [{"path": "in:raw.tif"}], "ortho": "in:height/glo30/dem.tif",
            "dem": ["in:height/glo30/dem.tif"], "output": "in:out", "vendor_ce90_m": 5}  # fmt: skip


def test_an_agent_submits_follows_and_stops_a_job(site: Site) -> None:
    token = site.token("dana")

    async def work(c: Client) -> tuple[Any, ...]:
        tools = {t.name for t in (await c.list_tools()).tools}
        sent = _answer(await c.call_tool("submit_job", {"mission": {**_mission(), "owner": "noa"}}))
        job_id = sent["job_id"]
        status = _answer(await c.call_tool("job_status", {"job_id": job_id.upper()}))
        jobs = _answer(await c.call_tool("list_jobs", {}))
        stopped = _answer(await c.call_tool("cancel_job", {"job_id": job_id}))
        bad = await c.call_tool("submit_job", {"mission": {"images": [], "output": 3}})
        return tools, job_id, status, jobs, stopped, bad

    tools, job_id, status, jobs, stopped, bad = run(site, token, work)
    expected = {
        "submit_job",
        "job_status",
        "list_jobs",
        "cancel_job",
        "job_results",
        "fetch_result",
        "list_folder_contents",
        "image_info",
        "list_connectors",
    }
    assert expected <= tools
    assert site.orchestrator.status(job_id).owner == "dana"  # the token's user, always
    assert status["job_id"] == job_id
    assert [i["name"] for i in status["images"]] == ["raw"]
    assert [j["job_id"] for j in jobs["jobs"]] == [job_id]
    assert "events" not in jobs["jobs"][0]
    assert stopped["state"] != status["state"]
    assert bad.is_error
    assert "the mission does not fit" in bad.content[0].text
    actions = {e.action for e in site.log.entries(100, None, None) if e.actor == "dana"}
    assert {"mcp.submit_job", "mcp.cancel_job"} <= actions


def test_results_are_listed_and_fetched(site: Site) -> None:
    job_id = site.job("dana")
    folder = site.root / "out" / job_id / "raw"
    (folder / "raw_report.pdf").write_bytes(b"%PDF-1.4 test")
    (folder / "raw.tif").write_bytes(b"pixels")
    token = site.token("dana")

    async def work(c: Client) -> tuple[Any, ...]:
        results = _answer(await c.call_tool("job_results", {"job_id": job_id}))
        files = results["images"][0]["files"]
        rpb = await c.call_tool("fetch_result", {"path": files["rpc_rpb"]})
        pdf = await c.call_tool("fetch_result", {"path": files["report"]})
        tif = await c.call_tool("fetch_result", {"path": f"in:out/{job_id}/raw/raw.tif"})
        return results, rpb, pdf, tif

    results, rpb, pdf, tif = run(site, token, work)
    unit = results["images"][0]
    assert (unit["unit"], unit["results"], unit["grade"]) == ("raw", True, "B")
    assert unit["files"]["qa"] == f"in:out/{job_id}/raw/raw_qa.json"
    assert unit["files"]["report"] == f"in:out/{job_id}/raw/raw_report.pdf"
    assert not rpb.is_error
    assert "lineOffset" in rpb.content[0].resource.text
    assert base64.b64decode(pdf.content[0].resource.blob) == b"%PDF-1.4 test"
    assert pdf.content[0].resource.mime_type == "application/pdf"
    assert tif.is_error
    assert "not a result file" in tif.content[0].text


def test_another_users_jobs_and_files_are_refused(site: Site) -> None:
    job_id = site.job("dana")
    noa, root = site.token("noa"), site.token("root")
    stored = f"in:out/{job_id}/raw/raw.RPB"

    async def work(c: Client) -> list[Any]:
        return [
            await c.call_tool("job_status", {"job_id": job_id}),
            await c.call_tool("cancel_job", {"job_id": job_id}),
            await c.call_tool("job_results", {"job_id": job_id}),
            await c.call_tool("fetch_result", {"path": stored}),
            _answer(await c.call_tool("list_jobs", {})),
            _answer(await c.call_tool("image_info", {"paths": [stored]})),
            await c.call_tool("list_folder_contents", {"path": f"in:out/{job_id}"}),
        ]

    for token in (noa, root):  # an administrator's agent too: never admin rights
        status, cancel, results, fetch, jobs, info, folder = run(site, token, work)
        for refused, words in ((status, "no job"), (cancel, "no job"), (results, "no job"),
                               (fetch, "no file"), (folder, "no file")):  # fmt: skip
            assert refused.is_error
            assert words in refused.content[0].text
        assert jobs == {"jobs": []}
        assert info["images"][0]["error"] == f"no file {stored}"
    assert str(site.orchestrator.status(job_id).state) != "stopped"


def test_folders_images_and_connectors(site: Site) -> None:
    token = site.token("dana")

    async def work(c: Client) -> tuple[Any, ...]:
        roots = _answer(await c.call_tool("list_folder_contents", {}))
        top = _answer(await c.call_tool("list_folder_contents", {"path": "in:"}))
        info = _answer(await c.call_tool("image_info", {"paths": ["in:raw.tif", "in:nope.tif"]}))
        links = _answer(await c.call_tool("list_connectors", {}))
        return roots, top, info, links

    roots, top, info, links = run(site, token, work)
    assert roots == {"roots": ["in"]}
    assert "raw.tif" in str(top)
    raw, nope = info["images"]
    assert (raw["lines"], raw["samples"], raw["rpc"]) == (1000, 1000, True)
    assert raw["footprint"] is not None
    assert "error" in nope
    assert str(site.root) not in str(nope)
    assert links == {"connections": []}
