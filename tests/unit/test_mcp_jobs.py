"""The MCP server's job tools (georeg.coordinator.mcp_jobs): an agent browses folders and
images, queues a mission as its token's user, follows and stops it, and fetches its
results; never another user's."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from mcp import Client
from tests.unit.test_mcp import Site, _answer, run

from georeg.jobs.mission import Mission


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
        again = _answer(await c.call_tool("cancel_job", {"job_id": job_id}))  # changes nothing
        assert again["state"] == stopped["state"]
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
    entries = [e for e in site.log.entries(100, None, None) if e.actor == "dana"]
    assert {"mcp.submit_job", "mcp.cancel_job"} <= {e.action for e in entries}
    submitted = sorted(e.subject["paths"] for e in entries if e.action == "mcp.submit_job")
    assert submitted == [[], ["in:raw.tif"]]


def test_an_agent_is_told_what_a_mission_holds(site: Site) -> None:
    token = site.token("dana")

    async def work(c: Client) -> Any:
        return next(t for t in (await c.list_tools()).tools if t.name == "submit_job")

    schema = run(site, token, work).input_schema
    Draft202012Validator.check_schema(schema)
    check = Draft202012Validator(schema)
    assert check.is_valid({"mission": _mission()})
    assert check.is_valid({"mission": _mission() | {"target_ce90_m": 5, "adjustment": "image"}})
    for wrong in ({"target_ce90_m": 0}, {"route": "fast"}, {"images": []}, {"orto": "in:a.tif"}):
        assert not check.is_valid({"mission": _mission() | wrong}), wrong
    assert not check.is_valid({"mission": {k: v for k, v in _mission().items() if k != "ortho"}})

    fields = schema["properties"]["mission"]["properties"]
    # Every field of a mission but those the coordinator sets, each explained.
    assert set(fields) == set(Mission.model_fields) - {"owner", "marking", "match_batches"}
    assert all(f["description"] for f in fields.values())
    assert schema["required"] == ["mission"]


def test_a_mission_sent_again_with_its_key_is_one_job(site: Site) -> None:
    dana, noa = site.token("dana"), site.token("noa")
    key = "agent-key-0123456789"

    async def work(c: Client) -> list[Any]:
        async def send(**over: Any) -> Any:
            return await c.call_tool("submit_job", {"mission": _mission(), **over})

        return [
            await send(request_key=key),
            await send(request_key=key),  # the first answer was lost
            await send(request_key=key + "-2"),
            await send(request_key=key, mission=_mission() | {"target_ce90_m": 5}),
            await send(),
            await send(),
            await send(request_key="short"),
        ]

    *sent, short = run(site, dana, work)
    first, again, *others = [_answer(r)["job_id"] for r in sent]
    assert first == again
    assert len({first, *others}) == 5  # another key, another mission, and no key: new jobs
    assert short.is_error
    assert len(site.orchestrator.jobs()) == 5

    async def same_key(c: Client) -> Any:
        return await c.call_tool("submit_job", {"mission": _mission(), "request_key": key})

    other = run(site, noa, same_key)  # another user's key finds no job of dana's
    assert other.is_error or _answer(other)["job_id"] not in {first, *others}


def test_results_are_listed_and_fetched(site: Site) -> None:
    job_id = site.job("dana")
    folder = site.root / "out" / job_id / "raw"
    qa = json.loads((folder / "raw_qa.json").read_text(encoding="utf-8"))
    qa |= {"image": "raw", "grade": "B", "ce90_m": 2.5,
           "job": {**qa["job"], "image": "in:raw.tif", "ortho": "in:height/glo30/dem.tif",
                   "dem": ["in:height/glo30/dem.tif"], "geoid": None, "area": None}}  # fmt: skip
    (folder / "raw_qa.json").write_text(json.dumps(qa), encoding="utf-8")
    (folder / "raw.tif").write_bytes(b"pixels")
    (folder / "raw.RPC").write_bytes(b"LINE_OFF: 1\n")  # as written, on Windows too
    (site.root / "elsewhere.json").write_text("{}", encoding="utf-8")
    (site.root / "link.json").symlink_to(folder / "raw_qa.json")
    (site.root / "out" / "tif.json").symlink_to(folder / "raw.tif")
    token = site.token("dana")

    async def work(c: Client) -> tuple[Any, ...]:
        results = _answer(await c.call_tool("job_results", {"job_id": job_id}))
        files = results["images"][0]["files"]
        rpb = await c.call_tool("fetch_result", {"path": files["rpc_rpb"]})
        native = await c.call_tool("fetch_result", {"path": f"in:out/{job_id}/raw/raw.RPC"})
        pdf = await c.call_tool("job_report", {"job_id": job_id, "unit": "raw"})
        tif = await c.call_tool("fetch_result", {"path": f"in:out/{job_id}/raw/raw.tif"})
        linked = await c.call_tool("fetch_result", {"path": "in:out/tif.json"})
        return results, rpb, native, pdf, tif, linked

    results, rpb, native, pdf, tif, linked = run(site, token, work)
    unit = results["images"][0]
    assert (unit["unit"], unit["results"], unit["grade"]) == ("raw", True, "B")
    assert unit["files"]["qa"] == f"in:out/{job_id}/raw/raw_qa.json"
    assert unit["report"] is True
    assert not rpb.is_error
    assert "lineOffset" in rpb.content[0].resource.text
    assert native.content[0].resource.text == "LINE_OFF: 1\n"
    assert not pdf.is_error, pdf.content
    assert base64.b64decode(pdf.content[0].resource.blob).startswith(b"%PDF")
    assert pdf.content[0].resource.mime_type == "application/pdf"
    for refused in (tif, linked):  # pixels, also through a link with a result's name
        assert refused.is_error
        assert "not a result file" in refused.content[0].text


def test_another_users_jobs_and_files_are_refused(site: Site) -> None:
    job_id = site.job("dana")
    noa, root = site.token("noa"), site.token("root")
    stored = f"in:out/{job_id}/raw/raw.RPB"
    (site.root / "out" / "dana.RPB").symlink_to(site.root / "out" / job_id / "raw" / "raw.RPB")
    (site.root / "out" / "away.json").symlink_to("/etc/hostname")

    async def work(c: Client) -> list[Any]:
        return [
            await c.call_tool("job_status", {"job_id": job_id}),
            await c.call_tool("cancel_job", {"job_id": job_id}),
            await c.call_tool("job_results", {"job_id": job_id}),
            await c.call_tool("fetch_result", {"path": stored}),
            _answer(await c.call_tool("list_jobs", {})),
            _answer(await c.call_tool("image_info", {"paths": [stored]})),
            await c.call_tool("list_folder_contents", {"path": f"in:out/{job_id}"}),
            await c.call_tool("fetch_result", {"path": "in:out/dana.RPB"}),
            await c.call_tool("fetch_result", {"path": "in:out/away.json"}),
            await c.call_tool("job_report", {"job_id": job_id, "unit": "raw"}),
        ]

    for token in (noa, root):  # an administrator's agent too: never admin rights
        status, cancel, results, fetch, jobs, info, folder, link, away, report = run(
            site, token, work
        )
        for refused, words in ((status, "no job"), (cancel, "no job"), (results, "no job"),
                               (fetch, "no file"), (folder, "no file"), (link, "no file"),
                               (away, "no file"), (report, "no job")):  # fmt: skip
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
