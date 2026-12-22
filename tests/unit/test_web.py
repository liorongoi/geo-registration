"""The web app served by the coordinator (georeg.coordinator.web) and its live job list."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from georeg.coordinator import api, browse, web
from georeg.jobs import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots


def _client(app: FastAPI) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8000")


@pytest.fixture
def built(tmp_path: Path) -> Path:
    (tmp_path / "index.html").write_text("<!doctype html><title>georeg</title>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    return tmp_path


def test_the_home_page_leads_to_the_app() -> None:
    r = _client(api.create_app(MemoryOrchestrator())).get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/app/"


def test_the_built_app_is_served_with_a_strict_policy(built: Path) -> None:
    app = FastAPI()
    web.mount_web(app, built)
    client = _client(app)
    page = client.get("/app/")
    assert page.status_code == 200
    assert "<title>georeg</title>" in page.text
    script = client.get("/app/assets/app.js")
    assert script.status_code == 200
    for r in (page, script):
        csp = r.headers["content-security-policy"]
        assert "default-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        # nothing from the internet but the basemaps' tiles, as images
        assert "connect-src 'self';" in csp
        assert "script-src 'self';" in csp
        assert "https://tile.openstreetmap.org" in csp
        assert r.headers["x-content-type-options"] == "nosniff"
    assert client.get("/app/../pyproject.toml").status_code == 404


def test_without_basemaps_nothing_comes_from_the_internet(built: Path) -> None:
    app = FastAPI()
    web.mount_web(app, built, basemaps=False)
    client = _client(app)
    page = client.get("/app/")
    assert "http" not in page.headers["content-security-policy"]
    assert page.headers["referrer-policy"] == "no-referrer"
    assert client.get("/web-config").json() == {"basemaps": [], "marking": None}


def test_the_basemaps_are_offered_with_their_attribution() -> None:
    config = _client(api.create_app(MemoryOrchestrator())).get("/web-config").json()
    assert [b["id"] for b in config["basemaps"]] == ["satellite", "streets"]
    assert all(b["url"].startswith("https://") and b["attribution"] for b in config["basemaps"])


def test_an_unbuilt_app_says_how_to_build_it(tmp_path: Path) -> None:
    app = FastAPI()
    web.mount_web(app, tmp_path)
    r = _client(app).get("/app/")
    assert r.status_code == 503
    assert "npm run build" in r.text
    assert "content-security-policy" in r.headers


def _events(text: str) -> list[tuple[str, object]]:
    out = []
    for block in text.split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            out.append((fields["event"], json.loads(fields["data"])))
    return out


@pytest.fixture
def quick_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "STREAM_POLL_S", 0.01)
    monkeypatch.setattr(api, "STREAM_S", 0.2)
    monkeypatch.setattr(api, "STREAM_KEEPALIVE_S", 0.05)


@pytest.mark.usefixtures("quick_stream")
def test_the_job_list_is_pushed_as_events() -> None:
    queue = MemoryOrchestrator()
    client = _client(api.create_app(queue))
    jid = client.post("/jobs", json={"owner": "lior", "images": [
        {"name": "a", "stages": [{"kind": "k", "resource": "cpu"}]}]}).json()["job_id"]  # fmt: skip
    r = client.get("/jobs/stream")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-store"
    assert r.text.startswith("retry: 2000\n\n")
    assert ": still here" in r.text  # a quiet stream keeps its connection
    events = _events(r.text)
    assert len(events) == 1  # sent once: nothing changed after
    name, jobs = events[0]
    assert name == "jobs"
    assert isinstance(jobs, list)
    assert [j["job_id"] for j in jobs] == [jid]
    assert jobs == client.get("/jobs").json()


class _Broken(MemoryOrchestrator):
    def jobs(self) -> list[object]:  # type: ignore[override]
        raise ConnectionError("the database at 10.0.0.1 refused")


@pytest.mark.usefixtures("quick_stream")
def test_a_queue_that_cannot_be_read_is_reported_without_its_details() -> None:
    r = _client(api.create_app(_Broken())).get("/jobs/stream")
    [(name, body)] = _events(r.text)
    assert name == "unavailable"
    assert body == {"detail": "the queue cannot be read: ConnectionError"}


@pytest.mark.usefixtures("quick_stream")
def test_the_feed_reads_the_queue_only_while_someone_listens() -> None:
    queue = MemoryOrchestrator()
    reads = 0
    jobs = queue.jobs

    def counted() -> list[object]:
        nonlocal reads
        reads += 1
        return jobs()  # type: ignore[return-value]

    queue.jobs = counted  # type: ignore[method-assign]
    with _client(api.create_app(queue)) as client:
        client.get("/jobs/stream")
        client.get("/jobs/stream")  # a second screen after the first: the feed starts again
        after = reads
        assert after >= 2
        client.get("/health")
        time.sleep(0.1)
        assert reads <= after + 1  # at most the read in flight when the last one left


# ---------------------------------------------------------------- the folder browser


@pytest.fixture
def shared(tmp_path: Path) -> Path:
    root = tmp_path / "share"
    (root / "m1" / "deep").mkdir(parents=True)
    for name in ("b.TIF", "a.tif", "a_RPC.TXT", "n32.dt1", "gcps.csv", ".hidden", "notes.txt"):
        (root / "m1" / name).write_bytes(b"x" * 3)
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.tif").write_bytes(b"x")
    return root


def _browse(shared: Path) -> TestClient:
    roots = StorageRoots({"inputs": shared})
    return _client(api.create_app(MemoryOrchestrator(), roots))


def test_the_storage_roots_are_listed(shared: Path) -> None:
    assert _browse(shared).get("/storage").json() == {"roots": ["inputs"], "folders": None}


def test_a_folder_lists_its_folders_and_files_by_stored_path(shared: Path) -> None:
    client = _browse(shared)
    top = client.get("/storage/inputs").json()
    assert top["path"] == ""
    assert top["folders"] == [{"name": "m1", "path": "inputs:m1", "size": 0}]
    m1 = client.get("/storage/inputs", params={"path": "m1"}).json()
    assert [f["name"] for f in m1["folders"]] == ["deep"]
    assert [f["name"] for f in m1["files"]] == [
        "a.tif", "a_RPC.TXT", "b.TIF", "gcps.csv", "n32.dt1", "notes.txt"]  # fmt: skip
    assert m1["files"][0] == {"name": "a.tif", "path": "inputs:m1/a.tif", "size": 3}
    assert m1["kinds"] == {"a.tif": "raw", "a_RPC.TXT": "rpc", "b.TIF": "image",
                           "gcps.csv": "gcp", "n32.dt1": "dem", "notes.txt": "other"}  # fmt: skip
    assert m1["cut"] is False
    assert str(shared) not in json.dumps(m1)  # stored paths only, never this machine's


@pytest.mark.parametrize(
    ("root", "path", "code"),
    [("inputs", "../outside", 422), ("inputs", "/etc", 422), ("nope", "", 422),
     ("inputs", "missing", 404), ("inputs", "m1/a.tif", 404)],
)  # fmt: skip
def test_a_folder_outside_its_root_or_missing_is_refused(
    shared: Path, root: str, path: str, code: int
) -> None:
    r = _browse(shared).get(f"/storage/{root}", params={"path": path})
    assert r.status_code == code
    assert str(shared) not in r.text


def test_a_link_out_of_its_root_is_not_offered(shared: Path) -> None:
    try:
        (shared / "m1" / "escape").symlink_to(shared.parent / "outside")
        (shared / "m1" / "inside").symlink_to(shared / "m1" / "deep")
    except OSError:
        pytest.skip("this machine cannot make links")
    m1 = _browse(shared).get("/storage/inputs", params={"path": "m1"}).json()
    assert [f["name"] for f in m1["folders"]] == ["deep", "inside"]
    r = _browse(shared).get("/storage/inputs", params={"path": "m1/escape"})
    assert r.status_code == 404


def test_a_link_loop_or_a_backslash_name_is_left_out(shared: Path) -> None:
    try:
        (shared / "m1" / "loop").symlink_to(shared / "m1" / "loop")
    except OSError:
        pytest.skip("this machine cannot make links")
    names = ["a\\b.tif"] if os.sep == "/" else []
    for name in names:
        (shared / "m1" / name).write_bytes(b"x")
    m1 = _browse(shared).get("/storage/inputs", params={"path": "m1"})
    assert m1.status_code == 200
    listed = [f["name"] for f in (*m1.json()["folders"], *m1.json()["files"])]
    assert "loop" not in listed
    assert not set(names) & set(listed)


def test_a_big_folder_is_cut(shared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(browse, "MAX_ENTRIES", 2)
    m1 = _browse(shared).get("/storage/inputs", params={"path": "m1"}).json()
    assert len(m1["folders"]) + len(m1["files"]) == 2
    assert m1["cut"] is True


def test_a_big_folder_keeps_its_first_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lior (14 Dec 2026): sorted by name before the cut, so the same entries show."""
    big = tmp_path / "big"
    big.mkdir()
    for name in ("d.tif", "B.tif", "a.tif", "c.tif"):
        (big / name).write_bytes(b"x")
    (big / "zz").mkdir()
    monkeypatch.setattr(browse, "MAX_ENTRIES", 3)
    found = _browse(tmp_path).get("/storage/inputs", params={"path": "big"}).json()
    assert [f["name"] for f in found["folders"]] == ["zz"]
    assert [f["name"] for f in found["files"]] == ["a.tif", "B.tif"]
    assert found["cut"] is True


def test_missing_web_app_files_are_not_audited_as_refusals() -> None:
    from georeg.audit import MemoryAuditLog  # noqa: PLC0415

    log = MemoryAuditLog()
    client = _client(api.create_app(MemoryOrchestrator(), audit=log))
    client.get("/app/assets/old-chunk.js")
    client.get("/jobs/nope")
    assert [e.action for e in log.entries(10, None, None)] == ["request.refused"]


def test_aois_are_saved_listed_and_removed_through_the_api() -> None:
    from georeg.audit import MemoryAuditLog  # noqa: PLC0415

    log = MemoryAuditLog()
    client = _client(api.create_app(MemoryOrchestrator(), audit=log))
    square = [[35.2, 31.7], [35.3, 31.7], [35.3, 31.8], [35.2, 31.8], [35.2, 31.7]]
    r = client.post("/aois", json={"aoi": {"name": "old town", "polygons": [[square]]},
                                   "by": "lior"})  # fmt: skip
    assert r.status_code == 201
    aoi_id = r.json()["id"]
    [kept] = client.get("/aois").json()
    assert kept["id"] == aoi_id
    assert kept["name"] == "old town"
    assert kept["box"] == [35.2, 31.7, 35.3, 31.8]
    assert kept["created_by"] == "lior"
    bad = {"aoi": {"name": "x", "polygons": [[square[:-1]]]}}
    assert client.post("/aois", json=bad).status_code == 422
    assert client.delete(f"/aois/{aoi_id}").status_code == 204
    assert client.delete(f"/aois/{aoi_id}").status_code == 404
    assert client.get("/aois").json() == []
    actions = [e.action for e in log.entries(10, None, None)]
    assert "aoi.add" in actions
    assert "aoi.remove" in actions


@pytest.mark.parametrize(
    ("names", "raw"),
    [
        (["s.NTF", "o.tif"], {"s.NTF"}),  # NITF carries its RPC
        (["s.TIF", "s.RPB", "o.tif"], {"s.TIF"}),  # a sidecar of its own name
        (["s.tif", "s_rpc.txt", "o.tif"], {"s.tif"}),
        (["IMG_R1C1.JP2", "RPC_PHR1A.XML"], {"IMG_R1C1.JP2"}),  # a DIMAP folder
        (["o.tif", "o2.tif"], set()),  # orthophotos
    ],
)
def test_raw_images_are_told_from_georeferenced_ones(names: list[str], raw: set[str]) -> None:
    kinds = browse._kinds(names)
    assert {n for n, k in kinds.items() if k == "raw"} == raw
