"""The coordinator's job API (georeg.coordinator.api) over the in-memory queue."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pg8000.exceptions
import pytest
import uvicorn
from fastapi.testclient import TestClient

from georeg import aoi_library, audit, gcp_library, settings
from georeg import watch as watch_mod
from georeg import workflow as workflow_mod
from georeg.cli import main
from georeg.connectors import library as library_mod
from georeg.connectors.vault import Vault
from georeg.coordinator import api
from georeg.coordinator import delivery as delivery_mod
from georeg.coordinator import tokens as tokens_mod
from georeg.coordinator import worker_tokens as worker_tokens_mod
from georeg.jobs import (
    Ask,
    MemoryOrchestrator,
    Resource,
    TaskContext,
    Worker,
    model,
    postgres,
)
from georeg.jobs import nodes as nodes_mod


def stages(*kinds: str, resource: str = "cpu", tasks: int = 1) -> list[dict[str, Any]]:
    return [{"kind": k, "resource": resource, "tasks": tasks} for k in kinds]


def body(images: int = 2, **kw: Any) -> dict[str, Any]:
    return {"owner": "lior",
            "images": [{"name": f"img{i}", "stages": stages("a", "b", **kw)}
                       for i in range(images)]}  # fmt: skip


@pytest.fixture
def queue() -> MemoryOrchestrator:
    return MemoryOrchestrator(max_admitted=1)


@pytest.fixture
def client(queue: MemoryOrchestrator) -> TestClient:
    return TestClient(api.create_app(queue), base_url="http://127.0.0.1:8000")


def submit(client: TestClient, **kw: Any) -> str:
    r = client.post("/jobs", json=body(**kw))
    assert r.status_code == 201, r.text
    return str(r.json()["job_id"])


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "role": "leader"}


def test_submit_then_read_the_job(client: TestClient) -> None:
    jid = submit(client)
    s = client.get(f"/jobs/{jid}").json()
    assert s["job_id"] == jid
    assert s["owner"] == "lior"
    assert s["state"] == "running"
    assert s["position"] == 0
    assert [i["name"] for i in s["images"]] == ["img0", "img1"]
    assert s["progress"] == 0
    assert s["events"][0] == "submitted by lior with 2 images"


def test_jobs_are_listed_in_submission_order_with_their_places(client: TestClient) -> None:
    ids = [submit(client) for _ in range(3)]
    listed = client.get("/jobs").json()
    assert [j["job_id"] for j in listed] == ids
    assert [j["position"] for j in listed] == [0, 1, 2]
    assert [j["state"] for j in listed] == ["running", "queued", "queued"]


def test_a_job_runs_to_the_end_through_the_api_and_a_worker(
    client: TestClient, queue: MemoryOrchestrator
) -> None:
    jid = submit(client, tasks=3)
    seen: list[str] = []

    def handler(ctx: TaskContext) -> None:
        seen.append(ctx.lease.task_id)

    worker = Worker(queue, "w", Resource.CPU, {"a": handler, "b": handler})
    while worker.run_once():
        pass
    s = client.get(f"/jobs/{jid}").json()
    assert len(seen) == 12
    assert s["state"] == "done"
    assert s["progress"] == 1
    assert {i["state"] for i in s["images"]} == {"succeeded"}


def test_questions_are_listed_and_answered(client: TestClient, queue: MemoryOrchestrator) -> None:
    """FR-ASK-001 to 004: the "needs your input" inbox, per owner, and its answers."""
    jid = submit(client, images=1)
    lease = queue.claim("w", Resource.CPU)
    assert lease is not None
    ask = Ask("bands", "Which bands are red, green and blue?", ("3,2,1", "1,2,3"), "3,2,1",
              '{"bands": 4}')  # fmt: skip
    qid = queue.ask(lease, ask)
    (listed,) = client.get("/questions").json()
    assert listed == {"id": qid, "job_id": jid, "owner": "lior", "image": "img0",
                      "key": "bands", "text": ask.text, "options": ["3,2,1", "1,2,3"],
                      "suggestion": "3,2,1", "evidence": '{"bands": 4}', "free": False,
                      "asked_at": listed["asked_at"], "state": "open", "answer": "",
                      "answered_by": ""}  # fmt: skip
    assert client.get("/questions", params={"owner": "lior"}).json() == [listed]
    assert client.get("/questions", params={"owner": "ana"}).json() == []
    assert client.get("/questions", params={"job_id": jid}).json() == [listed]
    assert client.get(f"/jobs/{jid}").json()["images"][0]["state"] == "needs-input"
    url = f"/jobs/{jid}/questions/{qid}"
    assert client.post(url, json={"answer": "4,3,2"}).status_code == 422  # not an option
    assert client.post(url, json={"answer": "3,2,1", "by": "lior"}).status_code == 204
    assert client.post(url, json={"answer": "3,2,1"}).status_code == 409  # answered
    assert client.post(f"/jobs/{jid}/questions/{'0' * 32}",
                       json={"answer": "3,2,1"}).status_code == 404  # fmt: skip
    assert client.post(f"/jobs/{jid}/questions/x", json={"answer": "3,2,1"}).status_code == 422
    assert client.get("/questions").json() == []
    (done,) = client.get("/questions", params={"include_closed": True}).json()
    assert (done["state"], done["answer"], done["answered_by"]) == ("answered", "3,2,1", "lior")
    assert client.get(f"/jobs/{jid}").json()["images"][0]["state"] == "waiting"


def test_pause_resume_stop_rerun_and_delete(client: TestClient) -> None:
    jid = submit(client)
    assert client.post(f"/jobs/{jid}/pause").status_code == 204
    assert client.get(f"/jobs/{jid}").json()["state"] == "paused"
    assert client.post(f"/jobs/{jid}/resume").status_code == 204
    assert client.post(f"/jobs/{jid}/stop", params={"image": "img1"}).status_code == 204
    assert client.get(f"/jobs/{jid}").json()["images"][1]["state"] == "stopped"
    assert client.post(f"/jobs/{jid}/stop").status_code == 204
    assert client.get(f"/jobs/{jid}").json()["state"] == "stopped"
    assert client.post(f"/jobs/{jid}/rerun").status_code == 204
    assert client.get(f"/jobs/{jid}").json()["state"] == "running"
    assert client.delete(f"/jobs/{jid}").status_code == 204
    assert client.get(f"/jobs/{jid}").status_code == 404


def test_unknown_jobs_and_images_are_404(client: TestClient) -> None:
    assert client.get("/jobs/nope").status_code == 404
    assert client.post("/jobs/nope/pause").status_code == 404
    assert client.delete("/jobs/nope").status_code == 404
    jid = submit(client)
    r = client.post(f"/jobs/{jid}/pause", params={"image": "nope"})
    assert r.status_code == 404
    assert "nope" in r.json()["detail"]


def test_a_request_the_state_does_not_allow_is_409(client: TestClient) -> None:
    jid = submit(client)
    r = client.post(f"/jobs/{jid}/rerun")  # a running job cannot be re-run
    assert r.status_code == 409
    assert r.json()["detail"]


@pytest.mark.parametrize(("action", "params"), [("explode", None), ("rerun", {"image": "img0"})])
def test_unknown_actions_and_a_rerun_of_one_image_are_refused(
    client: TestClient, action: str, params: dict[str, str] | None
) -> None:
    jid = submit(client)
    assert client.post(f"/jobs/{jid}/{action}", params=params).status_code == 422


@pytest.mark.parametrize(
    "bad",
    [
        {"owner": "lior", "images": []},
        {"owner": "", "images": body()["images"]},
        {"owner": "li\nor", "images": body()["images"]},
        {"owner": "lior", "images": [{"name": "x", "stages": []}]},
        {"owner": "lior", "images": [{"name": "x", "stages": stages("a", resource="tpu")}]},
        {"owner": "lior", "images": [{"name": "x", "stages": stages("a", tasks=0)}]},
        {"owner": "lior", "images": [{"name": "x", "stages": stages("a")}] * 2},
        {"owner": "lior", "images": body()["images"], "priority": 1},
    ],
)
def test_bad_submissions_are_refused(client: TestClient, bad: dict[str, Any]) -> None:
    r = client.post("/jobs", json=bad)
    assert r.status_code == 422
    assert client.get("/jobs").json() == []


def test_a_job_may_not_exceed_the_task_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model, "MAX_TASKS", 5)
    r = client.post("/jobs", json=body(images=2, tasks=2))  # 8 tasks
    assert r.status_code == 422
    assert "at most 5 tasks" in r.json()["detail"]


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_local_addresses_are_allowed(host: str) -> None:
    api.check_local(host)


@pytest.mark.parametrize(
    "host",
    ["0.0.0.0", "192.168.1.10", "::", "example.org", "", "127.0.0.2", "[::1]"],  # noqa: S104
)
def test_other_addresses_are_refused(host: str) -> None:
    with pytest.raises(ValueError, match="only on this machine"):
        api.check_local(host)


def test_serve_refuses_a_network_address_before_starting() -> None:
    with pytest.raises(ValueError, match="only on this machine"):
        api.serve(MemoryOrchestrator(), host="0.0.0.0")  # noqa: S104


def test_serve_runs_uvicorn_on_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    api.serve(MemoryOrchestrator(), port=8123)
    assert calls == [{"host": "127.0.0.1", "port": 8123, "log_level": "info",
                      "ssl_certfile": None, "ssl_keyfile": None}]  # fmt: skip
    # With JSON logs the server keeps no log settings of its own (ADR 0017).
    api.serve(MemoryOrchestrator(), port=8123, json_logs=True)
    assert calls[1]["log_config"] is None


def test_the_cli_serves_an_in_memory_queue_on_this_machine(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    served: list[tuple[object, str, int]] = []
    monkeypatch.setattr(
        api,
        "serve",
        lambda q, host, port, *_, **__: served.append((q, host, port)),
    )
    assert main(["serve", "--port", "8124"]) == 0
    assert isinstance(served[0][0], MemoryOrchestrator)
    assert served[0][1:] == ("127.0.0.1", 8124)
    assert "in memory" in capsys.readouterr().err


def test_the_gcp_library_through_the_api(client: TestClient) -> None:
    point = {
        "name": "bm1",
        "lon": 35.21,
        "lat": 31.77,
        "height": 412.5,
        "source": "gnss",
        "accuracy_m": 0.05,
        "source_name": "survey",
        "measured_on": "2026-03-04",
    }
    r = client.post("/gcp-library/jerusalem", json={"points": [point], "by": "lior"})
    assert r.status_code == 201
    [pid] = r.json()["ids"]
    far = point | {"name": "far", "lon": 34.0}
    client.post("/gcp-library/jerusalem", json={"points": [far]})
    assert client.get("/gcp-library").json() == {"jerusalem": 2}
    [got] = client.get("/gcp-library/jerusalem", params={"box": "35,31,36,32"}).json()
    assert got == point | {"id": pid, "description": "", "added_by": "lior",
                           "added_at": got["added_at"]}  # fmt: skip
    assert client.delete(f"/gcp-library/jerusalem/{pid}").status_code == 204
    assert client.delete(f"/gcp-library/jerusalem/{pid}").status_code == 404
    assert len(client.get("/gcp-library/jerusalem").json()) == 1


@pytest.mark.parametrize(
    ("method", "url", "payload", "code"),
    [
        ("get", "/gcp-library/a?box=1,2,3", None, 422),
        ("get", "/gcp-library/a?box=3,0,1,1", None, 422),  # west past east
        ("get", "/gcp-library/a?box=0,0,nan,1", None, 422),
        ("get", "/gcp-library/a%20", None, 422),  # "a " would be another area than "a"
        ("get", "/gcp-library/..%2Fx", None, 405),  # no such route (only the DELETE one)
        ("delete", "/gcp-library/a/not-an-id", None, 422),
        ("post", "/gcp-library/a", {"points": []}, 422),
        ("post", "/gcp-library/a", {"points": [{"name": "p", "lon": 200, "lat": 0,
                                                "source": "gnss", "accuracy_m": 1}]}, 422),
        ("post", "/gcp-library/a", {"points": [{"name": "p", "lon": 0, "lat": 0,
                                                "source": "lidar", "accuracy_m": 1}]}, 422),
    ],
)  # fmt: skip
def test_bad_gcp_library_requests_are_refused(
    client: TestClient, method: str, url: str, payload: dict[str, Any] | None, code: int
) -> None:
    r = getattr(client, method)(url, **({"json": payload} if payload is not None else {}))
    assert r.status_code == code


def test_a_full_area_is_refused(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gcp_library, "MAX_PER_AREA", 1)
    point = {"name": "p", "lon": 0, "lat": 0, "source": "gnss", "accuracy_m": 1}
    assert client.post("/gcp-library/a", json={"points": [point]}).status_code == 201
    r = client.post("/gcp-library/a", json={"points": [point]})
    assert r.status_code == 422
    assert "at most 1 points" in r.json()["detail"]


def test_the_cli_refuses_a_network_address(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["serve", "--host", "0.0.0.0", "--dsn", "u@h:1/d"]) == 1  # noqa: S104
    assert "only on this machine" in capsys.readouterr().err


def test_the_cli_serves_the_postgres_queue(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    made: list[str] = []

    class Fake:
        def __init__(self, connect: object, *, schema: str) -> None:
            made.append(schema)

    class FakeSettings:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"settings in {schema}")

    class FakeLibrary:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"GCP library in {schema}")

    monkeypatch.setattr(postgres, "PostgresOrchestrator", Fake)
    monkeypatch.setattr(settings, "PostgresSettings", FakeSettings)

    class FakeAudit:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"audit log in {schema}")

        def close(self) -> None:
            made.append("audit log closed")

    class FakeAois:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"AOI library in {schema}")

    monkeypatch.setattr(gcp_library, "PostgresGcpLibrary", FakeLibrary)
    monkeypatch.setattr(aoi_library, "PostgresAoiLibrary", FakeAois)
    monkeypatch.setattr(audit, "PostgresAuditLog", FakeAudit)

    class FakeConnections:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"connections in {schema}")

    monkeypatch.setattr(library_mod, "PostgresConnectionStore", FakeConnections)

    class FakeWatch:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"watch folders in {schema}")

    monkeypatch.setattr(watch_mod, "PostgresWatchStore", FakeWatch)

    class FakeWorkflows:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"workflows in {schema}")

    monkeypatch.setattr(workflow_mod, "PostgresWorkflowStore", FakeWorkflows)

    class FakeTokens:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"MCP tokens in {schema}")

    monkeypatch.setattr(tokens_mod, "PostgresTokenStore", FakeTokens)

    class FakeWorkerTokens:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"worker tokens in {schema}")

    monkeypatch.setattr(worker_tokens_mod, "PostgresWorkerTokenStore", FakeWorkerTokens)

    class FakeNodes:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"worker machines in {schema}")

    monkeypatch.setattr(nodes_mod, "PostgresNodeStore", FakeNodes)

    class FakeDeliveries:
        def __init__(self, connect: object, schema: str) -> None:
            made.append(f"MCP targets in {schema}")

    monkeypatch.setattr(delivery_mod, "PostgresDeliveryStore", FakeDeliveries)
    served: list[object] = []
    monkeypatch.setattr(
        api,
        "serve",
        lambda *_, connections, **__: served.append(connections),
    )
    monkeypatch.setenv("PGPASSWORD", "x")
    assert main(["serve", "--dsn", "u@h:1/d", "--schema", "s1"]) == 0
    assert made == [
        "s1",
        "settings in s1",
        "GCP library in s1",
        "AOI library in s1",
        "audit log in s1",
        "watch folders in s1",
        "workflows in s1",
        "MCP tokens in s1",
        "worker tokens in s1",
        "worker machines in s1",
        "audit log closed",
    ]  # with the queue
    assert served == [None]  # no key file: connections in memory
    key = tmp_path / "keys" / "georeg.key"
    assert main(["serve", "--dsn", "u@h:1/d", "--schema", "s1", "--secret-key-file", str(key)]) == 0
    assert "connections in s1" in made
    assert "MCP targets in s1" in made  # their tokens sealed with the same key
    store, vault = served[-1]
    assert isinstance(store, FakeConnections)
    assert isinstance(vault, Vault)
    assert len(key.read_text().strip()) == 64

    def unreachable(connect: object, schema: str) -> None:
        raise pg8000.exceptions.InterfaceError("communication error")

    monkeypatch.setattr(settings, "PostgresSettings", unreachable)
    assert main(["serve", "--dsn", "u@h:1/d"]) == 1  # a clean error, not a traceback


@pytest.mark.parametrize(
    "headers",
    [{"host": "attacker.example"}, {"host": "192.168.1.10:8000"}],
)
def test_requests_for_another_host_are_refused(client: TestClient, headers: dict[str, str]) -> None:
    """DNS rebinding: a page whose name now points at 127.0.0.1 still sends its own name."""
    assert client.get("/jobs", headers=headers).status_code == 400
    assert client.post("/jobs", json=body(), headers=headers).status_code == 400


def test_cross_site_requests_are_refused(client: TestClient) -> None:
    jid = submit(client)
    r = client.post(f"/jobs/{jid}/stop", headers={"origin": "https://attacker.example"})
    assert r.status_code == 403
    assert client.get(f"/jobs/{jid}").json()["state"] == "running"


@pytest.mark.parametrize("origin", ["http://localhost:3000", "http://127.0.0.1:8000"])
def test_local_pages_may_call_the_api(client: TestClient, origin: str) -> None:
    jid = submit(client)
    assert client.post(f"/jobs/{jid}/pause", headers={"origin": origin}).status_code == 204


def test_the_cli_reports_a_queue_it_cannot_open(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*args: object, **kw: object) -> None:
        raise pg8000.exceptions.InterfaceError("password authentication failed")

    monkeypatch.setattr(postgres, "PostgresOrchestrator", refuse)
    assert main(["serve", "--dsn", "u@h:1/d"]) == 1
    assert "cannot open the queue at u@h:1/d" in capsys.readouterr().err


def test_the_model_bounds_every_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """The limits are the model's, so callers other than the API are bounded too."""
    monkeypatch.setattr(model, "MAX_STAGES", 1)
    monkeypatch.setattr(model, "MAX_IMAGES", 1)
    one = model.StageSpec("a", Resource.CPU)
    with pytest.raises(ValueError, match="at most 1 stages"):
        model.ImageSpec("x", (one, one))
    image = model.ImageSpec("x", (one,))
    with pytest.raises(ValueError, match="at most 1 images"):
        model.JobSpec("lior", (image, model.ImageSpec("y", (one,))))
