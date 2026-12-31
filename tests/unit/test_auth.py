"""Sign-in (georeg.coordinator.auth, .ldap and the API's Access): sessions, the local
administrator, and what a signed-in user may see and do (NFR-SEC-001/002)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from georeg.coordinator import api
from georeg.coordinator.auth import (
    COOKIE,
    FAILED_WINDOW_S,
    IDLE_S,
    LOCAL_ADMIN,
    MAX_FAILED,
    MAX_S,
    LocalAdmin,
    Sessions,
    SignIn,
    Throttle,
    User,
    set_admin_password,
)
from georeg.coordinator.ldap import LdapDirectory, LdapSettings
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.model import Ask, Resource
from georeg.jobs.storage import StorageRoots

ADMIN_PASSWORD = "correct horse battery"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Directory:
    """A stand-in for AD: dana and noa are users, root is an administrator."""

    PASSWORDS: ClassVar[dict[str, str]] = {"dana": "dana-pw", "noa": "noa-pw", "root": "root-pw"}

    def authenticate(self, name: str, password: str) -> User | None:
        if self.PASSWORDS.get(name) != password:
            return None
        return User(name, name.title(), admin=name == "root")


def test_sessions_end_when_idle_or_too_old() -> None:
    clock = Clock()
    sessions = Sessions(clock)
    token = sessions.open(User("dana", "Dana"))
    assert sessions.user(token) == User("dana", "Dana")
    clock.now += IDLE_S - 1
    assert sessions.user(token) is not None  # used: idle time starts again
    clock.now += IDLE_S + 1
    assert sessions.user(token) is None
    token = sessions.open(User("dana", "Dana"))
    for _ in range(MAX_S // (IDLE_S // 2) + 1):
        clock.now += IDLE_S // 2
        sessions.user(token)
    assert sessions.user(token) is None  # never idle, but over the longest a session lasts
    assert sessions.user("made-up") is None
    assert sessions.user(None) is None
    other = sessions.open(User("noa", "Noa"))
    sessions.close(other)
    assert sessions.user(other) is None


def test_the_local_administrator(tmp_path: Path) -> None:
    path = tmp_path / "admin.hash"
    assert LocalAdmin(path).authenticate(LOCAL_ADMIN, ADMIN_PASSWORD) is None  # no file yet
    with pytest.raises(ValueError, match="12"):
        set_admin_password(path, "short")
    set_admin_password(path, ADMIN_PASSWORD)
    if os.name == "posix":  # Windows has no such mode bits: its folder's ACL rules
        assert path.stat().st_mode & 0o077 == 0  # this account's only
    assert ADMIN_PASSWORD not in path.read_text()
    admin = LocalAdmin(path)
    assert admin.authenticate(LOCAL_ADMIN, ADMIN_PASSWORD) == User(
        LOCAL_ADMIN, "Local administrator", admin=True
    )
    assert admin.authenticate(LOCAL_ADMIN, ADMIN_PASSWORD + "x") is None
    assert admin.authenticate("dana", ADMIN_PASSWORD) is None
    # The local name never reaches the directory, whatever it says.
    sign_in = SignIn(Directory(), admin)
    assert sign_in(LOCAL_ADMIN, "dana-pw") is None
    assert sign_in("dana", "") is None
    assert sign_in("dana", "x" * 300) is None


def test_ad_settings_and_what_is_never_sent(tmp_path: Path) -> None:
    conf = {"url": "ldaps://dc.example.test", "domain": "example.test",
            "base_dn": "DC=example,DC=test", "users_group": "CN=users,DC=example,DC=test",
            "admins_group": "CN=admins,DC=example,DC=test"}  # fmt: skip
    path = tmp_path / "ad.json"
    path.write_text(json.dumps(conf))
    directory = LdapDirectory(LdapSettings.read(path))
    # Refused before any connection: no server answers at this address.
    assert directory.authenticate("dana", "") is None  # an anonymous bind
    assert directory.authenticate("dana)(cn=*", "pw") is None
    assert directory.authenticate("", "pw") is None
    path.write_text(json.dumps({**conf, "url": "ldap://dc.example.test"}))
    with pytest.raises(ValueError, match="ldaps"):
        LdapSettings.read(path)
    path.write_text("{}")
    with pytest.raises(ValueError, match=r"ad\.json"):
        LdapSettings.read(path)


@pytest.fixture
def served(tmp_path: Path) -> tuple[TestClient, MemoryOrchestrator, Path]:
    path = tmp_path / "admin.hash"
    set_admin_password(path, ADMIN_PASSWORD)
    orchestrator = MemoryOrchestrator()
    access = api.Access(SignIn(Directory(), LocalAdmin(path)), Sessions(),
                        hosts=("georeg.example.test",), secure=False)  # fmt: skip
    app = api.create_app(orchestrator, access=access)
    return TestClient(app, base_url="http://georeg.example.test"), orchestrator, tmp_path


def _job(owner: str = "anyone") -> dict[str, object]:
    return {"owner": owner, "images": [{"name": "a", "stages": [
        {"kind": "register", "resource": "cpu"}]}]}  # fmt: skip


def _sign_in(client: TestClient, name: str, password: str) -> None:
    client.cookies.clear()
    r = client.post("/login", json={"name": name, "password": password})
    assert r.status_code == 200, r.text


def test_signed_in_users_see_their_own_jobs_and_others_anonymous(served: tuple) -> None:
    client, orchestrator, _ = served
    assert client.get("/me").json() == {"sign_in": True, "accounts": False, "user": None}
    assert client.get("/jobs").status_code == 401
    assert client.post("/jobs", json=_job()).status_code == 401
    assert client.get("/health").status_code == 200
    r = client.post("/login", json={"name": "dana", "password": "wrong"})
    assert r.status_code == 401
    assert COOKIE not in r.cookies

    _sign_in(client, "dana", "dana-pw")
    assert client.get("/me").json()["user"] == {"name": "dana", "display": "Dana",
                                                "admin": False}  # fmt: skip
    danas = client.post("/jobs", json=_job("someone-else")).json()["job_id"]
    assert orchestrator.status(danas).owner == "dana"  # the session's user, not the body's

    _sign_in(client, "noa", "noa-pw")
    noas = client.post("/jobs", json=_job()).json()["job_id"]
    rows = client.get("/jobs").json()
    mine = [r for r in rows if r["job_id"] == noas]
    other = [r for r in rows if r.get("anonymous")]
    assert [r["owner"] for r in mine] == ["noa"]
    assert [(r["owner"], r["events"]) for r in other] == [(None, [])]
    assert danas not in json.dumps(rows)  # not even dana's job id
    assert [i["name"] for i in other[0]["images"]] == ["1"]
    # Dana's job is not there for noa: not shown, stopped, deleted, reviewed or reported.
    assert client.get(f"/jobs/{danas}").status_code == 404
    assert client.post(f"/jobs/{danas}/stop").status_code == 404
    assert client.delete(f"/jobs/{danas}").status_code == 404
    assert client.get(f"/jobs/{danas}/review", params={"unit": "a"}).status_code == 404
    assert client.get(f"/jobs/{danas}/report", params={"unit": "a"}).status_code == 404
    assert client.post(f"/jobs/{noas}/stop").status_code == 204
    # Settings and the audit log are for administrators.
    assert client.get("/audit").status_code == 403
    assert client.put("/settings", json={"settings": {}}).status_code == 403

    _sign_in(client, "root", "root-pw")
    rows = client.get("/jobs").json()
    assert {r["owner"] for r in rows} == {"dana", "noa"}
    assert client.post(f"/jobs/{danas}/pause").status_code == 204
    log = client.get("/audit", params={"limit": 50}).json()
    actors = {(e["actor"], e["action"]) for e in log}
    assert ("dana", "job.submit") in actors
    assert ("noa", "job.stop") in actors
    assert ("root", "job.pause") in actors
    assert ("dana", "auth.signin") in actors
    assert all("pw" not in json.dumps(e) for e in log)  # no password, ever

    client.post("/logout")
    assert client.get("/jobs").status_code == 401


def test_the_local_administrator_signs_in_through_the_api(served: tuple) -> None:
    client, _, _ = served
    _sign_in(client, LOCAL_ADMIN, ADMIN_PASSWORD)
    assert client.get("/me").json()["user"]["admin"] is True
    assert client.get("/audit").status_code == 200


def test_a_page_from_another_site_is_refused(served: tuple) -> None:
    client, _, _ = served
    r = client.post("/login", json={"name": "dana", "password": "dana-pw"},
                    headers={"origin": "https://elsewhere.test"})  # fmt: skip
    assert r.status_code == 403
    r = client.post("/login", json={"name": "dana", "password": "dana-pw"},
                    headers={"origin": "https://georeg.example.test"})  # fmt: skip
    assert r.status_code == 200
    assert client.get("/jobs", headers={"host": "evil.test"}).status_code == 400


def test_without_sign_in_nothing_changes() -> None:
    client = TestClient(api.create_app(MemoryOrchestrator()), base_url="http://127.0.0.1:8000")
    assert client.get("/me").json() == {"sign_in": False, "accounts": False,
                                       "user": None}  # fmt: skip
    assert client.post("/login", json={"name": "a", "password": "b"}).status_code == 404
    job_id = client.post("/jobs", json=_job("lior")).json()["job_id"]
    assert client.get(f"/jobs/{job_id}").json()["owner"] == "lior"


def test_signed_in_users_see_and_answer_only_their_own_questions(served: tuple) -> None:
    client, orchestrator, _ = served
    _sign_in(client, "dana", "dana-pw")
    jid = client.post("/jobs", json=_job()).json()["job_id"]
    lease = orchestrator.claim("w", Resource.CPU)
    assert lease is not None
    qid = orchestrator.ask(lease, Ask("bands", "Which bands?", ("3,2,1", "1,2,3"), "3,2,1", "{}"))
    url = f"/jobs/{jid}/questions/{qid}"

    _sign_in(client, "noa", "noa-pw")
    assert client.get("/questions", params={"owner": "dana"}).json() == []  # not hers
    assert client.post(url, json={"answer": "3,2,1"}).status_code == 404

    _sign_in(client, "dana", "dana-pw")
    assert [q["id"] for q in client.get("/questions").json()] == [qid]
    assert client.post(url, json={"answer": "3,2,1", "by": "noa"}).status_code == 204
    (done,) = client.get("/questions", params={"include_closed": True}).json()
    assert done["answered_by"] == "dana"  # the session's user, not the body's

    _sign_in(client, "root", "root-pw")  # an administrator sees everyone's
    assert len(client.get("/questions", params={"include_closed": True}).json()) == 1


def test_signed_in_users_open_only_their_own_results(tmp_path: Path) -> None:
    """Lior (14 Dec 2026): another user's results are not found; input data stays open."""
    path = tmp_path / "admin.hash"
    set_admin_password(path, ADMIN_PASSWORD)
    orchestrator = MemoryOrchestrator()
    access = api.Access(SignIn(Directory(), LocalAdmin(path)), Sessions(),
                        hosts=("georeg.example.test",), secure=False)  # fmt: skip
    roots = StorageRoots.parse([f"out={tmp_path}"])
    app = api.create_app(orchestrator, roots, access=access)
    client = TestClient(app, base_url="http://georeg.example.test")
    _sign_in(client, "dana", "dana-pw")
    jid = client.post("/jobs", json=_job()).json()["job_id"]
    for folder in (tmp_path / jid / "a", tmp_path / "inputs"):
        folder.mkdir(parents=True)
    (tmp_path / jid / "a" / "a_gcps.csv").write_text("id,lon,lat,h\n")

    def opens(user: str, url: str, **params: str) -> int:
        _sign_in(client, user, f"{user}-pw")
        return client.get(url, params=params).status_code

    assert opens("dana", "/storage/out", path=jid) == 200
    assert opens("dana", "/gcp-file", path=f"out:{jid}/a/a_gcps.csv") == 200
    assert opens("noa", "/storage/out", path=jid) == 404
    assert opens("noa", "/storage/out", path=f"{jid.upper()}/a") == 404  # Windows shares
    assert opens("noa", "/gcp-file", path=f"out:{jid}/a/a_gcps.csv") == 404
    assert opens("noa", "/tiles/geo/1/0/0.png", path=f"out:{jid}/a/a.tif") == 404
    assert opens("noa", "/storage/out", path="inputs") == 200  # input data
    put = client.put("/gcp-file", params={"path": f"out:{jid}/a/a_gcps.csv"},
                     json={"rows": []})  # fmt: skip
    assert put.status_code == 404
    assert opens("root", "/gcp-file", path=f"out:{jid}/a/a_gcps.csv") == 200  # administrator


def test_only_the_named_proxies_and_this_machine_may_connect(tmp_path: Path) -> None:
    path = tmp_path / "admin.hash"
    set_admin_password(path, ADMIN_PASSWORD)
    access = api.Access(SignIn(Directory(), LocalAdmin(path)), Sessions(),
                        hosts=("georeg.example.test",),
                        proxies=("10.1.2.0/24", "10.9.9.9"))  # fmt: skip
    app = api.create_app(MemoryOrchestrator(), access=access)

    def health(client_ip: str) -> int:
        client = TestClient(app, base_url="https://georeg.example.test", client=(client_ip, 5000))
        return client.get("/health").status_code

    assert health("10.1.2.40") == 200  # an NGINX node in the named network
    assert health("10.9.9.9") == 200
    assert health("127.0.0.1") == 200  # this machine
    assert health("10.1.3.40") == 403  # a user's machine going round the proxy
    assert health("testclient") == 403  # not an address at all


def test_listening_beyond_this_machine_needs_a_named_proxy() -> None:
    with pytest.raises(ValueError, match="trusted-proxy"):
        api.check_local("0.0.0.0")  # noqa: S104
    api.check_local("127.0.0.1")


def test_failed_sign_ins_are_throttled(served: tuple) -> None:
    client, _, _ = served
    for _ in range(MAX_FAILED):
        assert client.post("/login", json={"name": "dana", "password": "x"}).status_code == 401
    r = client.post("/login", json={"name": "Dana", "password": "dana-pw"})
    assert r.status_code == 429  # even the right password, until the window passes
    _sign_in(client, "noa", "noa-pw")  # other names are not held up


def test_a_throttle_forgets_old_failures() -> None:
    clock = Clock()
    throttle = Throttle(clock)
    for _ in range(MAX_FAILED):
        throttle.failed("dana")
    assert throttle.blocked("dana")
    clock.now += FAILED_WINDOW_S + 1
    assert not throttle.blocked("dana")
    throttle.failed("noa")
    throttle.passed("noa")
    assert not throttle.blocked("noa")


def test_the_live_list_does_not_keep_a_session_awake() -> None:
    clock = Clock()
    sessions = Sessions(clock)
    token = sessions.open(User("dana", "Dana"))
    clock.now += IDLE_S - 1
    assert sessions.user(token, touch=False) is not None
    clock.now += 2
    assert sessions.user(token, touch=False) is None  # idle all along


def test_the_settings_history_is_for_administrators(served: tuple) -> None:
    client, _, _ = served
    _sign_in(client, "dana", "dana-pw")
    assert client.get("/settings/history").status_code == 403
    _sign_in(client, "root", "root-pw")
    assert client.get("/settings/history").status_code == 200


def test_an_ipv4_proxy_on_a_dual_stack_listener_is_known() -> None:
    gate = api._FromProxies(None, ("10.0.0.0/24",))  # type: ignore[arg-type]
    assert gate.allowed("::ffff:10.0.0.5")
    assert not gate.allowed("::ffff:10.0.1.5")
    assert gate.allowed("::1")


def test_a_live_list_ends_with_its_session() -> None:
    feed = api._JobFeed(MemoryOrchestrator())

    class Page:
        async def is_disconnected(self) -> bool:
            return False

    async def frames() -> list[str]:
        return [f async for f in feed.stream(Page(), alive=lambda: False)]  # type: ignore[arg-type]

    assert asyncio.run(frames()) == ["retry: 2000\n\n"]


def test_every_route_but_the_sign_in_needs_a_session(served: tuple) -> None:
    """A sweep of the whole API, as a pen tester's first pass: without a session, every
    route but the sign-in's few and the web app's files answers 401, whatever its method."""
    from fastapi.routing import APIRoute  # noqa: PLC0415

    client, _, _ = served
    client.cookies.clear()
    swept = 0
    for route in client.app.routes:
        if not isinstance(route, APIRoute):
            continue
        path = route.path_format
        for name in route.param_convertors:
            path = path.replace("{" + name + "}", "x")
        open_route = api._open(path) or path.rstrip("/") in api._SELF_GUARDED
        for method in route.methods - {"HEAD"}:
            r = client.request(method, path)
            swept += 1
            if open_route:
                assert r.status_code != 401, (method, path)
            else:
                assert r.status_code == 401, (method, path, r.status_code)
    assert swept > 50


@pytest.mark.parametrize("path", ["/mex", "/messages", "/healthz", "/login-as", "/web-configs",
                                  "/favicon.svg", "/mcp-tokens"])  # fmt: skip
def test_a_path_that_only_starts_like_an_open_one_is_closed(served: tuple, path: str) -> None:
    client, _, _ = served
    client.cookies.clear()
    assert client.get(path).status_code == 401
