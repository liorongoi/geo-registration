"""georeg's own user accounts (georeg.coordinator.accounts, ADR 0022): the file, what an
administrator and a user may change through the API, and serving over TLS."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from georeg import cli
from georeg.coordinator import api
from georeg.coordinator.accounts import AccountError, LocalAccounts
from georeg.coordinator.auth import (
    LOCAL_ADMIN,
    MAX_FAILED,
    LocalAdmin,
    Sessions,
    SignIn,
    set_admin_password,
)
from georeg.jobs.memory import MemoryOrchestrator

ADMIN_PASSWORD = "correct horse battery"
DANA = {"name": "dana", "display": "Dana Levi", "password": "dana's first one"}


@pytest.fixture
def accounts(tmp_path: Path) -> LocalAccounts:
    return LocalAccounts(tmp_path / "users.json")


@pytest.fixture
def server(accounts: LocalAccounts, tmp_path: Path) -> TestClient:
    set_admin_password(tmp_path / "admin.hash", ADMIN_PASSWORD)
    admin = LocalAdmin(tmp_path / "admin.hash")
    access = api.Access(SignIn(accounts, admin), Sessions(), secure=False,
                        accounts=accounts, local_admin=admin)  # fmt: skip
    return TestClient(api.create_app(MemoryOrchestrator(), access=access),
                      base_url="http://127.0.0.1:8000")  # fmt: skip


def _in(server: TestClient, name: str, password: str) -> TestClient:
    """A browser of its own, signed in."""
    browser = TestClient(server.app, base_url="http://127.0.0.1:8000")
    r = browser.post("/login", json={"name": name, "password": password})
    assert r.status_code == 200, r.text
    return browser


def test_the_file_keeps_hashes_for_this_account_only(accounts: LocalAccounts) -> None:
    assert accounts.all() == {}
    assert accounts.authenticate("dana", DANA["password"]) is None
    accounts.add(**DANA)
    user = accounts.authenticate("Dana", DANA["password"])
    assert user is not None
    assert (user.name, user.display, user.admin) == ("dana", "Dana Levi", False)
    assert accounts.authenticate("dana", "another password") is None
    assert DANA["password"] not in accounts.path.read_text()
    assert accounts.path.stat().st_mode & 0o077 == 0
    for name in ("dana", LOCAL_ADMIN):
        with pytest.raises(AccountError, match="already"):
            accounts.add(name, "X", "long enough now")
    with pytest.raises(ValueError, match="12 to"):
        accounts.add("noa", "Noa", "short")
    assert not accounts.change("noa", admin=True)
    assert not accounts.remove("noa")
    accounts.path.write_text("{broken")
    with pytest.raises(AccountError, match="cannot be read"):
        accounts.all()


def test_an_administrator_runs_the_accounts(server: TestClient) -> None:
    boss = _in(server, LOCAL_ADMIN, ADMIN_PASSWORD)
    assert boss.get("/me").json()["accounts"] is True
    assert boss.post("/admin/users", json=DANA).status_code == 201
    assert boss.post("/admin/users", json=DANA).status_code == 409
    for bad in ({"name": "Not A Name"}, {"name": "../x"}, {"password": "short"}, {"display": ""},
                {"display": "a\nb"}, {"more": 1}):  # fmt: skip
        assert boss.post("/admin/users", json={**DANA, "name": "noa", **bad}).status_code == 422
    assert boss.get("/admin/users").json() == [
        {"name": "dana", "display": "Dana Levi", "admin": False}
    ]

    dana = _in(server, "dana", DANA["password"])
    assert dana.get("/jobs").status_code == 200
    # No user reads or changes accounts, not even their own rights.
    assert dana.get("/admin/users").status_code == 403
    assert dana.post("/admin/users", json={**DANA, "name": "noa"}).status_code == 403
    assert dana.patch("/admin/users/dana", json={"admin": True}).status_code == 403
    assert dana.delete("/admin/users/dana").status_code == 403

    # New rights or a new password sign them out at once.
    assert boss.patch("/admin/users/dana", json={"admin": True}).status_code == 204
    assert dana.get("/jobs").status_code == 401
    dana = _in(server, "dana", DANA["password"])
    assert dana.get("/admin/users").status_code == 200
    assert dana.patch("/admin/users/dana", json={"admin": False}).status_code == 409  # oneself
    assert dana.delete("/admin/users/dana").status_code == 409
    assert boss.patch("/admin/users/dana", json={"password": "the second one"}).status_code == 204
    assert dana.get("/jobs").status_code == 401
    dana = _in(server, "dana", "the second one")

    assert boss.patch("/admin/users/noa", json={"admin": True}).status_code == 404
    assert boss.delete("/admin/users/noa").status_code == 404
    assert boss.delete("/admin/users/dana").status_code == 204
    assert dana.get("/jobs").status_code == 401
    r = dana.post("/login", json={"name": "dana", "password": "the second one"})
    assert r.status_code == 401
    log = json.dumps(boss.get("/audit", params={"limit": 50}).json())
    for action in ("user.added", "user.changed", "user.removed"):
        assert action in log
    assert "second one" not in log


def test_a_removed_users_agents_are_shut_out(server: TestClient) -> None:
    boss = _in(server, LOCAL_ADMIN, ADMIN_PASSWORD)
    boss.post("/admin/users", json=DANA)
    dana = _in(server, "dana", DANA["password"])
    assert dana.post("/mcp-tokens", json={"name": "my agent"}).status_code in {200, 201}
    assert len(dana.get("/mcp-tokens").json()) == 1
    boss.delete("/admin/users/dana")
    boss.post("/admin/users", json=DANA)  # another person may get the name later
    assert _in(server, "dana", DANA["password"]).get("/mcp-tokens").json() == []


def test_everyone_changes_their_own_password(server: TestClient) -> None:
    boss = _in(server, LOCAL_ADMIN, ADMIN_PASSWORD)
    boss.post("/admin/users", json=DANA)
    dana, elsewhere = (_in(server, "dana", DANA["password"]) for _ in range(2))
    new = "one of my own"
    assert dana.post("/me/password", json={"old": "wrong", "new": new}).status_code == 403
    assert dana.post("/me/password", json={"old": DANA["password"], "new": "x"}).status_code == 422
    assert dana.post("/me/password", json={"old": DANA["password"], "new": new}).status_code == 204
    assert dana.get("/jobs").status_code == 200  # this browser stays signed in
    assert elsewhere.get("/jobs").status_code == 401
    _in(server, "dana", new)
    r = boss.post("/me/password", json={"old": ADMIN_PASSWORD, "new": "a new battery"})
    assert r.status_code == 204
    _in(server, LOCAL_ADMIN, "a new battery")
    # Guessing the old one from an open browser is held up as a sign-in is.
    for _ in range(MAX_FAILED):
        assert dana.post("/me/password", json={"old": "x", "new": new}).status_code == 403
    assert dana.post("/me/password", json={"old": new, "new": new}).status_code == 429
    # An administrator's new password lets them in again.
    boss.patch("/admin/users/dana", json={"password": "from the boss"})
    _in(server, "dana", "from the boss")


def test_without_own_accounts_there_are_no_account_routes(tmp_path: Path) -> None:
    set_admin_password(tmp_path / "admin.hash", ADMIN_PASSWORD)
    admin = LocalAdmin(tmp_path / "admin.hash")
    access = api.Access(SignIn(None, admin), Sessions(), secure=False)
    client = TestClient(api.create_app(MemoryOrchestrator(), access=access),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    boss = _in(client, LOCAL_ADMIN, ADMIN_PASSWORD)
    assert boss.get("/me").json()["accounts"] is False
    assert boss.get("/admin/users").status_code in {404, 405}


def test_beyond_this_machine_only_with_sign_in_and_encryption(tmp_path: Path) -> None:
    access = api.Access(SignIn(None, LocalAdmin(None)), Sessions())
    api.check_local("0.0.0.0", access, tls=True)  # noqa: S104
    for given, tls in ((None, True), (access, False)):
        with pytest.raises(ValueError, match="tls-cert"):
            api.check_local("0.0.0.0", given, tls=tls)  # noqa: S104


def test_the_command_lines_choices(tmp_path: Path) -> None:
    def args(*more: str) -> object:
        return cli.build_parser().parse_args(["serve", *more])

    assert cli._access(args()) is None  # type: ignore[arg-type]
    users = str(tmp_path / "users.json")
    access = cli._access(args("--accounts-file", users))  # type: ignore[arg-type]
    assert access is not None
    assert access.accounts is not None
    with pytest.raises(ValueError, match="without AD"):
        cli._access(args("--accounts-file", users, "--ad-config", "ad.json"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="go together"):
        cli._tls(Path("a"), None)
    assert cli._tls(None, None) is None
    assert cli._tls(Path("a"), Path("b")) == (Path("a"), Path("b"))
