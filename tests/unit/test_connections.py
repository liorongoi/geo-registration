"""Saved connections: secrets sealed at rest and never shown, the admin API, the test on
save and the terms warning (SRS FR-CON-002 to 007)."""

from __future__ import annotations

import base64
import io
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any
from unittest.mock import ANY

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from georeg.audit import MemoryAuditLog
from georeg.connectors import reference
from georeg.connectors.http import BasicAuth, ClientCredentialsAuth, Connection, TokenAuth
from georeg.connectors.library import (
    HIDDEN,
    Kept,
    MemoryConnectionStore,
    SavedConnection,
    combined_url,
    merge_hidden,
    public_view,
    seal,
    unseal,
)
from georeg.connectors.reference import ReferenceSource, XyzLayer, probe
from georeg.connectors.vault import PREFIX, Vault, VaultError, load_or_create_key
from georeg.coordinator import api, connections
from georeg.coordinator.auth import LocalAdmin, Sessions, SignIn, User
from georeg.jobs import MemoryOrchestrator

# ---------------------------------------------------------------------- vault


def test_vault_seals_and_binds_to_where() -> None:
    v = Vault.ephemeral()
    sealed = v.seal("hunter2", "c1/password")
    assert sealed.startswith(PREFIX)
    assert "hunter2" not in sealed
    assert v.seal("hunter2", "c1/password") != sealed  # a fresh nonce each time
    assert v.open(sealed, "c1/password") == "hunter2"
    with pytest.raises(VaultError, match="enter it again"):
        v.open(sealed, "c2/password")  # moved to another connection
    with pytest.raises(VaultError, match="enter it again"):
        Vault.ephemeral().open(sealed, "c1/password")  # another key
    with pytest.raises(VaultError, match="not a sealed value"):
        v.open("hunter2", "c1/password")
    with pytest.raises(VaultError, match="enter it again"):
        v.open(PREFIX + "!!!", "c1/password")
    with pytest.raises(ValueError, match="32 bytes"):
        Vault(b"short")


def test_key_file_is_made_private_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "keys" / "georeg.key"
    key = load_or_create_key(path)
    assert load_or_create_key(path) == key
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    sealed = Vault(key).seal("s", "w")
    assert Vault(load_or_create_key(path)).open(sealed, "w") == "s"
    path.write_text("not hex")
    with pytest.raises(VaultError, match="not a georeg secret key"):
        load_or_create_key(path)
    path.write_text("abcd")
    with pytest.raises(VaultError, match="not a georeg secret key"):
        load_or_create_key(path)


# -------------------------------------------------------------------- library


def _saved(auth: object = None, **add_ons: str) -> SavedConnection:
    return SavedConnection.model_validate({
        "name": "Ortho",
        "source": {"connection": {"url": "https://wmts.test/geo/wmts", "add_ons": add_ons,
                                  "auth": auth},
                   "layer": {"kind": "xyz", "template": "{z}/{x}/{y}.png"}},
        "terms_url": "https://wmts.test/terms",
    })  # fmt: skip


BASIC = {"kind": "basic", "username": "me@org", "password": "pa ss"}


def test_sealed_body_holds_no_secret_and_opens_again() -> None:
    v = Vault.ephemeral()
    saved = _saved(BASIC, key="k-123", map="ortho")
    body = seal(saved, v, "c1")
    text = json.dumps(body)
    for secret in ("pa ss", "k-123", "ortho"):
        assert secret not in text
    assert body["source"]["connection"]["auth"]["username"] == "me@org"
    back = unseal(body, v, "c1")
    assert back == saved
    assert isinstance(back.source.connection.auth, BasicAuth)
    assert back.source.connection.auth.password.get_secret_value() == "pa ss"
    for auth, secret in [({"kind": "token", "token": "tok-9"}, "tok-9"),
                         ({"kind": "client_credentials", "token_url": "https://a.test/t",
                           "client_id": "id", "client_secret": "cs-7"}, "cs-7")]:  # fmt: skip
        b = seal(_saved(auth), v, "c2")
        assert secret not in json.dumps(b)
        assert unseal(b, v, "c2") == _saved(auth)


def test_public_view_hides_secrets_and_shows_the_combined_url() -> None:
    v = Vault.ephemeral()
    body = seal(_saved(BASIC, key="k-123", map="ortho"), v, "c1")
    view = public_view(Kept("c1", body, 1.0, "root", 2.0, "root", None, None))
    text = json.dumps(view)
    assert "pa ss" not in text
    assert "k-123" not in text
    assert "sealed:" not in text
    assert view["source"]["connection"]["auth"]["password"] == HIDDEN
    assert view["source"]["connection"]["add_ons"] == {"key": HIDDEN, "map": HIDDEN}
    assert view["request_url"] == (
        "https://me%40org:**********@wmts.test/geo/wmts?key=**********&map=**********"
    )
    assert view["terms_acknowledged"] is False
    assert "terms" in view["terms_warning"]
    assert combined_url({"url": "https://h.test/x"}) == "https://h.test/x"


def test_hidden_secrets_keep_the_stored_ones() -> None:
    old = _saved(BASIC, key="k-123", map="ortho")
    sent = _saved(BASIC | {"password": HIDDEN}, key=HIDDEN, map="ortho2", extra="e")
    merged = merge_hidden(sent, old)
    conn = merged.source.connection
    assert isinstance(conn.auth, BasicAuth)
    assert conn.auth.password.get_secret_value() == "pa ss"
    assert conn.add_ons == {"key": "k-123", "map": "ortho2", "extra": "e"}
    # A new add-on cannot be hidden; nor a sign-in of another kind.
    with pytest.raises(ValueError, match="add-on"):
        merge_hidden(_saved(None, new=HIDDEN), old)
    with pytest.raises(ValueError, match="sign-in changed"):
        merge_hidden(_saved({"kind": "token", "token": HIDDEN}), old)
    tok = _saved({"kind": "token", "token": "t1"})
    kept_tok = merge_hidden(_saved({"kind": "token", "token": HIDDEN}), tok)
    assert isinstance(kept_tok.source.connection.auth, TokenAuth)
    assert kept_tok.source.connection.auth.token.get_secret_value() == "t1"
    cc = {"kind": "client_credentials", "token_url": "https://a.test/t", "client_id": "id",
          "client_secret": "cs"}  # fmt: skip
    kept_cc = merge_hidden(_saved(cc | {"client_secret": HIDDEN}), _saved(cc))
    assert isinstance(kept_cc.source.connection.auth, ClientCredentialsAuth)
    assert kept_cc.source.connection.auth.client_secret.get_secret_value() == "cs"
    with pytest.raises(ValueError, match="sign-in changed"):  # another client: enter it
        merge_hidden(_saved(cc | {"client_id": "other", "client_secret": HIDDEN}), _saved(cc))
    assert merge_hidden(_saved(None), old).source.connection.auth is None
    with pytest.raises(ValueError, match="sign-in changed"):  # another user: enter it
        merge_hidden(_saved(BASIC | {"username": "you", "password": HIDDEN}), old)
    # Nothing stored is sent to another host.
    moved = _saved(BASIC | {"password": HIDDEN}, key=HIDDEN).model_dump(mode="json")
    moved["source"]["connection"]["url"] = "https://elsewhere.test/geo/wmts"
    with pytest.raises(ValueError, match="add-on"):
        merge_hidden(SavedConnection.model_validate(moved), old)
    moved["source"]["connection"]["add_ons"] = {"key": "k-new"}
    moved["source"]["connection"]["auth"]["password"] = HIDDEN
    with pytest.raises(ValueError, match="sign-in changed"):
        merge_hidden(SavedConnection.model_validate(moved), old)


# ---------------------------------------------------------------------- probe


def _png(size: int = 256) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((size, size, 3), 90, np.uint8), "RGB").save(buf, "PNG")
    return buf.getvalue()


def test_probe_fetches_the_first_tile_without_retrying() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, content=_png())

    src = ReferenceSource(connection=Connection.model_validate({"url": "https://t.test/"}),
                          layer=XyzLayer(template="{z}/{x}/{y}.png"))  # fmt: skip
    p = probe(src, (34.78, 32.07), transport=httpx.MockTransport(handler))
    assert p.png is not None
    assert Image.open(io.BytesIO(p.png)).size == (256, 256)
    assert (p.point, len(seen)) == ((34.78, 32.07), 1)
    assert p.open_ms < 50  # opening XYZ reads nothing
    assert p.level.startswith("14 ")  # 8.1 m: the coarsest zoom not coarser than 10 m

    def limited(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "1"})

    with pytest.raises(reference.ConnectorError, match="429"):
        probe(src, (0, 0), transport=httpx.MockTransport(limited))


# ------------------------------------------------------------------------ API


class Directory:
    def authenticate(self, name: str, password: str) -> User | None:
        if password != f"{name}-pw":
            return None
        return User(name, name.title(), admin=name == "root")


@pytest.fixture
def app_parts(monkeypatch: pytest.MonkeyPatch
              ) -> tuple[TestClient, MemoryAuditLog, list[Any]]:  # fmt: skip
    probes: list[Any] = []

    def fake_probe(source: ReferenceSource, point: object, **_: object) -> reference.Probe:
        probes.append((source, point))
        if source.connection.add_ons.get("fail"):
            raise reference.ConnectorError("the user name, password or token was refused")
        return reference.Probe(12.0, 30.0, _png(8), "13 (9.7 m)", (1.0, 2.0), 99)

    monkeypatch.setattr(connections, "probe", fake_probe)
    log = MemoryAuditLog()
    access = api.Access(SignIn(Directory(), LocalAdmin(None)), Sessions(),
                        hosts=("georeg.example.test",), secure=False)  # fmt: skip
    app = api.create_app(MemoryOrchestrator(), audit=log, access=access)
    return TestClient(app, base_url="http://georeg.example.test"), log, probes


def _sign_in(client: TestClient, name: str) -> None:
    client.cookies.clear()
    r = client.post("/login", json={"name": name, "password": f"{name}-pw"})
    assert r.status_code == 200


NEW = {"name": "Ortho", "test_point": [35.2, 31.8],
       "source": {"connection": {"url": "https://u:secret-pw@wmts.test/geo?key=zzkeyzz"},
                  "layer": {"kind": "wmts", "layer": "ortho",
                            "tile_matrix_set": "geo"}}}  # fmt: skip


def test_admin_saves_tests_changes_and_removes_a_connection(
    app_parts: tuple[TestClient, MemoryAuditLog, list[Any]],
) -> None:
    client, log, probes = app_parts
    _sign_in(client, "root")
    r = client.post("/connections", json=NEW)
    assert r.status_code == 201, r.text
    made = r.json()
    cid = made["id"]
    assert made["test"]["ok"]
    assert made["test"]["open_ms"] == 12.0
    tile = base64.b64decode(made["test"]["first_tile_png"])
    assert Image.open(io.BytesIO(tile)).size == (8, 8)
    assert made["request_url"] == "https://u:**********@wmts.test/geo?key=**********"
    assert probes[-1][1] == (35.2, 31.8)
    assert not made["terms_acknowledged"]
    for body in (r.text, client.get(f"/connections/{cid}").text, client.get("/connections").text):
        assert "secret-pw" not in body
        assert "zzkeyzz" not in body

    # Change the name only, sending the hidden secrets back: they are kept.
    view = client.get(f"/connections/{cid}").json()
    change = {k: view[k] for k in ("name", "source", "terms_url", "cache_allowed", "test_point")}
    change["name"] = "Ortho 2026"
    r = client.put(f"/connections/{cid}", json=change)
    assert r.status_code == 200, r.text
    source = probes[-1][0]
    assert source.connection.auth.password.get_secret_value() == "secret-pw"
    assert source.connection.add_ons == {"key": "zzkeyzz"}

    r = client.post(f"/connections/{cid}/acknowledge-terms")
    assert r.json()["terms_acknowledged_by"] == "root"
    assert client.post(f"/connections/{cid}/test").json()["ok"]

    # Another add-on that fails the test: saved, with the reason in plain words.
    change["source"]["connection"]["add_ons"] = {"key": HIDDEN, "fail": "1"}
    r = client.put(f"/connections/{cid}", json=change)
    refused = "the user name, password or token was refused"
    assert r.json()["test"] == {"ok": False, "error": refused}
    assert r.json()["terms_acknowledged"]  # the same service: still acknowledged
    change["source"]["connection"]["url"] = "https://other.test/geo"
    assert client.put(f"/connections/{cid}", json=change).status_code == 422  # key: enter it
    change["source"]["connection"]["add_ons"] = {"key": "other-key"}
    change["source"]["connection"]["auth"]["password"] = "other-pw"
    assert not client.put(f"/connections/{cid}", json=change).json()["terms_acknowledged"]

    assert client.delete(f"/connections/{cid}").status_code == 204
    assert client.get(f"/connections/{cid}").status_code == 404
    actions = [e.action for e in log.entries()]
    for a in ("connection.add", "connection.change", "connection.acknowledge_terms",
              "connection.test", "connection.remove"):  # fmt: skip
        assert a in actions
    assert "secret-pw" not in str(log.entries())
    assert "zzkeyzz" not in str([e.detail for e in log.entries()])


def test_users_see_names_only_and_cannot_change(
    app_parts: tuple[TestClient, MemoryAuditLog, list[Any]],
) -> None:
    client, _, _ = app_parts
    _sign_in(client, "root")
    cid = client.post("/connections", json=NEW).json()["id"]
    _sign_in(client, "dana")
    assert client.get("/connections").json() == [
        {"id": cid, "name": "Ortho", "kind": "wmts", "terms_acknowledged": False, "changed_at": ANY,
         "basemap": False}
    ]  # fmt: skip
    assert client.post("/basemap-reference").status_code == 403
    assert client.get(f"/connections/{cid}").status_code == 403
    assert client.post("/connections", json=NEW).status_code == 403
    assert client.delete(f"/connections/{cid}").status_code == 403
    assert client.post(f"/connections/{cid}/test").status_code == 403


def test_refusals(app_parts: tuple[TestClient, MemoryAuditLog, list[Any]]) -> None:
    client, _, _ = app_parts
    _sign_in(client, "root")
    hidden = json.loads(json.dumps(NEW))
    hidden["source"]["connection"]["url"] = f"https://u:{HIDDEN}@wmts.test/geo"
    assert client.post("/connections", json=hidden).status_code == 422
    cid = client.post("/connections", json=NEW).json()["id"]
    assert client.post("/connections", json=NEW).status_code == 422  # the name is taken
    assert client.get("/connections/nothex").status_code == 422
    missing = "0" * 32
    assert client.put(f"/connections/{missing}", json=NEW).status_code == 404
    assert client.post(f"/connections/{missing}/acknowledge-terms").status_code == 404
    bad = json.loads(json.dumps(NEW))
    bad["source"]["connection"]["add_ons"] = {"new": HIDDEN}
    bad["source"]["connection"]["url"] = "https://wmts.test/geo"
    assert client.put(f"/connections/{cid}", json=bad).status_code == 422


def test_a_secret_that_no_longer_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    store, vault = MemoryConnectionStore(), Vault.ephemeral()
    app = api.create_app(MemoryOrchestrator(), connections=(store, vault))
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    saved = SavedConnection.model_validate(NEW)
    store.add(seal(saved, Vault.ephemeral(), "a" * 32), "root", "a" * 32)  # another key
    r = client.post(f"/connections/{'a' * 32}/test")
    assert r.status_code == 409
    assert "enter it again" in r.json()["detail"]
    hidden = json.loads(json.dumps(NEW))
    hidden["source"]["connection"]["url"] = f"https://u:{HIDDEN}@wmts.test/geo"
    assert client.put(f"/connections/{'a' * 32}", json=hidden).status_code == 409
    monkeypatch.setattr(connections, "probe", lambda s, p, **_: (_ for _ in ()).throw(
        reference.ConnectorError("offline")))  # fmt: skip
    r = client.put(f"/connections/{'a' * 32}", json=NEW)  # entered again: saved
    assert r.status_code == 200, r.text
    assert client.post(f"/connections/{'a' * 32}/test").json() == {"ok": False, "error": "offline"}


def test_layers_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(connections, "describe_service",
                        lambda client, layer: {"layers": [layer.kind]})  # fmt: skip
    client = TestClient(api.create_app(MemoryOrchestrator()), base_url="http://127.0.0.1:8000")
    monkeypatch.setattr(connections, "probe", lambda s, p, **_: (_ for _ in ()).throw(
        reference.ConnectorError("offline")))  # fmt: skip
    made = client.post("/connections", json=NEW).json()
    assert made["test"] == {"ok": False, "error": "offline"}
    assert client.get(f"/connections/{made['id']}/layers").json() == {"layers": ["wmts"]}

    def broken(client: object, layer: object) -> None:
        raise reference.ConnectorError("could not connect")

    monkeypatch.setattr(connections, "describe_service", broken)
    r = client.get(f"/connections/{made['id']}/layers")
    assert (r.status_code, r.json()["detail"]) == (502, "could not connect")
