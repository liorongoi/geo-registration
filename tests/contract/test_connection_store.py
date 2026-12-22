"""The saved-connection store, in memory, in a file and in PostgreSQL: the same behaviour."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

import georeg.connectors.library as lib
from georeg.connectors.library import (
    MAX_CONNECTIONS,
    ConnectionStore,
    LocalConnectionStore,
    MemoryConnectionStore,
    PostgresConnectionStore,
    new_id,
)
from georeg.localfile import LocalFile


@pytest.fixture(params=["memory", "file", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[ConnectionStore]:
    if request.param == "memory":
        yield MemoryConnectionStore(lambda: 1000.0)
        return
    if request.param == "file":
        yield LocalConnectionStore(LocalFile(tmp_path / "s.sqlite3"), lambda: 1000.0)
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresConnectionStore(connect, schema, lambda: 1000.0)
    yield s
    s.close()


def _body(name: str, url: str = "https://svc.test/") -> dict[str, object]:
    conn = {"url": url, "add_ons": {"k": "sealed:v1:x"}}
    layer = {"kind": "xyz", "template": "{z}/{x}/{y}"}
    return {"name": name, "source": {"connection": conn, "layer": layer}}


def test_connections_are_kept_changed_acknowledged_and_removed(store: ConnectionStore) -> None:
    a, b = new_id(), new_id()
    store.add(_body("ortho"), "root", a)
    store.add(_body("basemap"), "root", b)
    assert [k.id for k in store.all()] in ([b, a], [a, b])  # same second: either order
    kept = store.get(a)
    assert kept is not None
    assert kept.body == _body("ortho")
    assert (kept.created_by, kept.created_at, kept.terms_acknowledged_by) == ("root", 1000.0, None)
    assert store.acknowledge(a, "lior")
    acked = store.get(a)
    assert acked is not None
    assert (acked.terms_acknowledged_by, acked.terms_acknowledged_at) == ("lior", 1000.0)

    assert store.change(a, _body("ortho 2"), "dana", reset_terms=False)
    changed = store.get(a)
    assert changed is not None
    assert (changed.body["name"], changed.changed_by) == ("ortho 2", "dana")
    assert changed.terms_acknowledged_by == "lior"  # same service: still acknowledged
    assert store.change(a, _body("ortho 2", "https://other.test/"), "dana", reset_terms=True)
    reset = store.get(a)
    assert reset is not None
    assert reset.terms_acknowledged_by is None

    with pytest.raises(ValueError, match="already exists"):
        store.add(_body("basemap"), "root", new_id())
    with pytest.raises(ValueError, match="already exists"):
        store.change(a, _body("basemap"), "root", reset_terms=False)
    missing = new_id()
    assert not store.change(missing, _body("x"), "root", reset_terms=False)
    assert not store.acknowledge(missing, "root")
    assert store.get(missing) is None
    assert store.remove(a)
    assert not store.remove(a)
    assert [k.id for k in store.all()] == [b]


def test_the_store_is_bounded(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lib, "MAX_CONNECTIONS", 2)
    store.add(_body("a"), "root", new_id())
    store.add(_body("b"), "root", new_id())
    with pytest.raises(ValueError, match="at most 2"):
        store.add(_body("c"), "root", new_id())
    assert MAX_CONNECTIONS > 2
