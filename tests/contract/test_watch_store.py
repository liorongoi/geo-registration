"""The watch-folder store, in memory and in PostgreSQL: the same behaviour."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest

from georeg.watch import (
    MemoryWatchStore,
    PostgresWatchStore,
    Product,
    WatchFolderIn,
    WatchStore,
    new_folder,
)


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Iterator[WatchStore]:
    if request.param == "memory":
        yield MemoryWatchStore()
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresWatchStore(connect, schema)
    yield s
    s.close()


PROFILE = {"ortho": "data:o.tif", "dem": ["data:d.tif"], "output": "out:w", "vendor_ce90_m": 5.0}


def test_folders_are_kept_changed_and_removed(store: WatchStore) -> None:
    a = new_folder(WatchFolderIn(name="A", folder="data:a", mode="automatic", profile=PROFILE),
                   "dana", 1.0)  # fmt: skip
    b = new_folder(WatchFolderIn(name="B", folder="data:b"), "erin", 2.0)
    store.add_folder(a)
    store.add_folder(b)
    assert [f.id for f in store.folders()] == [a.id, b.id]
    assert store.folder(a.id) == a
    with pytest.raises(ValueError, match="already have"):
        store.add_folder(new_folder(WatchFolderIn(name="A", folder="data:c"), "dana", 3.0))
    other = new_folder(WatchFolderIn(name="A", folder="data:c"), "x", 3.0)
    store.add_folder(other)  # names are each owner's own
    assert store.remove_folder(other.id)
    scanned = replace(a, state="paused", scanned_at=5.0, files=3, error="cut")
    assert store.change_folder(scanned)
    assert store.folder(a.id) == scanned
    with pytest.raises(ValueError, match="already have"):
        store.change_folder(replace(b, owner="dana", spec=b.spec.model_copy(update={"name": "A"})))
    assert not store.change_folder(replace(a, id="missing"))
    assert store.scanned(a.id, 9.0, 4, None)  # the scan's fields only: the state stays
    assert store.folder(a.id) == replace(scanned, scanned_at=9.0, files=4, error=None)
    assert not store.scanned("missing", 9.0, 4, None)
    assert store.remove_folder(b.id)
    assert not store.remove_folder(b.id)
    assert store.folder(b.id) is None


def test_products_are_found_checked_and_followed(store: WatchStore) -> None:
    f = new_folder(WatchFolderIn(name="A", folder="data:a"), "dana", 1.0)
    g = new_folder(WatchFolderIn(name="B", folder="data:b"), "dana", 1.0)
    store.add_folder(f)
    store.add_folder(g)
    p1 = Product("p1", f.id, "data:a/x.tif", 10, 99, "h1", "ready", 5.0)
    p2 = Product("p2", g.id, "data:b/x.tif", 10, 99, "h1", "duplicate", 6.0, duplicate_of="p1")
    store.add_product(p1)
    store.add_product(p2)
    assert store.products(f.id) == [p1]
    assert store.product("p2") == p2
    assert store.taken("h1") == p1  # the first, never the duplicate
    assert store.taken("h2") is None
    assert store.known(f.id) == {("data:a/x.tif", 10, 99)}
    assert store.known("nope") == set()
    assert store.counts(f.id) == {"ready": 1}
    assert store.counts(g.id) == {"duplicate": 1}
    done = replace(p1, state="submitted", job_id="j1", submitted_at=7.0, finished_at=8.0,
                   job_state="done")  # fmt: skip
    assert store.following() == []
    running = replace(p1, state="submitted", job_id="j1", submitted_at=7.0)
    assert store.change_product(running)
    assert store.following() == [running]
    assert store.change_product(done)
    assert store.product("p1") == done
    assert store.following() == []
    assert not store.change_product(replace(p1, id="nope"))
    assert store.remove_folder(f.id)
    assert store.product("p1") is None
    assert store.product("p2") == p2
