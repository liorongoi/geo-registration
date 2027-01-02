"""The workflow store, in memory, in the coordinator's own file and in PostgreSQL: the same
behaviour."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from georeg.localfile import LocalFile
from georeg.workflow import (
    Item,
    LocalWorkflowStore,
    MemoryWorkflowStore,
    PostgresWorkflowStore,
    WorkflowIn,
    WorkflowStore,
    new_workflow,
)

PROFILE = {"ortho": "data:o.tif", "dem": ["data:d.tif"], "output": "out:w", "vendor_ce90_m": 5.0}


@pytest.fixture(params=["memory", "file", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[WorkflowStore]:
    if request.param == "memory":
        yield MemoryWorkflowStore()
        return
    if request.param == "file":
        yield LocalWorkflowStore(LocalFile(tmp_path / "state.sqlite3"))
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresWorkflowStore(connect, schema)
    yield s
    s.close()


def spec(name: str) -> WorkflowIn:
    return WorkflowIn(name=name, mode="folder", folder="data:in", profile=PROFILE)


def test_workflows_are_kept_changed_and_removed(store: WorkflowStore) -> None:
    a, b = new_workflow(spec("A"), "dana", 1.0), new_workflow(spec("B"), "erin", 2.0)
    store.add(a)
    store.add(b)
    assert store.all() == [a, b]
    with pytest.raises(ValueError, match="already have"):
        store.add(new_workflow(spec("A"), "dana", 3.0))
    store.add(new_workflow(spec("A"), "erin", 3.0))  # names are each owner's own
    changed = store.update(a.id, lambda w: replace(w, state="paused", looked_at=3.0, note="n"))
    assert changed == store.get(a.id) == replace(a, state="paused", looked_at=3.0, note="n")
    assert store.update("missing", lambda w: w) is None
    store.leave(a.id, ["x", "y"])
    store.leave("missing", ["x"])
    assert (store.left(a.id), store.left(b.id)) == ({"x", "y"}, set())
    assert store.remove(b.id)
    assert not store.remove(b.id)
    assert store.get(b.id) is None


def test_items_are_counted_followed_and_seen(store: WorkflowStore) -> None:
    w = new_workflow(spec("A"), "dana", 1.0)
    store.add(w)
    found = Item("1" * 32, w.id, "k1", "a.tif", "found", 1.0, sha256="s", info={"cover": 50.0})
    movie = Item("2" * 32, w.id, "k2", "b.mp4", "listed", 2.0, units=("u",))
    store.add_items([found, movie])
    store.add_items([Item("3" * 32, "missing", "k", "x", "found", 3.0)])  # removed meanwhile
    assert store.items(w.id) == [movie, found]
    assert store.open_items() == [found]
    assert store.has_sha256(w.id, "s")
    assert not store.has_sha256(w.id, "t")
    assert store.counts() == {w.id: {"found": 1, "listed": 1, "unseen": 1}}
    assert store.counts("missing") == {}
    store.mark_seen(w.id)
    assert store.counts(w.id)[w.id]["unseen"] == 0
    done = store.update_item(found.id, lambda i: replace(i, state="done", job_id="j"))
    assert done == store.item(found.id)
    assert store.of_job("j") == [done]
    assert store.of_job("k") == []
    assert store.counts(w.id) == {w.id: {"done": 1, "listed": 1, "unseen": 1}}
    assert store.open_items() == []
    assert store.update_item("missing", lambda i: i) is None
    store.remove(w.id)
    assert store.item(found.id) is None


def test_a_file_store_outlasts_a_restart(tmp_path: Path) -> None:
    w = new_workflow(spec("A"), "dana", 1.0)
    gone = new_workflow(spec("B"), "dana", 0.5)
    store = LocalWorkflowStore(LocalFile(tmp_path / "s.sqlite3"))
    for x in (w, gone):
        store.add(x)
        store.add_items([Item(x.spec.name * 32, x.id, "k", "b.mp4", "listed", 1.0)])
    store.mark_seen(w.id)
    store.leave(w.id, ["x"])
    store.remove(gone.id)
    again = LocalWorkflowStore(LocalFile(tmp_path / "s.sqlite3"))
    assert again.all() == [w]
    assert again.counts() == {w.id: {"listed": 1, "unseen": 0}}
    assert again.left(w.id) == {"x"}
    assert again.item("B" * 32) is None


def test_a_definition_a_later_georeg_refuses_is_still_read(store: WorkflowStore) -> None:
    w = new_workflow(spec("A"), "dana", 1.0)
    old = w.spec.model_copy(update={"profile": {"no_longer": "known"}})
    store.add(replace(w, spec=old))
    assert [x.spec.profile for x in store.all()] == [{"no_longer": "known"}]
