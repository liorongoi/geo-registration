"""The worker token store, in memory and in PostgreSQL: the same behaviour."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from georeg.coordinator import worker_tokens
from georeg.coordinator.worker_tokens import (
    MemoryWorkerTokenStore,
    PostgresWorkerTokenStore,
    WorkerTokens,
    WorkerTokenStore,
)


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Iterator[WorkerTokenStore]:
    if request.param == "memory":
        yield MemoryWorkerTokenStore()
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresWorkerTokenStore(connect, schema)
    yield s
    s.close()


def test_tokens_are_kept_found_listed_and_removed(store: WorkerTokenStore) -> None:
    now = [0.0]
    tokens = WorkerTokens(store, clock=lambda: now[0])
    s1, t1 = tokens.issue("vm-01", "root")
    s2, t2 = tokens.issue("gpu-node.a", "root")
    assert s1.startswith(worker_tokens.PREFIX)
    assert t1.sha256 not in s1
    assert tokens.check(s1) == t1
    assert tokens.check(s2) == t2
    assert {t.id for t in store.tokens()} == {t1.id, t2.id}
    assert "sha256" not in t1.view()
    assert t1.view()["machine"] == "vm-01"
    assert tokens.remove(t1.id)
    assert not tokens.remove(t1.id)
    assert tokens.check(s1) is None  # at once on the coordinator that removed it
    assert tokens.check(s2) == t2


def test_checks_are_cached_for_a_while(store: WorkerTokenStore) -> None:
    now = [0.0]
    tokens = WorkerTokens(store, clock=lambda: now[0])
    secret, token = tokens.issue("vm-02", "root")
    assert tokens.check(secret) == token
    store.remove(token.id)  # removed by another coordinator: this one learns it later
    assert tokens.check(secret) == token
    now[0] += worker_tokens.CHECK_CACHE_S
    assert tokens.check(secret) is None


@pytest.mark.parametrize("secret", [None, "", "grt_x", "gwk_" + "x" * 200, "gwk_unknown"])
def test_anything_else_is_no_token(store: WorkerTokenStore, secret: str | None) -> None:
    assert WorkerTokens(store).check(secret) is None


@pytest.mark.parametrize("machine", ["", "a/b", "-x", "x" * 129, "a b", "é", "host1\n"])
def test_a_machine_name_is_checked(store: WorkerTokenStore, machine: str) -> None:
    with pytest.raises(ValueError, match="machine"):
        WorkerTokens(store).issue(machine, "root")


def test_the_site_holds_a_bounded_number(
    store: WorkerTokenStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_tokens, "MAX_TOKENS", 2)
    tokens = WorkerTokens(store)
    tokens.issue("a", "root")
    tokens.issue("b", "root")
    with pytest.raises(ValueError, match="remove one first"):
        tokens.issue("c", "root")
