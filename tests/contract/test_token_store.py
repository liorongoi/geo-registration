"""The MCP token store, in memory and in PostgreSQL: the same behaviour."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from georeg.coordinator.auth import User
from georeg.coordinator.tokens import (
    MAX_PER_OWNER,
    MemoryTokenStore,
    PostgresTokenStore,
    TokenIn,
    Tokens,
    TokenStore,
)


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Iterator[TokenStore]:
    if request.param == "memory":
        yield MemoryTokenStore()
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresTokenStore(connect, schema)
    yield s
    s.close()


def test_tokens_are_kept_found_listed_and_removed(store: TokenStore) -> None:
    now = [100.0]
    tokens = Tokens(store, clock=lambda: now[0])
    dana, root = User("dana", "Dana"), User("root", "Root", admin=True)  # admin: not by token
    s1, t1 = tokens.issue(dana, TokenIn(name="first", days=1))
    now[0] += 1
    s2, t2 = tokens.issue(root, TokenIn(name="second"))
    assert tokens.check(s1) == t1
    assert tokens.check(s2) == t2
    assert tokens.check(s2).user == User("root", "Root")  # type: ignore[union-attr]
    assert [t.id for t in store.tokens(None)] == [t2.id, t1.id]
    assert store.tokens("dana") == [t1]
    assert store.remove(t1.id)
    assert not store.remove(t1.id)
    assert tokens.check(s1) is None
    assert store.tokens("dana") == []


def test_live_tokens_per_owner_are_capped(store: TokenStore) -> None:
    now = [100.0]
    tokens = Tokens(store, clock=lambda: now[0])
    dana = User("dana", "Dana")
    tokens.issue(dana, TokenIn(name="short", days=1))
    for _ in range(MAX_PER_OWNER - 1):
        tokens.issue(dana, TokenIn(name="agent"))
    with pytest.raises(ValueError, match="remove one"):
        tokens.issue(dana, TokenIn(name="agent"))
    tokens.issue(User("noa", "Noa"), TokenIn(name="agent"))  # each owner's own
    now[0] += 2 * 86_400  # the short one ended: room for one more
    tokens.issue(dana, TokenIn(name="agent"))
