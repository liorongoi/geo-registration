"""The MCP client mode's store, in memory and in PostgreSQL: the same behaviour."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest

from georeg.connectors.vault import Vault
from georeg.coordinator.delivery import (
    Delivery,
    DeliveryStore,
    MemoryDeliveryStore,
    PostgresDeliveryStore,
    TargetIn,
    new_target,
    token_of,
)


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Iterator[DeliveryStore]:
    if request.param == "memory":
        yield MemoryDeliveryStore()
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresDeliveryStore(connect, schema)
    yield s
    s.close()


def _spec(name: str) -> TargetIn:
    return TargetIn.model_validate({"name": name, "url": "http://10.30.0.5/mcp",
                                    "token": "secret", "tool": "take",
                                    "results": ["qa", "rpc"]})  # fmt: skip


def test_targets_and_deliveries(store: DeliveryStore) -> None:
    vault = Vault.ephemeral()
    a = new_target(_spec("archive"), "dana", vault, 1.0)
    b = new_target(_spec("archive"), "noa", vault, 2.0)  # names are each owner's own
    store.add_target(a)
    store.add_target(b)
    with pytest.raises(ValueError, match="already have"):
        store.add_target(new_target(_spec("archive"), "dana", vault, 3.0))
    assert [t.id for t in store.targets()] == [a.id, b.id]
    assert token_of(store.target(a.id), vault) == "secret"  # type: ignore[arg-type]
    assert store.change_target(replace(a, tested_at=5.0, test={"ok": True}))
    assert store.target(a.id).test == {"ok": True}  # type: ignore[union-attr]

    d = Delivery("1" * 32, a.id, "j" * 32, "raw", "dana", "queued", 1.0, next_at=1.0)
    assert store.add_delivery(d)
    assert not store.add_delivery(replace(d, id="2" * 32))  # one per target, job and image
    assert store.add_delivery(replace(d, id="3" * 32, target_id=b.id, created_at=2.0,
                                      next_at=9.0))  # fmt: skip
    assert [x.id for x in store.due(5.0)] == [d.id]
    sent = replace(d, state="sent", next_at=None, files=("in:a",), history=({"ok": True},))
    assert store.change_delivery(sent)
    assert store.delivery(d.id) == sent
    assert [x.id for x in store.deliveries("j" * 32)] == ["3" * 32, d.id]
    assert store.sent_keys(a.id) == {("j" * 32, "raw")}
    assert store.remove_target(a.id)
    assert store.delivery(d.id) is None
    assert not store.remove_target(a.id)
