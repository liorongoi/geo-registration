"""The system's settings stores: in memory and in the queue's PostgreSQL database."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pg8000.exceptions
import pg8000.native
import pytest

from georeg.localfile import LocalFile
from georeg.settings import LocalSettings, MemorySettings, PostgresSettings, Settings, SettingsStore

Connect = Callable[[], pg8000.native.Connection]


class Wall:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


@pytest.fixture(params=["memory", "file", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[SettingsStore]:
    if request.param == "memory":
        yield MemorySettings(Wall())
        return
    if request.param == "file":
        yield LocalSettings(LocalFile(tmp_path / "s.sqlite3"), Wall())
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresSettings(connect, schema, Wall())
    yield s
    s.close()


def _nodata(value: float) -> Settings:
    return Settings.model_validate({"ortho_export": {"outside": "nodata", "nodata": value}})


def test_settings_start_at_their_defaults_and_keep_every_change(store: SettingsStore) -> None:
    assert store.get() == Settings()
    assert store.history() == []
    store.put(_nodata(0), "lior")
    store.put(_nodata(-9999), "ana")
    assert store.get() == _nodata(-9999)
    changes = store.history()
    assert [(c.by, c.settings.ortho_export.nodata) for c in changes] == [("ana", -9999),
                                                                       ("lior", 0)]  # fmt: skip
    assert changes[0].at > changes[1].at
    assert len(store.history(limit=1)) == 1


def test_settings_outlive_the_coordinator(pg_schema: tuple[Connect, str]) -> None:
    connect, schema = pg_schema
    first = PostgresSettings(connect, schema)
    first.put(_nodata(7), "lior")
    first.close()
    again = PostgresSettings(connect, schema)  # a restart: the table is already there
    assert again.get() == _nodata(7)
    again.close()


def test_a_broken_connection_is_replaced(pg_schema: tuple[Connect, str]) -> None:
    """The database restarted: the next read opens a new connection; a write fails once."""
    connect, schema = pg_schema
    s = PostgresSettings(connect, schema)
    s.put(_nodata(3), "lior")
    for conn in s._db._free:  # as a restart leaves them
        conn.close()
    assert s.get() == _nodata(3)
    for conn in s._db._free:  # as a restart leaves them
        conn.close()
    with pytest.raises(pg8000.exceptions.InterfaceError):
        s.put(_nodata(4), "lior")
    s.put(_nodata(4), "lior")  # on a new connection
    assert s.get() == _nodata(4)
    s.close()
