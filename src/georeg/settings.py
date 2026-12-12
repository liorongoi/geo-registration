"""The system's settings: the defaults an administrator sets for every mission.

Changed in the app, through the API's ``/settings`` (Lior, 12 Dec: "a setting option, not
to configure through files"), and kept with the queue, in PostgreSQL, with every change:
who made it and when. The coordinator applies them when a mission is submitted, so the
mission in the queue carries every value it runs with and every worker sees the same
ones; a mission's own value wins. A change applies to the next mission, with no restart.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    import pg8000.native

#: How an orthophoto marks the pixels the image does not cover: a mask (no pixel value is
#: given up) or a no-data value, which some tools expect.
Outside = Literal["mask", "nodata"]
NoData = Annotated[float, Field(allow_inf_nan=False)]
#: The orthophoto's file layout; every one is a GeoTIFF (.tif). A COG has 512-pixel tiles
#: and overviews, for fast viewing over a network; "GeoTIFF" is tiled, with no overviews;
#: "GeoTIFF-striped" is stored in strips of rows, for older tools. Lior, 12 Dec: COG unless
#: asked for otherwise.
OrthoFormat = Literal["COG", "GeoTIFF", "GeoTIFF-striped"]
#: Who changed the settings, shown in their history (a user's name, after sign-in).
ChangedBy = Annotated[str, Field(pattern=r"^[\w][\w .:@+-]{0,199}$")]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OrthoDefaults(_Section):
    outside: Outside = "mask"
    nodata: NoData = 0.0
    format: OrthoFormat = "COG"


class Settings(_Section):
    ortho_export: OrthoDefaults = OrthoDefaults()


@dataclass(frozen=True, slots=True)
class Change:
    at: float  # seconds since the epoch
    by: str
    settings: Settings


class SettingsStore(Protocol):
    def get(self) -> Settings:
        """The settings now: the defaults until someone changes them."""
        ...

    def put(self, settings: Settings, by: str) -> None:
        """Make ``settings`` the settings now, noting ``by`` whom."""
        ...

    def history(self, limit: int = 100) -> list[Change]:
        """The latest changes, newest first."""
        ...


class MemorySettings:
    """Settings for a coordinator without a database: lost with the process."""

    def __init__(self, wall: Callable[[], float] = time.time) -> None:
        self._changes: list[Change] = []
        self._lock = threading.Lock()
        self._wall = wall

    def get(self) -> Settings:
        with self._lock:
            return self._changes[-1].settings if self._changes else Settings()

    def put(self, settings: Settings, by: str) -> None:
        with self._lock:
            self._changes.append(Change(self._wall(), by, settings))

    def history(self, limit: int = 100) -> list[Change]:
        with self._lock:
            return self._changes[::-1][:limit]


class PostgresSettings:
    """Settings kept in the queue's database, in ``<schema>.settings``: one row per change."""

    def __init__(
        self,
        connect: Callable[[], pg8000.native.Connection],
        schema: str,
        wall: Callable[[], float] = time.time,
    ) -> None:
        from georeg.jobs.postgres import quoted_schema  # noqa: PLC0415 (server side only)

        self._connect, self._wall = connect, wall
        quoted = quoted_schema(schema)  # checked: the one name put into the SQL
        self._table = f"{quoted}.settings"
        self._local = threading.local()
        self._run(f"CREATE SCHEMA IF NOT EXISTS {quoted}")
        self._run(_TABLE)

    def _run(self, sql: str, *, read: bool = False, **params: object) -> list[list[Any]]:
        """Run ``sql`` on this thread's connection. A broken one (the database restarted,
        say) is dropped, so the next call opens a new one; a read is tried once more."""
        from pg8000.exceptions import InterfaceError  # noqa: PLC0415 (server side only)

        for attempt in (1, 2):
            conn: pg8000.native.Connection | None = getattr(self._local, "conn", None)
            if conn is None:
                conn = self._local.conn = self._connect()
            try:
                rows: list[list[Any]] | None = conn.run(sql.replace("{t}", self._table),
                                                        **params)  # fmt: skip
            except InterfaceError:
                self.close()
                if not read or attempt == 2:
                    raise
                continue
            return rows or []
        raise AssertionError("unreachable")  # pragma: no cover

    def get(self) -> Settings:
        rows = self._run(_LATEST, read=True)
        return Settings.model_validate_json(rows[0][0]) if rows else Settings()

    def put(self, settings: Settings, by: str) -> None:
        self._run(_INSERT, t=self._wall(), b=by, j=settings.model_dump_json())

    def history(self, limit: int = 100) -> list[Change]:
        rows = self._run(_HISTORY, read=True, n=limit)
        return [Change(t, b, Settings.model_validate_json(j)) for t, b, j in rows]

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            with contextlib.suppress(Exception):  # already broken, perhaps
                conn.close()


_TABLE = (
    "CREATE TABLE IF NOT EXISTS {t} (id bigserial PRIMARY KEY, "
    "changed_at double precision NOT NULL, changed_by text NOT NULL, body text NOT NULL)"
)
_LATEST = "SELECT body FROM {t} ORDER BY id DESC LIMIT 1"
_INSERT = "INSERT INTO {t} (changed_at, changed_by, body) VALUES (:t, :b, :j)"
_HISTORY = "SELECT changed_at, changed_by, body FROM {t} ORDER BY id DESC LIMIT :n"
