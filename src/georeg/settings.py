"""The system's settings: the defaults an administrator sets for every mission.

Changed in the app, through the API's ``/settings`` (Lior, 12 Dec: "a setting option, not
to configure through files"), and kept with the queue, in PostgreSQL, with every change:
who made it and when. The coordinator applies them when a mission is submitted, so the
mission in the queue carries every value it runs with and every worker sees the same
ones; a mission's own value wins. A change applies to the next mission, with no restart.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Literal, Protocol

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from georeg.jobs.storage import normalize
from georeg.localfile import LocalFile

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
#: Where a mission that names no DEM tiles gets its heights online: Copernicus DEM GLO-30
#: (georeg.connectors.online_heights).
HeightSourceName = Literal["glo30"]
#: Who changed the settings, shown in their history (a user's name, after sign-in).
ChangedBy = Annotated[str, Field(pattern=r"^[\w][\w .:@+-]{0,199}$")]


#: The changes a coordinator without a database keeps.
MAX_LOCAL_CHANGES: Final = 1000


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OrthoDefaults(_Section):
    outside: Outside = "mask"
    nodata: NoData = 0.0
    format: OrthoFormat = "COG"


def _unset(value: object) -> bool:
    return value is None


class Settings(_Section):
    ortho_export: OrthoDefaults = OrthoDefaults()
    #: The stored folder that orthophotos fetched from map services go to, chosen in the
    #: app (georeg.coordinator.references); ``serve --reference-cache`` goes before it.
    reference_folder: Annotated[str, AfterValidator(normalize)] | None = None
    #: None: heights are never fetched online; an administrator turns it on in the app.
    #: Left out while None, so a coordinator of the version before can read the settings.
    height_source: Annotated[HeightSourceName | None, Field(exclude_if=_unset)] = None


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
        latest = self.history(1)
        return latest[0].settings if latest else Settings()

    def put(self, settings: Settings, by: str) -> None:
        with self._lock:
            self._changes.append(Change(self._wall(), by, settings))

    def history(self, limit: int = 100) -> list[Change]:
        with self._lock:
            return self._changes[::-1][:limit]


class LocalSettings(MemorySettings):
    """Settings for a coordinator without a database, in its own file."""

    def __init__(self, file: LocalFile, wall: Callable[[], float] = time.time) -> None:
        super().__init__(wall)
        self._file = file

    def put(self, settings: Settings, by: str) -> None:
        with self._file.rows("settings", write=True) as rows:
            rows.append({"at": self._wall(), "by": by, "settings": settings.model_dump()})
            del rows[:-MAX_LOCAL_CHANGES]

    def history(self, limit: int = 100) -> list[Change]:
        with self._file.rows("settings") as rows:
            return [Change(r["at"], r["by"], Settings.model_validate(r["settings"]))
                    for r in rows[::-1][:limit]]  # fmt: skip


class PostgresSettings:
    """Settings kept in the queue's database, in ``<schema>.settings``: one row per change."""

    def __init__(
        self,
        connect: Callable[[], pg8000.native.Connection],
        schema: str,
        wall: Callable[[], float] = time.time,
    ) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._db = PgTable(connect, schema, "settings", (_TABLE,))
        self._wall = wall

    def get(self) -> Settings:
        rows = self._db.run(_LATEST, read=True)
        return Settings.model_validate_json(rows[0][0]) if rows else Settings()

    def put(self, settings: Settings, by: str) -> None:
        self._db.run(_INSERT, t=self._wall(), b=by, j=settings.model_dump_json())

    def history(self, limit: int = 100) -> list[Change]:
        rows = self._db.run(_HISTORY, read=True, n=limit)
        return [Change(t, b, Settings.model_validate_json(j)) for t, b, j in rows]

    def close(self) -> None:
        self._db.close()


_TABLE = (
    "CREATE TABLE IF NOT EXISTS {t} (id bigserial PRIMARY KEY, "
    "changed_at double precision NOT NULL, changed_by text NOT NULL, body text NOT NULL)"
)
_LATEST = "SELECT body FROM {t} ORDER BY id DESC LIMIT 1"
_INSERT = "INSERT INTO {t} (changed_at, changed_by, body) VALUES (:t, :b, :j)"
_HISTORY = "SELECT changed_at, changed_by, body FROM {t} ORDER BY id DESC LIMIT :n"
