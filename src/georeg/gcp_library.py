"""The GCP library: ground control points kept per area and reused for later images
(Lior, 12 Dec, "for b yes").

Each point records where it is, how it was found (read off an orthophoto, with that
orthophoto's name and accuracy, or surveyed by GNSS), when it was measured and by whom.
A mission over the area takes the library's points that fall inside an image's footprint.
The points are kept with the queue: in PostgreSQL, or in memory for a coordinator without
a database. The coordinator's API adds, lists and removes them.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from georeg.gcp import Source

if TYPE_CHECKING:
    import pg8000.native

#: An area's name: a site, as the operators call it.
AreaName = Annotated[str, Field(pattern=r"^[\w][\w .-]{0,79}$")]
#: Who added a point (a user's name, after sign-in).
Author = Annotated[str, Field(pattern=r"^[\w][\w .:@+-]{0,199}$")]
#: The most points one request may add, and one area may hold.
MAX_ADD: Final = 10_000
MAX_PER_AREA: Final = 100_000


class LibraryPoint(BaseModel):
    """A point as an operator gives it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Annotated[str, Field(min_length=1, max_length=64)]
    lon: Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)]
    lat: Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)]
    #: Above the ellipsoid, metres; None: the DEM's.
    height: Annotated[float, Field(ge=-500, le=9000, allow_inf_nan=False)] | None = None
    source: Literal["orthophoto", "gnss"]
    #: One sigma per axis, metres: the orthophoto's accuracy, or the survey's.
    accuracy_m: Annotated[float, Field(gt=0, le=1000, allow_inf_nan=False)]
    #: Which orthophoto or survey it came from.
    source_name: Annotated[str, Field(max_length=200)] = ""
    measured_on: dt.date | None = None
    description: Annotated[str, Field(max_length=500)] = ""

    @property
    def kind(self) -> Source:
        return Source(self.source)


@dataclass(frozen=True, slots=True)
class Kept:
    """A point in the library."""

    id: str
    area: str
    point: LibraryPoint
    added_at: float  # seconds since the epoch
    added_by: str


#: (west, south, east, north), degrees.
Box = tuple[float, float, float, float]


class GcpLibrary(Protocol):
    def add(self, area: str, points: Sequence[LibraryPoint], by: str) -> list[str]:
        """Add ``points`` to ``area``; their ids. ValueError past :data:`MAX_PER_AREA`."""
        ...

    def points(self, area: str, box: Box | None = None) -> list[Kept]:
        """The area's points (inside ``box``, if given), oldest first."""
        ...

    def areas(self) -> dict[str, int]:
        """Each area and how many points it holds."""
        ...

    def remove(self, area: str, point_id: str) -> bool:
        """Remove a point; whether it was there."""
        ...


def _inside(p: LibraryPoint, box: Box | None) -> bool:
    return box is None or (box[0] <= p.lon <= box[2] and box[1] <= p.lat <= box[3])


class MemoryGcpLibrary:
    """A library for a coordinator without a database: lost with the process."""

    def __init__(self, wall: Callable[[], float] = time.time) -> None:
        self._kept: dict[str, dict[str, Kept]] = {}
        self._lock = threading.Lock()
        self._wall = wall

    def add(self, area: str, points: Sequence[LibraryPoint], by: str) -> list[str]:
        now = self._wall()
        with self._lock:
            kept = self._kept.setdefault(area, {})
            if len(kept) + len(points) > MAX_PER_AREA:
                raise ValueError(f"an area holds at most {MAX_PER_AREA} points")
            ids = [uuid.uuid4().hex for _ in points]
            for i, p in zip(ids, points, strict=True):
                kept[i] = Kept(i, area, p, now, by)
            return ids

    def points(self, area: str, box: Box | None = None) -> list[Kept]:
        with self._lock:
            return [k for k in self._kept.get(area, {}).values() if _inside(k.point, box)]

    def areas(self) -> dict[str, int]:
        with self._lock:
            return {a: len(k) for a, k in self._kept.items() if k}

    def remove(self, area: str, point_id: str) -> bool:
        with self._lock:
            return self._kept.get(area, {}).pop(point_id, None) is not None


class PostgresGcpLibrary:
    """The library in the queue's database, ``<schema>.gcp_library``: one row per point."""

    def __init__(
        self,
        connect: Callable[[], pg8000.native.Connection],
        schema: str,
        wall: Callable[[], float] = time.time,
    ) -> None:
        from georeg.jobs.postgres import quoted_schema  # noqa: PLC0415 (server side only)

        self._connect, self._wall = connect, wall
        quoted = quoted_schema(schema)  # checked: the one name put into the SQL
        self._table = f"{quoted}.gcp_library"
        self._local = threading.local()
        self._run(f"CREATE SCHEMA IF NOT EXISTS {quoted}")
        self._run(_TABLE)
        self._run(_INDEX)

    def _run(self, sql: str, *, read: bool = False, **params: object) -> list[list[Any]]:
        """Run ``sql`` on this thread's connection; a broken one is dropped (a read is
        tried once more), as :class:`georeg.settings.PostgresSettings` does."""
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

    def add(self, area: str, points: Sequence[LibraryPoint], by: str) -> list[str]:
        ids = [uuid.uuid4().hex for _ in points]
        if not points:
            return ids
        now = self._wall()
        rows = [[i, area, p.lon, p.lat, p.model_dump_json(), now, by]
                for i, p in zip(ids, points, strict=True)]  # fmt: skip
        # One transaction, holding the area's lock: two adds cannot both pass the count.
        self._run("BEGIN")
        try:
            self._run(_LOCK, a=area)
            [[n]] = self._run(_COUNT, a=area)
            if n + len(points) > MAX_PER_AREA:
                raise ValueError(f"an area holds at most {MAX_PER_AREA} points")
            self._run(_INSERT, rows=_jsonb_rows(rows))
        except BaseException:
            with contextlib.suppress(Exception):
                self._run("ROLLBACK")
            raise
        self._run("COMMIT")
        return ids

    def points(self, area: str, box: Box | None = None) -> list[Kept]:
        if box is None:
            rows = self._run(_ALL, read=True, a=area)
        else:
            rows = self._run(_IN_BOX, read=True, a=area, w=box[0], s=box[1], e=box[2],
                             n=box[3])  # fmt: skip
        return [Kept(i, area, LibraryPoint.model_validate_json(b), t, by)
                for i, b, t, by in rows]  # fmt: skip

    def areas(self) -> dict[str, int]:
        return {a: int(n) for a, n in self._run(_AREAS, read=True)}

    def remove(self, area: str, point_id: str) -> bool:
        return bool(self._run(_DELETE, a=area, i=point_id))

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            with contextlib.suppress(Exception):  # already broken, perhaps
                conn.close()


def _jsonb_rows(rows: list[list[object]]) -> str:
    import json  # noqa: PLC0415

    keys = ("id", "area", "lon", "lat", "body", "added_at", "added_by")
    return json.dumps([dict(zip(keys, r, strict=True)) for r in rows])


_TABLE = (
    "CREATE TABLE IF NOT EXISTS {t} (id text PRIMARY KEY, area text NOT NULL, "
    "lon double precision NOT NULL, lat double precision NOT NULL, body text NOT NULL, "
    "added_at double precision NOT NULL, added_by text NOT NULL, seq bigserial)"
)
_INDEX = "CREATE INDEX IF NOT EXISTS gcp_library_area ON {t} (area, lon, lat)"
_LOCK = "SELECT pg_advisory_xact_lock(hashtext(:a))"
_COUNT = "SELECT count(*) FROM {t} WHERE area = :a"
_INSERT = (
    "INSERT INTO {t} (id, area, lon, lat, body, added_at, added_by) "
    "SELECT id, area, lon, lat, body, added_at, added_by FROM "
    "jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(id text, area text, "
    "lon double precision, lat double precision, body text, added_at double precision, "
    "added_by text)"
)
_ALL = "SELECT id, body, added_at, added_by FROM {t} WHERE area = :a ORDER BY seq"
_IN_BOX = (
    "SELECT id, body, added_at, added_by FROM {t} WHERE area = :a "
    "AND lon BETWEEN :w AND :e AND lat BETWEEN :s AND :n ORDER BY seq"
)
_AREAS = "SELECT area, count(*) FROM {t} GROUP BY area ORDER BY area"
_DELETE = "DELETE FROM {t} WHERE area = :a AND id = :i RETURNING id"
