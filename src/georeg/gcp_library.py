"""The GCP library: ground control points kept per area, to reuse for later images
(Lior, 12 Dec, "for b yes").

Each point records where it is, how it was found (read off an orthophoto, with that
orthophoto's name and accuracy, or surveyed by GNSS), when it was measured and who added
it. The points are kept with the queue: in PostgreSQL, or in memory for a coordinator
without a database. The coordinator's API adds, lists (all of an area's, or those in a
box) and removes them. Proposing them in a new image's footprint, for the operator to
confirm, comes with the review screen (Phase 3).
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Protocol

from pydantic import BaseModel, ConfigDict, Field

from georeg.gcp import Source

if TYPE_CHECKING:
    import pg8000.native

#: An area's name: a site, as the operators call it. Letters, digits, spaces, dots and
#: dashes, starting and ending with a letter or digit (so "a" and "a " are not two areas).
AREA_PATTERN: Final = r"^[\w](?:[\w .-]{0,78}[\w])?$"
AreaName = Annotated[str, Field(pattern=AREA_PATTERN)]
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
    source: Source
    #: One sigma per axis, metres: the orthophoto's accuracy, or the survey's.
    accuracy_m: Annotated[float, Field(gt=0, le=1000, allow_inf_nan=False)]
    #: Which orthophoto or survey it came from.
    source_name: Annotated[str, Field(max_length=200)] = ""
    measured_on: dt.date | None = None
    description: Annotated[str, Field(max_length=500)] = ""


@dataclass(frozen=True, slots=True)
class Kept:
    """A point in the library: ``added_at`` in seconds since the epoch."""

    id: str
    point: LibraryPoint
    added_at: float
    added_by: str


#: (west, south, east, north), WGS 84 degrees.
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
        """See :meth:`GcpLibrary.add`."""
        now = self._wall()
        with self._lock:
            kept = self._kept.setdefault(area, {})
            if len(kept) + len(points) > MAX_PER_AREA:
                raise ValueError(f"an area holds at most {MAX_PER_AREA} points")
            ids = [uuid.uuid4().hex for _ in points]
            for i, p in zip(ids, points, strict=True):
                kept[i] = Kept(i, p, now, by)
            return ids

    def points(self, area: str, box: Box | None = None) -> list[Kept]:
        """See :meth:`GcpLibrary.points`."""
        with self._lock:
            return [k for k in self._kept.get(area, {}).values() if _inside(k.point, box)]

    def areas(self) -> dict[str, int]:
        """See :meth:`GcpLibrary.areas`."""
        with self._lock:
            return {a: len(k) for a, k in self._kept.items() if k}

    def remove(self, area: str, point_id: str) -> bool:
        """See :meth:`GcpLibrary.remove`."""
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
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._db = PgTable(connect, schema, "gcp_library", (_TABLE, _INDEX))
        self._wall = wall

    def add(self, area: str, points: Sequence[LibraryPoint], by: str) -> list[str]:
        """See :meth:`GcpLibrary.add`."""
        ids = [uuid.uuid4().hex for _ in points]
        if not points:
            return ids
        now = self._wall()
        rows = json.dumps([{"id": i, "area": area, "lon": p.lon, "lat": p.lat,
                            "body": p.model_dump(mode="json"), "added_at": now,
                            "added_by": by} for i, p in zip(ids, points, strict=True)])  # fmt: skip
        # One transaction, holding the area's lock: two adds cannot both pass the count.
        with self._db.transaction() as run:
            run(_LOCK, k=f"georeg.gcp_library.{self._db.schema}.{area}")
            [[n]] = run(_COUNT, a=area)
            if n + len(points) > MAX_PER_AREA:
                raise ValueError(f"an area holds at most {MAX_PER_AREA} points")
            run(_INSERT, rows=rows)
        return ids

    def points(self, area: str, box: Box | None = None) -> list[Kept]:
        """See :meth:`GcpLibrary.points`."""
        if box is None:
            rows = self._db.run(_ALL, read=True, a=area)
        else:
            w, s, e, n = box
            rows = self._db.run(_IN_BOX, read=True, a=area, w=w, s=s, e=e, n=n)
        return [Kept(i, LibraryPoint.model_validate(json.loads(b) if isinstance(b, str) else b),
                     t, by) for i, b, t, by in rows]  # fmt: skip

    def areas(self) -> dict[str, int]:
        """See :meth:`GcpLibrary.areas`."""
        return {a: int(n) for a, n in self._db.run(_AREAS, read=True)}

    def remove(self, area: str, point_id: str) -> bool:
        """See :meth:`GcpLibrary.remove`."""
        return bool(self._db.run(_DELETE, a=area, i=point_id))

    def close(self) -> None:
        """Close this thread's connection."""
        self._db.close()


_TABLE = (
    "CREATE TABLE IF NOT EXISTS {t} (seq bigserial PRIMARY KEY, id text UNIQUE NOT NULL, "
    "area text NOT NULL, lon double precision NOT NULL, lat double precision NOT NULL, "
    "body jsonb NOT NULL, added_at double precision NOT NULL, added_by text NOT NULL)"
)
_INDEX = "CREATE INDEX IF NOT EXISTS gcp_library_area ON {t} (area, lon, lat)"
# A lock of the library's own: the queue's advisory locks are single keys (hashtext).
_LOCK = "SELECT pg_advisory_xact_lock(7307, hashtext(:k))"
_COUNT = "SELECT count(*) FROM {t} WHERE area = :a"
_INSERT = (
    "INSERT INTO {t} (id, area, lon, lat, body, added_at, added_by) "
    "SELECT id, area, lon, lat, body, added_at, added_by FROM "
    "jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(id text, area text, "
    "lon double precision, lat double precision, body jsonb, added_at double precision, "
    "added_by text)"
)
_ALL = "SELECT id, body, added_at, added_by FROM {t} WHERE area = :a ORDER BY seq"
_IN_BOX = (
    "SELECT id, body, added_at, added_by FROM {t} WHERE area = :a "
    "AND lon BETWEEN :w AND :e AND lat BETWEEN :s AND :n ORDER BY seq"
)
_AREAS = "SELECT area, count(*) FROM {t} GROUP BY area ORDER BY area"
_DELETE = "DELETE FROM {t} WHERE area = :a AND id = :i RETURNING id"
