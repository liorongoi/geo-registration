"""The AOI library (SRS FR-AOI-012 to 014): areas of interest kept for every user to pick
again, each with its name, owner, polygons and creation date.

An AOI is one or more polygons in WGS 84 (EPSG:4326, FR-CRS-002), as GeoJSON
MultiPolygon coordinates: ``[[[ring], [hole], ...], ...]`` with each ring a closed list of
``[longitude, latitude]``. It is kept with the queue: in PostgreSQL, or in memory for a
coordinator without a database, as the GCP library is (:mod:`georeg.gcp_library`).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    import pg8000.native

#: The most vertices one AOI may hold, all its rings together (a detailed district).
MAX_VERTICES: Final = 20_000
#: The most AOIs the library keeps.
MAX_AOIS: Final = 10_000

Position = tuple[
    Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)],
    Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)],
]
Ring = Annotated[list[Position], Field(min_length=4)]
#: (west, south, east, north), WGS 84 degrees.
Box = tuple[float, float, float, float]


class Aoi(BaseModel):
    """An AOI as a user saves it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Annotated[str, Field(min_length=1, max_length=100, pattern=r"^\S(?:.*\S)?$")]
    description: Annotated[str, Field(max_length=500)] = ""
    #: GeoJSON MultiPolygon coordinates: polygons of an outer ring and its holes.
    polygons: Annotated[list[Annotated[list[Ring], Field(min_length=1)]],
                        Field(min_length=1, max_length=100)]  # fmt: skip
    #: The CRS the AOI was imported from, shown to the user (FR-CRS-002); its polygons
    #: are always in WGS 84.
    source_crs: Annotated[str, Field(max_length=100)] = "EPSG:4326"

    @model_validator(mode="after")
    def _check(self) -> Self:
        rings = [r for p in self.polygons for r in p]
        if sum(len(r) for r in rings) > MAX_VERTICES:
            raise ValueError(f"an AOI holds at most {MAX_VERTICES} vertices")
        if any(r[0] != r[-1] for r in rings):
            raise ValueError("each ring must end where it starts")
        lons = [x for r in rings for x, _ in r]
        if max(lons) - min(lons) > 180:
            raise ValueError("AOIs across the antimeridian are not handled yet")
        return self

    def box(self) -> Box:
        """Its bounding box."""
        lons = [x for p in self.polygons for r in p for x, _ in r]
        lats = [y for p in self.polygons for r in p for _, y in r]
        return min(lons), min(lats), max(lons), max(lats)


@dataclass(frozen=True, slots=True)
class KeptAoi:
    """An AOI in the library: ``body`` is the AOI and its ``box`` as JSON text, checked when
    it was added and served as kept, so a later, stricter limit hides no saved AOI and a
    listing neither re-validates nor re-encodes the polygons (coordinator.list_aois);
    ``created_at`` in seconds since the epoch."""

    id: str
    body: str
    created_at: float
    created_by: str

    def json_text(self) -> str:
        """The AOI as the API gives it: one JSON object."""
        head = json.dumps({"id": self.id, "created_at": self.created_at,
                           "created_by": self.created_by})  # fmt: skip
        return f"{head[:-1]},{self.body[1:]}"


def _body(aoi: Aoi) -> str:
    return json.dumps({**aoi.model_dump(mode="json"), "box": aoi.box()}, separators=(",", ":"))


class AoiLibrary(Protocol):
    def add(self, aoi: Aoi, by: str) -> str:
        """Keep ``aoi``; its id. ValueError past :data:`MAX_AOIS`."""
        ...

    def aois(self) -> list[KeptAoi]:
        """Every AOI, newest first."""
        ...

    def remove(self, aoi_id: str) -> bool:
        """Remove an AOI; whether it was there."""
        ...


class MemoryAoiLibrary:
    """A library for a coordinator without a database: lost with the process."""

    def __init__(self, wall: Callable[[], float] = time.time) -> None:
        self._kept: dict[str, KeptAoi] = {}
        self._lock = threading.Lock()
        self._wall = wall

    def add(self, aoi: Aoi, by: str) -> str:
        """See :meth:`AoiLibrary.add`."""
        with self._lock:
            if len(self._kept) >= MAX_AOIS:
                raise ValueError(f"the library holds at most {MAX_AOIS} AOIs")
            i = uuid.uuid4().hex
            self._kept[i] = KeptAoi(i, _body(aoi), self._wall(), by)
            return i

    def aois(self) -> list[KeptAoi]:
        """See :meth:`AoiLibrary.aois`."""
        with self._lock:
            return list(reversed(self._kept.values()))

    def remove(self, aoi_id: str) -> bool:
        """See :meth:`AoiLibrary.remove`."""
        with self._lock:
            return self._kept.pop(aoi_id, None) is not None


class PostgresAoiLibrary:
    """The library in the queue's database, ``<schema>.aoi_library``: one row per AOI."""

    def __init__(
        self,
        connect: Callable[[], pg8000.native.Connection],
        schema: str,
        wall: Callable[[], float] = time.time,
    ) -> None:
        from georeg.pgstore import PgTable  # noqa: PLC0415 (server side only)

        self._db = PgTable(connect, schema, "aoi_library", (_TABLE,))
        self._wall = wall

    def add(self, aoi: Aoi, by: str) -> str:
        """See :meth:`AoiLibrary.add`."""
        i = uuid.uuid4().hex
        with self._db.transaction() as run:
            run(_LOCK, k=f"georeg.aoi_library.{self._db.schema}")
            [[n]] = run(_COUNT)
            if n >= MAX_AOIS:
                raise ValueError(f"the library holds at most {MAX_AOIS} AOIs")
            run(_INSERT, i=i, b=_body(aoi), t=self._wall(), by=by)
        return i

    def aois(self) -> list[KeptAoi]:
        """See :meth:`AoiLibrary.aois`."""
        return [KeptAoi(*row) for row in self._db.run(_ALL, read=True)]

    def remove(self, aoi_id: str) -> bool:
        """See :meth:`AoiLibrary.remove`."""
        return bool(self._db.run(_DELETE, i=aoi_id))

    def close(self) -> None:
        """Close this thread's connection."""
        self._db.close()


_TABLE = (
    "CREATE TABLE IF NOT EXISTS {t} (seq bigserial PRIMARY KEY, id text UNIQUE NOT NULL, "
    "body jsonb NOT NULL, created_at double precision NOT NULL, created_by text NOT NULL)"
)
_LOCK = "SELECT pg_advisory_xact_lock(7308, hashtext(:k))"
_COUNT = "SELECT count(*) FROM {t}"
_INSERT = (
    "INSERT INTO {t} (id, body, created_at, created_by) VALUES (:i, CAST(:b AS jsonb), :t, :by)"
)
_ALL = "SELECT id, body::text, created_at, created_by FROM {t} ORDER BY seq DESC"
_DELETE = "DELETE FROM {t} WHERE id = :i RETURNING id"
