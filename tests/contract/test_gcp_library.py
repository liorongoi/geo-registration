"""The GCP library stores: in memory and in the queue's PostgreSQL database."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterator

import pg8000.native
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import georeg.gcp_library as lib
from georeg.gcp_library import GcpLibrary, LibraryPoint, MemoryGcpLibrary, PostgresGcpLibrary

Connect = Callable[[], pg8000.native.Connection]


@pytest.fixture(params=["memory", "postgres"])
def library(request: pytest.FixtureRequest) -> Iterator[GcpLibrary]:
    if request.param == "memory":
        yield MemoryGcpLibrary(lambda: 1000.0)
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresGcpLibrary(connect, schema, lambda: 1000.0)
    yield s
    s.close()


def _point(name: str, lon: float, lat: float, **kw: object) -> LibraryPoint:
    base: dict[str, object] = {"name": name, "lon": lon, "lat": lat, "source": "gnss",
                               "accuracy_m": 0.05}  # fmt: skip
    return LibraryPoint.model_validate(base | kw)


def test_points_are_kept_per_area_and_found_in_a_box(library: GcpLibrary) -> None:
    survey = _point("bm1", 35.21, 31.77, height=412.5, source_name="survey 2026-03",
                    measured_on=dt.date(2026, 3, 4))  # fmt: skip
    ids = library.add("jerusalem", [survey, _point("bm2", 35.30, 31.80)], "lior")
    library.add("haifa", [_point("x", 35.0, 32.8, source="orthophoto", accuracy_m=1.5)], "ana")
    assert library.areas() == {"haifa": 1, "jerusalem": 2}
    kept = library.points("jerusalem")
    assert [k.id for k in kept] == ids
    assert kept[0].point == survey
    assert (kept[0].area, kept[0].added_by, kept[0].added_at) == ("jerusalem", "lior", 1000.0)
    inside = library.points("jerusalem", (35.2, 31.7, 35.25, 31.78))
    assert [k.point.name for k in inside] == ["bm1"]
    assert library.points("nowhere") == []
    assert library.remove("jerusalem", ids[0])
    assert not library.remove("jerusalem", ids[0])
    assert not library.remove("haifa", ids[1])  # another area's point
    assert [k.point.name for k in library.points("jerusalem")] == ["bm2"]


def test_an_area_has_a_limit(library: GcpLibrary, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lib, "MAX_PER_AREA", 3)
    library.add("a", [_point("1", 0, 0), _point("2", 0, 0)], "lior")
    with pytest.raises(ValueError, match="at most 3 points"):
        library.add("a", [_point("3", 0, 0), _point("4", 0, 0)], "lior")
    assert library.areas() == {"a": 2}  # nothing of the refused add is kept
    library.add("b", [_point("3", 0, 0), _point("4", 0, 0)], "lior")  # per area


def test_the_library_outlives_the_coordinator(pg_schema: tuple[Connect, str]) -> None:
    connect, schema = pg_schema
    first = PostgresGcpLibrary(connect, schema)
    first.add("a", [_point("p", 1.0, 2.0)], "lior")
    first.close()
    again = PostgresGcpLibrary(connect, schema)  # a restart: the table is already there
    assert [k.point.name for k in again.points("a")] == ["p"]
    again.close()


@settings(
    max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(st.lists(st.tuples(st.floats(-180, 180), st.floats(-90, 90)), max_size=20),
       st.tuples(st.floats(-180, 180), st.floats(-180, 180), st.floats(-90, 90),
                 st.floats(-90, 90)))  # fmt: skip
def test_a_box_finds_exactly_the_points_inside(
    library: GcpLibrary,
    where: list[tuple[float, float]],
    box: tuple[float, float, float, float],
) -> None:
    w, e = sorted(box[:2])
    s, n = sorted(box[2:])
    area = f"prop{len(library.areas())}"
    ids = library.add(area, [_point(str(k), lo, la) for k, (lo, la) in enumerate(where)], "t")
    want = [i for i, (lo, la) in zip(ids, where, strict=True) if w <= lo <= e and s <= la <= n]
    assert [k.id for k in library.points(area, (w, s, e, n))] == want
