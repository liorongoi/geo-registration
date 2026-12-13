"""The AOI library stores: in memory and in the queue's PostgreSQL database."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

import georeg.aoi_library as lib
from georeg.aoi_library import Aoi, AoiLibrary, MemoryAoiLibrary, PostgresAoiLibrary

SQUARE = [[35.2, 31.7], [35.3, 31.7], [35.3, 31.8], [35.2, 31.8], [35.2, 31.7]]


@pytest.fixture(params=["memory", "postgres"])
def library(request: pytest.FixtureRequest) -> Iterator[AoiLibrary]:
    if request.param == "memory":
        yield MemoryAoiLibrary(lambda: 1000.0)
        return
    connect, schema = request.getfixturevalue("pg_schema")
    s = PostgresAoiLibrary(connect, schema, lambda: 1000.0)
    yield s
    s.close()


def _aoi(name: str, *polygons: list[list[float]], **kw: object) -> Aoi:
    return Aoi.model_validate({"name": name, "polygons": [[p] for p in polygons]} | kw)


def test_aois_are_kept_newest_first_and_removed(library: AoiLibrary) -> None:
    old = library.add(_aoi("old town", SQUARE, description="the walls"), "lior")
    new = library.add(_aoi("port", SQUARE, SQUARE, source_crs="EPSG:2039"), "dana")
    kept = library.aois()
    assert [k.id for k in kept] == [new, old]
    assert json.loads(kept[1].json_text)["description"] == "the walls"
    assert json.loads(kept[0].json_text)["source_crs"] == "EPSG:2039"
    newest = json.loads(kept[0].json_text)
    assert (newest["created_by"], newest["created_at"]) == ("dana", 1000.0)
    assert json.loads(kept[0].json_text)["box"] == [35.2, 31.7, 35.3, 31.8]
    assert library.remove(old)
    assert not library.remove(old)
    assert [k.id for k in library.aois()] == [new]


def test_a_full_library_refuses_more(library: AoiLibrary, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lib, "MAX_AOIS", 1)
    library.add(_aoi("a", SQUARE), "lior")
    with pytest.raises(ValueError, match="at most 1 AOIs"):
        library.add(_aoi("b", SQUARE), "lior")


@pytest.mark.parametrize(
    ("polygon", "why"),
    [(SQUARE[:-1], "end where it starts"), (SQUARE[:3], "at least 4"),
     ([[179.0, 0.0], [-179.0, 0.0], [-179.0, 1.0], [179.0, 0.0]], "antimeridian"),
     ([[200.0, 0.0], [1.0, 0.0], [1.0, 1.0], [200.0, 0.0]], "less than or equal to 180")],
)  # fmt: skip
def test_bad_polygons_are_refused(polygon: list[list[float]], why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        _aoi("x", polygon)


def test_names_need_text_and_vertices_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        _aoi(" ", SQUARE)
    monkeypatch.setattr(lib, "MAX_VERTICES", 4)
    with pytest.raises(ValidationError, match="at most 4 vertices"):
        _aoi("x", SQUARE)
