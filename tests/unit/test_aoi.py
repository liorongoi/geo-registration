from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from georeg import aoi as aoi_mod
from georeg.aoi import Aoi, RpcScope
from georeg.geometry.ortho import TargetGrid

#: A 100 x 100 grid of 1-degree pixels in WGS 84: lon 0..100 east, lat 50..-50.
GRID = TargetGrid(CRS.from_epsg(4326), from_origin(0.0, 50.0, 1.0, 1.0), 100, 100)
BOX = Aoi.box(10.0, 0.0, 20.0, 10.0)


def test_scope_values() -> None:
    assert [s.value for s in RpcScope] == ["image", "aoi", "aoi-focus"]


def test_box() -> None:
    assert BOX.bounds() == (10.0, 0.0, 20.0, 10.0)
    assert Aoi.parse("10,0,20,10") == BOX
    for bad in ("20,0,10,10", "10,0,20,0", "0,0,200,10", "nan,0,1,1"):
        with pytest.raises(ValueError, match="AOI box"):
            Aoi.parse(bad)
    with pytest.raises(ValueError, match="four numbers"):
        Aoi.parse("a,b,c,d")


@pytest.mark.parametrize(
    "wrap",
    [
        lambda g: g,
        lambda g: {"type": "Feature", "properties": {}, "geometry": g},
        lambda g: {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": g}]},
    ],
)
def test_read_geojson(tmp_path: Path, wrap: object) -> None:
    path = tmp_path / "aoi.geojson"
    path.write_text(json.dumps(wrap(BOX.geometries[0])))  # type: ignore[operator]
    assert Aoi.parse(str(path)) == BOX


def test_read_multipolygon(tmp_path: Path) -> None:
    ring = BOX.geometries[0]["coordinates"]
    path = tmp_path / "aoi.json"
    path.write_text(json.dumps({"type": "MultiPolygon", "coordinates": [ring, ring]}))
    assert Aoi.read(path).bounds() == (10.0, 0.0, 20.0, 10.0)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ('{"type": "Point", "coordinates": [1, 2]}', "expected a Polygon"),
        ('{"type": "FeatureCollection", "features": []}', "no polygon"),
        ("[1, 2]", "expected a Polygon"),
        ("{not json", "not GeoJSON"),
        (b"\xff\xfe".decode("latin-1"), "not GeoJSON"),
        # Found by fuzzing (tools/fuzz.py): a list where the type goes, features that are
        # not a list, coordinates nested deeper than a MultiPolygon's, and JSON too deep.
        ('{"type": [[[301], [300, 0]]]}', "expected a Polygon"),
        ('{"type": "FeatureCollection", "features": 7}', "must be a list"),
        ('{"type": "Polygon", "coordinates": [[[[[1, 2]]]]]}', "finite \\(lon, lat\\) pairs"),
        ("[" * 100_000, "nested too deeply"),
    ],
)
def test_read_rejects(tmp_path: Path, text: str, match: str) -> None:
    path = tmp_path / "aoi.json"
    path.write_text(text, encoding="latin-1")
    with pytest.raises(ValueError, match=match):
        Aoi.read(path)


def test_read_rejects_large_and_missing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "aoi.json"
    path.write_text(json.dumps(BOX.geometries[0]))
    monkeypatch.setattr(aoi_mod, "MAX_AOI_BYTES", 10)
    with pytest.raises(ValueError, match="over 10 bytes"):
        Aoi.read(path)
    with pytest.raises(ValueError, match="not a file"):
        Aoi.parse(str(tmp_path / "missing.json"))


@pytest.mark.parametrize("coords", [[[[0, 0], [1, "x"], [0, 1]]], [[[0, 0], [1, 1], [0]]], 5])
def test_bounds_rejects_bad_coordinates(coords: object) -> None:
    with pytest.raises(ValueError, match="AOI"):
        Aoi(({"type": "Polygon", "coordinates": coords},))


def test_raster_contains_and_weights() -> None:
    ar = BOX.raster(GRID)
    assert 100 <= ar.inside.sum() <= 144  # 10 x 10 degrees, touched pixels included
    assert ar.width_m == pytest.approx(np.sqrt(ar.inside.sum()))
    x = np.array([15.0, 25.0, 15.0, 500.0])
    y = np.array([5.0, 5.0, -15.0, 5.0])
    np.testing.assert_array_equal(ar.contains(x, y), [True, False, False, False])
    w = ar.weights(x, y, 0.1)
    assert w[0] == 1.0
    assert 0.1 < w[1] < 1.0  # under one AOI width away
    assert w[2] < w[1]  # further away
    assert w[3] == 0.0  # off the grid
    np.testing.assert_array_equal(ar.weights(x, y, 1.0)[:3], 1.0)
    with pytest.raises(ValueError, match="falloff"):
        ar.weights(x, y, 1.5)


def test_raster_covers_only_the_aois_window() -> None:
    ar = BOX.raster(GRID)
    w = ar.window
    assert (w.col_off, w.row_off) == (9, 39)  # a pixel of margin around the box
    assert ar.inside.shape == (w.height, w.width) == (12, 12)
    sub = ar.sub_grid(margin=5)
    assert (sub.width, sub.height) == (22, 22)
    assert ar.sub_grid(margin=1000).width == GRID.width  # clipped to the grid


def test_raster_of_an_aoi_off_the_grid() -> None:
    with pytest.raises(ValueError, match="does not overlap"):
        Aoi.box(150.0, 0.0, 160.0, 10.0).raster(GRID)


def test_weights_on_a_coarsened_grid() -> None:
    """On a large grid the distance is measured coarser, still close to the true one."""
    big = TargetGrid(GRID.crs, from_origin(0.0, 50.0, 0.01, 0.01), 10_000, 10_000)
    ar = BOX.raster(big)
    w = ar.weights([25.0, 15.0], [5.0, 5.0], 0.1)  # 5 degrees east of the AOI
    assert w[1] == 1.0
    assert w[0] == pytest.approx(0.1 ** (5.0 / ar.width_m), rel=0.05)


def test_coordinates_must_be_degrees(tmp_path: Path) -> None:
    """Projected coordinates (metres, say UTM) are refused, once, with the file's name."""
    ring = [[700000, 3500000], [700100, 3500000], [700100, 3500100], [700000, 3500000]]
    path = tmp_path / "utm.json"
    path.write_text(json.dumps({"type": "Polygon", "coordinates": [ring]}))
    with pytest.raises(ValueError, match=r"^AOI: utm.json: coordinates must be \(lon, lat\) in"):
        Aoi.read(path)
