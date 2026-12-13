"""Library points proposed in a new image, and the GCP file written for the operator."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from georeg.coordinator import api
from georeg.gcp import parse_gcps
from georeg.gcp_library import Kept, LibraryPoint, MemoryGcpLibrary
from georeg.gcp_proposals import (
    NeedsDemError,
    footprint_box,
    image_proposals,
    proposals_csv,
    propose,
)
from georeg.geometry.synthetic import SMALL_SCENE, flat_heights, open_rpc_image, scene_model
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots

MODEL = scene_model(scene=SMALL_SCENE)
SIZE = (1000, 1000)
H = MODEL.height_off + 120.0
#: Flat terrain at the model's height offset, under the whole scene.
DEM = flat_heights(MODEL)


def _ground(line: float, samp: float, height: float) -> tuple[float, float]:
    g = MODEL.image_to_ground([line], [samp], [height])
    return float(g.lon[0]), float(g.lat[0])


def _point(
    name: str, line: float, samp: float, height: float | None = H, **kw: object
) -> LibraryPoint:
    lon, lat = _ground(line, samp, MODEL.height_off if height is None else height)
    base: dict[str, object] = {"name": name, "lon": lon, "lat": lat, "height": height,
                               "source": "gnss", "accuracy_m": 0.05}  # fmt: skip
    return LibraryPoint.model_validate(base | kw)


def _kept(*points: LibraryPoint) -> list[Kept]:
    return [Kept(f"{i:032x}", p, 0.0, "lior") for i, p in enumerate(points)]


@pytest.fixture
def scene(tmp_path: Path) -> Path:
    path = tmp_path / "scene.tif"
    open_rpc_image(path, MODEL, np.zeros((1, *SIZE), np.uint8)).close()
    return path


def test_points_in_the_image_are_proposed_where_its_rpc_puts_them() -> None:
    kept = _kept(_point("a", 100.0, 200.0), _point("off", 100.0, 1400.0),
                 _point("b", 900.5, 10.25, height=None))  # fmt: skip
    with pytest.raises(NeedsDemError, match="1 library points here have no height"):
        propose(kept, MODEL, SIZE)
    found = propose(kept, MODEL, SIZE, DEM)
    assert [p.kept.point.name for p in found] == ["a", "b"]
    assert [v for p in found for v in (p.line, p.sample)] == pytest.approx(
        [100.0, 200.0, 900.5, 10.25], abs=1e-6
    )
    assert [(p.height, p.own_height) for p in found] == [(H, True), (MODEL.height_off, False)]
    assert propose([], MODEL, SIZE) == []


@settings(max_examples=30, deadline=None)
@given(st.floats(-0.5, 999.5), st.floats(-0.5, 999.5), st.floats(-500.0, 500.0))
def test_any_point_seen_in_the_image_is_proposed(line: float, samp: float, dh: float) -> None:
    point = _point("p", line, samp, MODEL.height_off + dh)
    w, s, e, n = footprint_box(MODEL, SIZE)  # the box covers the whole of the edge pixels
    assert w - 1e-9 <= point.lon <= e + 1e-9
    assert s - 1e-9 <= point.lat <= n + 1e-9
    found = propose(_kept(point), MODEL, SIZE)
    if max(abs(line - 499.5), abs(samp - 499.5)) < 499.999:  # clear of rounding at the edge
        [p] = found
        assert (p.line, p.sample) == pytest.approx((line, samp), abs=1e-5)


def test_points_outside_the_rpcs_heights_or_across_the_antimeridian_are_left_out() -> None:
    top = MODEL.height_off + MODEL.height_scale
    kept = _kept(_point("in", 500.0, 500.0, top), _point("above", 500.0, 500.0, top + 1.0))
    assert [p.kept.point.name for p in propose(kept, MODEL, SIZE)] == ["in"]
    fiji = scene_model(scene=SMALL_SCENE | {"lon_off": 179.999})
    with pytest.raises(ValueError, match="antimeridian"):
        footprint_box(fiji, SIZE)


def _write_dem(path: Path) -> Path:
    grid = DEM.grid
    with rasterio.open(path, "w", driver="GTiff", width=grid.values.shape[1],
                       height=grid.values.shape[0], count=1, dtype="float32", crs="EPSG:4326",
                       transform=grid.transform) as dst:  # fmt: skip
        dst.write(grid.values, 1)
    return path


def test_the_library_is_searched_in_the_images_footprint(scene: Path) -> None:
    library = MemoryGcpLibrary()
    library.add("crau", [_point("a", 10.0, 20.0), _point("b", 500.0, 500.0)], "lior")
    library.add("crau", [_point("c", 700.0, 300.0, height=None)], "lior")
    with pytest.raises(NeedsDemError):
        image_proposals(library, "crau", scene)
    found = image_proposals(library, "crau", scene, [_write_dem(scene.parent / "dem.tif")])
    assert [p.kept.point.name for p in found] == ["a", "b", "c"]
    assert (found[2].line, found[2].sample) == pytest.approx((700.0, 300.0), abs=1e-3)
    library = MemoryGcpLibrary()
    library.add("crau", [_point("a", 10.0, 20.0), _point("b", 500.0, 500.0)], "lior")
    library.add("crau", [_point("far", 10.0, 20.0).model_copy(update={"lon": 0.0})], "lior")
    library.add("other", [_point("c", 30.0, 40.0)], "lior")
    assert [p.kept.point.name for p in image_proposals(library, "crau", scene)] == ["a", "b"]


def test_the_gcp_file_reads_back_as_the_proposals() -> None:
    kept = _kept(_point("a", 100.0, 200.0, source="orthophoto", accuracy_m=1.5,
                        source_name="ortho 2024"),
                 _point("dup", 300.0, 300.0), _point("dup ", 400.0, 400.0),
                 _point("=cmd", 500.0, 500.0, height=None))  # fmt: skip
    text = proposals_csv(propose(kept, MODEL, SIZE, DEM), "img 1")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert [r["id"] for r in rows] == ["a", f"dup {kept[1].id}", f"dup {kept[2].id}",
                                       "'=cmd"]  # fmt: skip
    assert rows[3]["height"] == ""
    assert rows[0]["source_name"] == "ortho 2024"
    gcps = parse_gcps(rows, ["img 1"])["img 1"]
    assert gcps.line == pytest.approx([100.0, 300.0, 400.0, 500.0], abs=0.01)
    assert gcps.samp == pytest.approx([200.0, 300.0, 400.0, 500.0], abs=0.01)
    assert gcps.has_control
    assert not gcps.check.any()
    assert np.isnan(gcps.height[3])
    assert gcps.sigma_m[0] == 1.5


def test_proposals_through_the_api(scene: Path) -> None:
    library = MemoryGcpLibrary()
    [pid] = library.add("crau", [_point("a", 10.0, 20.0)], "lior")
    roots = StorageRoots({"inputs": scene.parent})
    client = TestClient(api.create_app(MemoryOrchestrator(), roots, library=library),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    r = client.get("/gcp-library/crau/proposals", params={"image": "inputs:scene.tif"})
    assert r.status_code == 200
    [p] = r.json()
    assert (p["id"], p["name"], p["own_height"]) == (pid, "a", True)
    assert (p["line"], p["sample"]) == pytest.approx((10.0, 20.0), abs=1e-6)
    r = client.get("/gcp-library/crau/proposals", params={"image": "inputs:scene.tif",
                                                          "csv": "scene"})  # fmt: skip
    assert r.headers["content-type"].startswith("text/csv")
    assert r.text.splitlines()[1].startswith("a,scene,10.00,20.00,")
    (scene.parent / "notes.txt").write_text("not an image")
    r = client.get("/gcp-library/crau/proposals", params={"image": "inputs:notes.txt"})
    assert str(scene.parent) not in r.text  # no folder of this machine in the reply
    for image, code in (("inputs:missing.tif", 404), ("nowhere:scene.tif", 422),
                        ("inputs:../x.tif", 422), ("inputs:notes.txt", 422)):  # fmt: skip
        assert (
            client.get("/gcp-library/crau/proposals", params={"image": image}).status_code == code
        )
    bad_name = {"image": "inputs:scene.tif", "csv": "=x"}
    assert client.get("/gcp-library/crau/proposals", params=bad_name).status_code == 422
    library.add("crau", [_point("b", 600.0, 600.0, height=None)], "lior")
    r = client.get("/gcp-library/crau/proposals", params={"image": "inputs:scene.tif"})
    assert r.status_code == 422
    assert "give the DEM" in r.text
    _write_dem(scene.parent / "dem.tif")
    with_dem = {"image": "inputs:scene.tif", "dem": ["inputs:dem.tif"]}
    r = client.get("/gcp-library/crau/proposals", params=with_dem)
    assert [(p["name"], p["own_height"]) for p in r.json()] == [("a", True), ("b", False)]
    for bad, code in (({"dem": ["inputs:none.tif"]}, 404), ({"dem": ["inputs:notes.txt"]}, 422),
                      ({"dem": ["inputs:dem.tif"], "geoid": "inputs:none.tif"}, 404)):  # fmt: skip
        params = {"image": "inputs:scene.tif"} | bad
        assert client.get("/gcp-library/crau/proposals", params=params).status_code == code


def test_an_image_whose_corners_do_not_project_is_refused() -> None:
    with pytest.raises(ValueError, match="do not project"):
        footprint_box(MODEL, (100_000, 100_000))


def test_long_names_held_twice_still_read_back() -> None:
    long = "=" + "n" * 63
    kept = _kept(_point(long, 10.0, 10.0), _point(long, 20.0, 20.0), _point(long[1:], 30.0, 30.0))
    rows = list(csv.DictReader(io.StringIO(proposals_csv(propose(kept, MODEL, SIZE), "i"))))
    assert all(len(r["id"]) <= 64 for r in rows)
    assert parse_gcps(rows, ["i"])["i"].count == 3
