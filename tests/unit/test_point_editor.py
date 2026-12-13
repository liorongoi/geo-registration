"""The point editor's server side: image and orthophoto chips, locating a ground point in an
image, and the mission's GCP file (georeg.coordinator.chips, georeg.coordinator.gcp_files)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.transform import from_origin

from georeg.audit import MemoryAuditLog
from georeg.coordinator import api, chips
from georeg.coordinator.gcp_files import GcpRow, gcp_csv, load, save
from georeg.gcp import read_gcps
from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots

MODEL = scene_model(scene=SMALL_SCENE)
SIZE = (400, 600)


@pytest.fixture
def share(tmp_path: Path) -> Path:
    ramp = (np.arange(SIZE[0])[:, None] + np.arange(SIZE[1])[None, :]) % 256
    open_rpc_image(tmp_path / "raw.tif", MODEL, ramp[None].astype(np.uint8)).close()
    with rasterio.open(tmp_path / "ortho.tif", "w", driver="GTiff", width=200, height=200,
                       count=3, dtype="uint8", crs="EPSG:32636",
                       transform=from_origin(700000.0, 3520000.0, 0.5, 0.5)) as dst:  # fmt: skip
        dst.write(np.full((3, 200, 200), 120, np.uint8))
    (tmp_path / "gcps").mkdir()
    return tmp_path


@pytest.fixture
def client(share: Path) -> TestClient:
    return TestClient(api.create_app(MemoryOrchestrator(), StorageRoots({"in": share}),
                                     audit=MemoryAuditLog()),
                      base_url="http://127.0.0.1:8000")  # fmt: skip


def _png(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def test_an_image_chip_is_centred_and_says_where_its_pixels_are(share: Path) -> None:
    chip = chips.image_chip(share / "raw.tif", 100.0, 200.0, 64, 2.0)
    assert _png(chip.png).size == (64, 64)
    assert chip.origin == (100.0 - 64, 200.0 - 64, 2.0)  # 64 screen px are 128 file px


def test_an_ortho_chip_gives_its_corners_in_wgs84(share: Path) -> None:
    [lon], [lat] = rasterio.warp.transform("EPSG:32636", "EPSG:4326", [700050.0], [3519950.0])
    chip = chips.ortho_chip(share / "ortho.tif", lon, lat, 64, 1.0)
    image = _png(chip.png)
    assert image.size == (64, 64)
    assert image.mode == "RGB"
    corners = np.array(chip.corners)
    assert corners.shape == (4, 2)
    centre = corners.mean(axis=0)
    np.testing.assert_allclose(centre, (lon, lat), atol=1e-7)  # 64 px of 0.5 m about it


def test_locate_puts_a_ground_point_where_the_rpc_sees_it(share: Path) -> None:
    g = MODEL.image_to_ground(150.0, 250.0, MODEL.height_off)
    line, sample = chips.locate(share / "raw.tif", float(g.lon), float(g.lat))
    assert (line, sample) == pytest.approx((150.0, 250.0), abs=1e-6)


def test_chips_and_locate_through_the_api(client: TestClient, share: Path) -> None:
    r = client.get("/chips/image", params={"path": "in:raw.tif", "line": 10, "sample": 20,
                                           "size": 128, "zoom": 0.5})  # fmt: skip
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["x-chip-origin"] == "-22.0,-12.0,0.5"
    r = client.get("/chips/ortho", params={"path": "in:ortho.tif", "lon": 32.1, "lat": 31.8})
    assert r.status_code == 200
    assert len(r.headers["x-chip-corners"].split(";")) == 4
    g = MODEL.image_to_ground(50.0, 60.0, MODEL.height_off)
    r = client.get("/locate", params={"path": "in:raw.tif", "lon": float(g.lon),
                                      "lat": float(g.lat)})  # fmt: skip
    assert r.json() == pytest.approx({"line": 50.0, "sample": 60.0}, abs=1e-6)
    # Refusals name the file, never this machine's folders.
    for url, params in [("/chips/ortho", {"path": "in:raw.tif", "lon": 1, "lat": 1}),
                        ("/locate", {"path": "in:ortho.tif", "lon": 1, "lat": 1}),
                        ("/chips/image", {"path": "in:gcps", "line": 1, "sample": 1})]:  # fmt: skip
        r = client.get(url, params=params)
        assert r.status_code in {404, 422}
        assert str(share) not in r.text
    assert client.get("/chips/image", params={"path": "in:raw.tif", "line": 1, "sample": 1,
                                              "size": 4096}).status_code == 422  # fmt: skip
    assert client.get("/chips/image", params={"path": "in:../raw.tif", "line": 1,
                                              "sample": 1}).status_code == 422  # fmt: skip


def _row(pid: str, **kw: object) -> GcpRow:
    values: dict[str, object] = {"id": pid, "image": "raw", "line": 10.5, "sample": 20.25,
                                 "lon": 34.1, "lat": 31.2, "accuracy_m": 0.5}  # fmt: skip
    return GcpRow.model_validate(values | kw)


def test_a_saved_gcp_file_is_one_the_run_reads(share: Path) -> None:
    path = share / "gcps" / "points.csv"
    save(path, [_row("A"), _row("=B", use="check", height=12.0), _row("C", use="off")])
    read = read_gcps(path, ["raw"])["raw"]
    assert read.ids == ("A", "'=B", "C")  # a formula is written as text
    rows = load(path)
    assert [r["use"] for r in rows] == ["control", "check", "off"]
    assert rows[1]["height"] == "12.0"
    assert rows[0]["height"] == ""


def test_a_gcp_file_the_run_would_refuse_is_not_written(share: Path) -> None:
    with pytest.raises(ValueError, match="twice"):
        gcp_csv([_row("A"), _row("A")])
    with pytest.raises(ValueError, match=r"\.csv"):
        save(share / "gcps" / "points.txt", [_row("A")])
    with pytest.raises(ValueError, match="folder"):
        save(share / "nowhere" / "points.csv", [_row("A")])


def test_the_gcp_file_through_the_api(client: TestClient, share: Path) -> None:
    body = {"rows": [_row("A").model_dump(mode="json"),
                     _row("B", use="off").model_dump(mode="json")], "by": "dana"}  # fmt: skip
    r = client.put("/gcp-file", params={"path": "in:gcps/m.csv"}, json=body)
    assert r.status_code == 204
    saved = client.get("/gcp-file", params={"path": "in:gcps/m.csv"}).json()
    assert [row["id"] for row in saved] == ["A", "B"]
    entries = client.get("/audit", params={"action": "gcp.file"}).json()
    assert entries[0]["detail"] == {"points": 2, "off": 1}
    twice = {"rows": [body["rows"][0], body["rows"][0]]}
    r = client.put("/gcp-file", params={"path": "in:gcps/m.csv"}, json=twice)
    assert r.status_code == 422
    assert "twice" in r.text
    r = client.put("/gcp-file", params={"path": "in:raw.tif"}, json=body)
    assert r.status_code == 422  # only .csv files
    r = client.put("/gcp-file", params={"path": "in:../m.csv"}, json=body)
    assert r.status_code == 422


def test_a_runs_qa_file_gives_the_points_residuals(client: TestClient, share: Path) -> None:
    qa = {"image": "raw", "grade": "B", "reasons": [], "review": False, "bias": None,
          "gcps": {"points": [{"id": "A", "use": "control", "outlier": True,
                               "residual_m": {"line": 4.0, "sample": -3.0}}]}}  # fmt: skip
    (share / "raw_qa.json").write_text(json.dumps(qa))
    r = client.get("/qa", params={"path": "in:raw_qa.json"})
    assert r.status_code == 200
    assert r.json()["gcps"]["points"][0]["outlier"] is True
    assert "bias" not in r.json()
    (share / "notes_qa.json").write_text("[1, 2]")
    assert client.get("/qa", params={"path": "in:notes_qa.json"}).status_code == 422
    assert client.get("/qa", params={"path": "in:raw.tif"}).status_code == 422


def test_a_file_in_map_coordinates_loads_as_lon_lat(share: Path) -> None:
    path = share / "gcps" / "survey.csv"
    path.write_text("id,image,line,sample,x,y,epsg,accuracy_m\n"
                    "S1,raw,1,2,700050,3519950,32636,0.1\n"
                    "S2,raw,1,2,,,,0.1\n", encoding="utf-8")  # fmt: skip
    [lon], [lat] = rasterio.warp.transform("EPSG:32636", "EPSG:4326", [700050.0], [3519950.0])
    s1, s2 = load(path)
    assert (float(s1["lon"]), float(s1["lat"])) == pytest.approx((lon, lat), abs=1e-9)
    assert (s2["lon"], s2["lat"]) == ("", "")  # nothing to read: left for the operator


def test_saving_never_replaces_a_file_that_is_not_a_gcp_file(share: Path) -> None:
    other = share / "gcps" / "table.csv"
    other.write_text("name,value\na,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a GCP file"):
        save(other, [_row("A")])
    assert other.read_text(encoding="utf-8") == "name,value\na,1\n"
    save(share / "gcps" / "points.csv", [_row("A")])
    save(share / "gcps" / "points.csv", [_row("B")])  # its own file it replaces
    assert [r["id"] for r in load(share / "gcps" / "points.csv")] == ["B"]
