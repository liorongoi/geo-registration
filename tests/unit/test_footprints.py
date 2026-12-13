"""Where files lie on the map (georeg.coordinator.footprints, GET /footprints)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from georeg.coordinator import api
from georeg.coordinator.footprints import footprint
from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots
from georeg.parsers.rpc import quiet_georef

MODEL = scene_model(scene=SMALL_SCENE)
SIZE = (400, 600)


@pytest.fixture
def share(tmp_path: Path) -> Path:
    open_rpc_image(tmp_path / "raw.tif", MODEL, np.zeros((1, *SIZE), np.uint8)).close()
    with rasterio.open(tmp_path / "ortho.tif", "w", driver="GTiff", width=10, height=20,
                       count=1, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(34.0, 32.0, 0.01, 0.01)) as dst:  # fmt: skip
        dst.write(np.zeros((1, 20, 10), np.uint8))
    with quiet_georef(), rasterio.open(tmp_path / "plain.tif", "w", driver="GTiff", width=4,
                                       height=4, count=1, dtype="uint8") as dst:  # fmt: skip
        dst.write(np.zeros((1, 4, 4), np.uint8))
    with rasterio.open(tmp_path / "local.tif", "w", driver="GTiff", width=4, height=4,
                       count=1, dtype="uint8", crs='LOCAL_CS["site grid"]',
                       transform=from_origin(0.0, 4.0, 1.0, 1.0)) as dst:  # fmt: skip
        dst.write(np.zeros((1, 4, 4), np.uint8))
    (tmp_path / "broken.tif").write_bytes(b"not an image")
    return tmp_path


def test_a_raw_image_is_outlined_through_its_rpc(share: Path) -> None:
    ring = footprint(share / "raw.tif")
    g = MODEL.image_to_ground([-0.5, -0.5, 399.5, 399.5], [-0.5, 599.5, 599.5, -0.5],
                              [MODEL.height_off] * 4)  # fmt: skip
    np.testing.assert_allclose(ring, np.column_stack([g.lon, g.lat]), atol=1e-9)


def test_a_georeferenced_file_is_outlined_by_its_bounds(share: Path) -> None:
    expected = [(34.0, 32.0), (34.1, 32.0), (34.1, 31.8), (34.0, 31.8)]
    np.testing.assert_allclose(footprint(share / "ortho.tif"), expected)


def test_footprints_through_the_api(share: Path) -> None:
    client = TestClient(api.create_app(MemoryOrchestrator(), StorageRoots({"in": share})),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    r = client.get("/footprints", params={"path": [
        "in:raw.tif", "in:ortho.tif", "in:plain.tif", "in:broken.tif", "in:gone.tif",
        "in:local.tif"]})  # fmt: skip
    assert r.status_code == 200
    found = r.json()
    assert len(found["in:raw.tif"]["ring"]) == 4
    assert len(found["in:ortho.tif"]["ring"]) == 4
    assert "RPC" in found["in:plain.tif"]["error"]
    assert found["in:broken.tif"] == {"error": "cannot be read"}
    assert found["in:gone.tif"] == {"error": "cannot be read"}
    assert found["in:local.tif"] == {"error": "cannot be read"}  # no way to WGS 84
    assert str(share) not in r.text
    assert client.get("/footprints", params={"path": "in:../x.tif"}).status_code == 422
    too_many = {"path": [f"in:{i}.tif" for i in range(201)]}
    assert client.get("/footprints", params=too_many).status_code == 422
