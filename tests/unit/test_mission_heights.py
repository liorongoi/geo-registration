"""Missions that name no DEM tiles take them, and their geoid, from the height share over
their images (georeg.coordinator.api with georeg.transforms.HeightShare.mission_dem)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from tests.unit.test_mcp import Site

from georeg.connectors.height import HeightConfig, update_index
from georeg.jobs.storage import StorageRoots
from georeg.transforms import HeightShare, TransformError

AREA = (35.20, 31.76, 35.22, 31.78)


def _mission(**over: Any) -> dict[str, Any]:
    base = {"owner": "dana", "images": [{"path": "in:raw.tif"}],
            "ortho": "in:height/glo30/dem.tif", "output": "in:out", "vendor_ce90_m": 5}  # fmt: skip
    return base | over


def test_a_mission_takes_the_shares_tiles(tmp_path: Path) -> None:
    site = Site(tmp_path)
    site.sign_in("dana")
    r = site.client.post("/missions", json=_mission())
    assert r.status_code == 201, r.text
    queued = json.loads(site.orchestrator.payload(r.json()["job_id"]))
    assert (queued["dem"], queued["geoid"]) == (["in:height/glo30/dem.tif"], None)
    named = site.client.post("/missions", json=_mission(dem=["in:height/glo30/dem.tif"]))
    assert named.status_code == 201  # tiles named: used as they are
    geoid_only = site.client.post("/missions", json=_mission(geoid="in:egm.tif"))
    assert geoid_only.status_code == 422
    assert "geoid is named without DEM tiles" in geoid_only.text


def _tile(path: Path, west: float, north: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=100, height=100, count=1,
                       dtype="float32", crs="EPSG:4326",
                       transform=from_origin(west, north, 1e-4, 1e-4)) as dst:  # fmt: skip
        dst.write(np.zeros((1, 100, 100), np.float32))


def _share(tmp_path: Path, folders: list[dict[str, Any]], geoids: dict[str, str]) -> HeightShare:
    roots = StorageRoots({"in": tmp_path})
    config = HeightConfig.model_validate({"folders": folders, "geoids": geoids})
    for f in config.folders:
        update_index(f, roots, tmp_path / "cache")
    return HeightShare(config, roots, tmp_path / "cache")


def test_the_share_must_cover_the_area_on_one_datum(tmp_path: Path) -> None:
    _tile(tmp_path / "a" / "west.tif", 35.20, 31.78)  # 35.20 to 35.21
    _tile(tmp_path / "b" / "east.tif", 35.21, 31.78)  # 35.21 to 35.22
    one = _share(tmp_path, [{"name": "a", "folder": "in:a", "datum": "ellipsoid"},
                            {"name": "b", "folder": "in:b", "datum": "ellipsoid"}], {})  # fmt: skip
    tiles, geoid = one.mission_dem((35.201, 31.771, 35.219, 31.779))
    assert (sorted(tiles), geoid) == (["in:a/west.tif", "in:b/east.tif"], None)
    with pytest.raises(TransformError, match=r"covers \d+% of the images' area"):
        one.mission_dem(AREA)  # partly outside the tiles
    mixed = _share(tmp_path, [{"name": "a", "folder": "in:a", "datum": "ellipsoid"},
                              {"name": "b", "folder": "in:b", "datum": "egm2008"}],
                   {"egm2008": "in:egm.tif"})  # fmt: skip
    with pytest.raises(TransformError, match="several datums"):
        mixed.mission_dem((35.201, 31.771, 35.219, 31.779))
    with pytest.raises(TransformError, match="no height share"):
        HeightShare(None, StorageRoots({"in": tmp_path}), None).mission_dem(AREA)
