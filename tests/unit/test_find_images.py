"""Every image below a folder, previews told apart (georeg.coordinator.find_images)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient

from georeg.coordinator import api, find_images
from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots
from georeg.parsers.rpc import quiet_georef

JOB = "0123456789abcdef0123456789abcdef"


def _raw(path: Path, side: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.zeros((1, side, side), np.uint8)
    open_rpc_image(path, scene_model(scene=SMALL_SCENE), pixels).close()


@pytest.fixture
def share(tmp_path: Path) -> Path:
    root = tmp_path / "share"
    _raw(root / "P001" / "PAN" / "full.tif", 400)
    _raw(root / "P001" / "PAN" / "quicklook.tif", 60)  # with an RPC of its own
    _raw(root / "P001" / "MUL" / "bands.tif", 100)
    _raw(root / JOB / "result.tif", 50)
    browse = root / "P001" / "browse.tif"
    with quiet_georef(), rasterio.open(browse, "w", driver="GTiff", width=40, height=30,
                                       count=1, dtype="uint8") as dst:  # fmt: skip
        dst.write(np.zeros((1, 30, 40), np.uint8))
    (root / "broken.tif").write_bytes(b"x")
    (root / "notes.txt").write_text("x")
    return root


def _get(share: Path, path: str = "") -> dict[str, object]:
    app = api.create_app(MemoryOrchestrator(), StorageRoots({"in": share}))
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    r = client.get("/storage/in/images", params={"path": path})
    return {"status": r.status_code, **r.json()}


def test_images_are_found_at_any_depth_and_previews_told_apart(share: Path) -> None:
    found = _get(share)
    assert found["cut"] is False
    images = found["images"]
    assert isinstance(images, list)
    assert [(i["path"], i["width"], i["height"], i["rpc"], i["preview"]) for i in images] == [
        ("in:broken.tif", 0, 0, False, True),
        ("in:P001/browse.tif", 40, 30, False, True),
        ("in:P001/MUL/bands.tif", 100, 100, True, False),
        ("in:P001/PAN/full.tif", 400, 400, True, False),
        ("in:P001/PAN/quicklook.tif", 60, 60, True, True),
    ]
    below = _get(share, "P001")["images"]
    assert isinstance(below, list)
    assert [i["below"] for i in below] == [
        "browse.tif", "MUL/bands.tif", "PAN/full.tif", "PAN/quicklook.tif"]  # fmt: skip


def test_one_folder_alone_and_the_previews_among_picked_images(share: Path) -> None:
    roots = StorageRoots({"in": share})
    alone = find_images.find_images(roots, "in", "P001", deep=False)
    assert [i["name"] for i in alone["images"]] == ["browse.tif"]
    picked = ["in:P001/PAN/full.tif", "in:P001/PAN/quicklook.tif", "in:P001/browse.tif"]
    assert find_images.previews_among(roots, picked) == picked[1:]


def test_a_bad_folder_is_refused(share: Path) -> None:
    assert _get(share, "nothing")["status"] == 404
    assert _get(share, "../x")["status"] == 422


@pytest.mark.skipif(os.name == "nt", reason="links need a right on Windows")
def test_a_link_to_a_folder_is_not_followed(share: Path) -> None:
    (share / "P001" / "loop").symlink_to(share, target_is_directory=True)
    images = _get(share)["images"]
    assert isinstance(images, list)
    assert len(images) == 5


def test_a_search_ends_at_its_limits(share: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    roots = StorageRoots({"in": share})
    monkeypatch.setattr(find_images, "MAX_FOUND", 2)
    found = find_images.find_images(roots, "in")
    assert (len(found["images"]), found["cut"]) == (2, True)
    monkeypatch.setattr(find_images, "MAX_FOUND", 100)
    monkeypatch.setattr(find_images, "MAX_FOLDERS", 1)
    found = find_images.find_images(roots, "in")
    assert (len(found["images"]), found["cut"]) == (1, True)


def test_a_folder_that_goes_while_searched_is_passed_over(
    share: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = find_images.list_folder

    def flaky(roots: StorageRoots, root: str, rel: str = "") -> object:
        if rel.endswith("PAN"):
            raise PermissionError(rel)
        return listed(roots, root, rel)

    monkeypatch.setattr(find_images, "list_folder", flaky)
    found = find_images.find_images(StorageRoots({"in": share}), "in", skip=lambda n: n == JOB)
    assert [i["name"] for i in found["images"]] == ["broken.tif", "browse.tif", "bands.tif"]
