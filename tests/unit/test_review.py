"""The before/after review (georeg.coordinator.review): tiles of an image through either
RPC, of the orthophoto, and what a finished image's review shows."""

from __future__ import annotations

import dataclasses
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

from georeg.coordinator import api, review
from georeg.geometry.synthetic import SMALL_SCENE, flat_heights, open_rpc_image, scene_model
from georeg.jobs.memory import MemoryOrchestrator
from georeg.jobs.storage import StorageRoots
from georeg.parsers.rpc import rpc_to_text
from georeg.parsers.rpc_write import parse_rpb, read_rpc_file, rpc_to_rpb
from georeg.qa import pdf

MODEL = scene_model(scene=SMALL_SCENE)
#: The scene's centre as a zoom 17 tile (about 300 m: a third of the 1 km scene).
Z = 17


def _tile(lon: float, lat: float, z: int = Z) -> tuple[int, int, int]:
    n = 1 << z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return z, x, y


CENTRE = _tile(MODEL.lon_off, MODEL.lat_off)
FAR = _tile(0.0, 0.0)


@pytest.fixture
def share(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    open_rpc_image(tmp_path / "raw.tif", MODEL,
                   rng.integers(0, 4000, (1, 1000, 1000), dtype=np.uint16)).close()  # fmt: skip
    dem = flat_heights(MODEL).grid
    with rasterio.open(tmp_path / "dem.tif", "w", driver="GTiff", width=dem.values.shape[1],
                       height=dem.values.shape[0], count=1, dtype="float32", crs="EPSG:4326",
                       transform=dem.transform) as dst:  # fmt: skip
        dst.write(dem.values, 1)
    with rasterio.open(tmp_path / "ortho.tif", "w", driver="GTiff", width=400, height=400,
                       count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(MODEL.lon_off - 0.006, MODEL.lat_off + 0.005,
                                             3e-5, 2.5e-5)) as dst:  # fmt: skip
        dst.write(rng.integers(0, 255, (3, 400, 400), dtype=np.uint8))
    return tmp_path


def _rgba(png: bytes | None) -> np.ndarray:
    assert png is not None
    image = Image.open(io.BytesIO(png))
    assert image.size == (256, 256)
    assert image.mode == "RGBA"
    return np.asarray(image)


def test_an_rpb_reads_back_as_written(tmp_path: Path) -> None:
    back = parse_rpb(rpc_to_rpb(MODEL))
    np.testing.assert_array_equal(back.coeffs, MODEL.coeffs)
    assert back.line_off == MODEL.line_off
    (tmp_path / "a.RPB").write_text(rpc_to_rpb(MODEL), encoding="ascii")
    assert read_rpc_file(tmp_path / "a.RPB").samp_scale == MODEL.samp_scale
    # errBias follows BEGIN_GROUP = IMAGE, which has no ";": it is read all the same.
    errs = parse_rpb(rpc_to_rpb(dataclasses.replace(MODEL, err_bias=1.5, err_rand=0.5)))
    assert (errs.err_bias, errs.err_rand) == (1.5, 0.5)


def test_an_image_tile_is_drawn_through_the_rpc_given(share: Path) -> None:
    dem = [share / "dem.tif"]
    own = review.image_tile(share / "raw.tif", *CENTRE, rpc=None, dem=dem, geoid=None)
    rgba = _rgba(own)
    assert rgba[..., 3].all()  # the scene covers the whole tile
    # The same model from an .RPB draws the same tile; a shifted one does not.
    (share / "same.RPB").write_text(rpc_to_rpb(MODEL), encoding="ascii")
    same = review.image_tile(share / "raw.tif", *CENTRE, rpc=share / "same.RPB", dem=dem,
                             geoid=None)  # fmt: skip
    assert same == own
    text = rpc_to_rpb(MODEL).replace(f"lineOffset = {MODEL.line_off!r}",
                                     f"lineOffset = {MODEL.line_off + 40!r}")  # fmt: skip
    (share / "moved.RPB").write_text(text, encoding="ascii")
    moved = review.image_tile(share / "raw.tif", *CENTRE, rpc=share / "moved.RPB", dem=dem,
                              geoid=None)  # fmt: skip
    assert not np.array_equal(_rgba(moved)[..., 0], rgba[..., 0])
    assert review.image_tile(share / "raw.tif", *FAR, rpc=None, dem=dem, geoid=None) is None


def test_an_orthophoto_tile_is_in_colour_and_none_off_the_file(share: Path) -> None:
    rgba = _rgba(review.geo_tile(share / "ortho.tif", *CENTRE))
    assert rgba[..., 3].any()
    assert not np.array_equal(rgba[..., 0], rgba[..., 1])  # three bands, not one
    assert review.geo_tile(share / "ortho.tif", *FAR) is None
    # Where the file ends, the tile is transparent; a file's own alpha band says the same.
    edge = _tile(MODEL.lon_off - 0.006, MODEL.lat_off)
    assert not _rgba(review.geo_tile(share / "ortho.tif", *edge))[..., 3].all()
    with rasterio.open(share / "ortho.tif") as src:
        profile, rgb = src.profile | {"count": 4}, src.read()
    alpha = np.zeros((1, 400, 400), np.uint8)
    alpha[:, :, :200] = 255
    with rasterio.open(share / "rgba.tif", "w", **profile) as dst:
        dst.write(np.concatenate([rgb, alpha]))
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue,
                           ColorInterp.alpha]  # fmt: skip
    seen = _rgba(review.geo_tile(share / "rgba.tif", *_tile(MODEL.lon_off, MODEL.lat_off, 15)))
    assert seen[..., 3].any()
    assert not seen[..., 3].all()
    with pytest.raises(ValueError, match="no tile"):
        review.tile_bounds(2, 4, 0)


def _qa(share: Path, job_id: str, unit: str, *, graded: bool) -> None:
    folder = share / "out" / job_id / unit
    folder.mkdir(parents=True)
    out = {"rpb": {"path": f"in:out/{job_id}/{unit}/{unit}.RPB"}, "clip": None} if graded else None
    qa = {"image": unit, "grade": "B" if graded else "D", "ce90_m": 2.5, "rpc_out": out,
          "job": {"job_id": job_id, "image": "in:raw.tif", "ortho": "in:ortho.tif",
                  "dem": ["in:dem.tif"], "geoid": None, "area": None}}  # fmt: skip
    (folder / f"{unit}_qa.json").write_text(json.dumps(qa), encoding="utf-8")
    (folder / f"{unit}.RPB").write_text(rpc_to_rpb(MODEL), encoding="ascii")


def test_a_finished_images_review_through_the_api(share: Path) -> None:
    (share / "out").mkdir()
    roots = StorageRoots({"in": share})
    client = TestClient(api.create_app(MemoryOrchestrator(), roots),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    mission = {"owner": "lior", "images": [{"path": "in:raw.tif"}], "ortho": "in:ortho.tif",
               "dem": ["in:dem.tif"], "output": "in:out", "vendor_ce90_m": 5}  # fmt: skip
    r = client.post("/missions", json=mission)
    assert r.status_code == 201, r.text
    job_id = r.json()["job_id"]
    url = f"/jobs/{job_id}/review"
    assert client.get(url, params={"unit": "raw"}).status_code == 422  # no results yet
    assert client.get(url, params={"unit": "other"}).status_code == 404
    _qa(share, job_id, "raw", graded=True)
    got = client.get(url, params={"unit": "raw"}).json()
    assert (got["grade"], got["ce90_m"]) == ("B", 2.5)
    assert got["before"] == {"image": "in:raw.tif", "rpc": None}
    assert got["after"] == {"image": "in:raw.tif", "rpc": f"in:out/{job_id}/raw/raw.RPB"}
    assert (got["ortho"], got["dem"]) == ("in:ortho.tif", ["in:dem.tif"])
    z, x, y = CENTRE
    after = client.get(f"/tiles/image/{z}/{x}/{y}.png",
                       params={"image": "in:raw.tif", "rpc": got["after"]["rpc"],
                               "dem": ["in:dem.tif"]})  # fmt: skip
    assert after.status_code == 200
    assert after.headers["content-type"] == "image/png"
    assert (
        client.get(f"/tiles/geo/{z}/{x}/{y}.png", params={"path": "in:ortho.tif"}).status_code
        == 200
    )
    z, x, y = FAR
    far = client.get(f"/tiles/geo/{z}/{x}/{y}.png", params={"path": "in:ortho.tif"})
    assert far.status_code == 200
    assert not _rgba(far.content)[..., 3].any()  # clear
    # Refusals name the file, never this machine's folders.
    for params in ({"image": "in:dem.tif", "dem": ["in:dem.tif"]},
                   {"image": "in:raw.tif", "dem": ["in:nothing.tif"]},
                   {"image": "in:raw.tif"}):  # fmt: skip
        r = client.get(f"/tiles/image/{Z}/{CENTRE[1]}/{CENTRE[2]}.png", params=params)
        assert r.status_code in {404, 422}
        assert str(share) not in r.text
    plain = client.post(
        "/jobs",
        json={
            "owner": "lior",
            "images": [{"name": "a", "stages": [{"kind": "x", "resource": "cpu", "tasks": 1}]}],
        },
    ).json()["job_id"]
    r = client.get(f"/jobs/{plain}/review", params={"unit": "a"})
    assert r.status_code == 422
    assert "not a mission" in r.text
    assert client.get("/tiles/geo/30/0/0.png", params={"path": "in:ortho.tif"}).status_code == 422


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_an_image_whose_rpc_the_mission_gave_apart_is_drawn_through_it(share: Path) -> None:
    # The image carries no RPC; its supplier's RPC is a sidecar the mission names.
    (share / "rpcs").mkdir()
    (share / "rpcs" / "supplier.txt").write_text(rpc_to_text(MODEL), encoding="ascii")
    with rasterio.open(share / "raw.tif") as src:
        pixels = src.read()
    with rasterio.open(share / "bare.tif", "w", driver="GTiff", width=1000, height=1000,
                       count=1, dtype="uint16") as dst:  # fmt: skip
        dst.write(pixels)
    rpc = share / "rpcs" / "supplier.txt"
    drawn = review.image_tile(share / "bare.tif", *CENTRE, rpc=rpc, dem=[share / "dem.tif"],
                              geoid=None)  # fmt: skip
    assert _rgba(drawn)[..., 3].all()
    (share / "out").mkdir()
    client = TestClient(api.create_app(MemoryOrchestrator(), StorageRoots({"in": share})),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    mission = {"owner": "lior", "images": [{"path": "in:bare.tif", "rpc": "in:rpcs/supplier.txt"}],
               "ortho": "in:ortho.tif", "dem": ["in:dem.tif"], "output": "in:out",
               "vendor_ce90_m": 5}  # fmt: skip
    job_id = client.post("/missions", json=mission).json()["job_id"]
    _qa(share, job_id, "bare", graded=False)
    got = client.get(f"/jobs/{job_id}/review", params={"unit": "bare"}).json()
    assert got["before"]["rpc"] == "in:rpcs/supplier.txt"


def test_tiles_asked_for_at_once_are_all_drawn(share: Path) -> None:
    # A map asks for a screenful of tiles at once, so the orthorectifying kernels run in
    # several threads together; on macOS that used to abort the whole server.
    roots = StorageRoots({"in": share})
    client = TestClient(api.create_app(MemoryOrchestrator(), roots),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    z, x0, y0 = CENTRE
    urls = [f"/tiles/image/{z}/{x0 + dx}/{y0 + dy}.png" for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    query = {"image": "in:raw.tif", "dem": ["in:dem.tif"]}
    alone = [client.get(u, params=query).content for u in urls]
    with ThreadPoolExecutor(max_workers=8) as pool:
        together = list(pool.map(lambda u: client.get(u, params=query), urls * 3))
    assert all(r.status_code == 200 for r in together)
    assert [r.content for r in together] == alone * 3


def test_a_finished_image_has_a_pdf_report(share: Path) -> None:
    (share / "out").mkdir()
    roots = StorageRoots({"in": share})
    client = TestClient(api.create_app(MemoryOrchestrator(), roots),
                        base_url="http://127.0.0.1:8000")  # fmt: skip
    mission = {"owner": "lior", "images": [{"path": "in:raw.tif"}], "ortho": "in:ortho.tif",
               "dem": ["in:dem.tif"], "output": "in:out", "vendor_ce90_m": 5}  # fmt: skip
    job_id = client.post("/missions", json=mission).json()["job_id"]
    url = f"/jobs/{job_id}/report"
    assert client.get(url, params={"unit": "raw"}).status_code == 422  # no results yet
    assert client.get(url, params={"unit": "other"}).status_code == 404
    _qa(share, job_id, "raw", graded=True)
    (share / "out" / job_id / "raw" / "raw.RPB").write_text(rpc_to_rpb(MODEL), encoding="ascii")
    # The check points and tie points the close-ups, arrows and statistics are drawn from.
    qa_path = share / "out" / job_id / "raw" / "raw_qa.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    at = [(MODEL.lon_off + dx, MODEL.lat_off + dy) for dx in (-0.002, 0, 0.002)
          for dy in (-0.002, 0, 0.002)]  # fmt: skip
    qa |= {"target_ce90_m": 3.0, "gsd_m": 1.0,
           "check_blocks": [{"lon": x, "lat": y, "east_m": 0.3, "north_m": -0.2,
                             "rejected": k == 0} for k, (x, y) in enumerate(at)],
           "tie_sample": [[x, y, 0.1, True] for x, y in at],
           "tie_stats": {"count": 9, "kept": 9, "cells": 4, "cells_total": 16,
                         "hull_ratio": 0.2, "grid": [[1, 2, 0, 0]] * 4,
                         "residual_m": {"mean": 0.1, "median": 0.1, "rmse": 0.1, "p90": 0.1,
                                        "max": 0.1, "histogram": {"edges_m": [0, 0.1, 0.2],
                                                                  "counts": [5, 4]}}}}  # fmt: skip
    qa_path.write_text(json.dumps(qa), encoding="utf-8")
    r = client.get(url, params={"unit": "raw"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf"
    assert 'filename="raw_report.pdf"' in r.headers["content-disposition"]
    assert r.content.startswith(b"%PDF")
    # summary, overview, close-ups, arrows and predicted error, tie points, quality
    assert r.content.count(b"/Type /Page\n") + r.content.count(b"/Type /Page ") >= 6
    kept = share / "out" / job_id / "raw" / "raw_report.pdf"
    assert kept.read_bytes() == r.content  # written beside the QA JSON
    # Made again while the job runs (its log grows), kept once it has ended.
    assert client.post(f"/jobs/{job_id}/stop").status_code == 204
    last = client.get(url, params={"unit": "raw"}).content
    assert client.get(url, params={"unit": "raw"}).content == last


@pytest.mark.parametrize(("width_m", "side"), [(300, 50), (800, 100), (12_000, 250), (60, 10)])
def test_the_reports_squares_fit_the_area(width_m: float, side: int) -> None:
    assert pdf.square_for(width_m) == side
