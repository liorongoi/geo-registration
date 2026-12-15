"""Point transforms (georeg.transforms): heights from the caller or the terrain, in the
datum the caller names, through an image's RPC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from georeg.connectors.height import HeightConfig, update_index
from georeg.geometry.rpc import COEFFS, SCALARS, RpcModel
from georeg.geometry.synthetic import SMALL_SCENE, scene_model
from georeg.jobs.storage import StorageRoots
from georeg.transforms import (
    MAX_POINTS,
    Camera,
    HeightShare,
    TransformError,
    ground_to_image,
    image_to_ground,
)

MODEL = scene_model(scene=SMALL_SCENE)
CAMERA = Camera(MODEL, (1000, 1000))
#: The DEM's heights above EGM2008: a slope of about 10 m per 100 m eastwards.
W, N, STEP = 35.19, 31.79, 0.0001


def _dem_value(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return 400.0 + (lon - W) * 1e4 + (N - lat) * 2e3


def _geoid_value(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return 18.0 + (lon - 35.0) * 4.0 + (lat - 31.0) * 2.0


def _grid(  # noqa: PLR0917 (a test helper: corner, step, size, values)
    path: Path, w: float, n: float, step: float, size: int, f: object
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = w + (np.arange(size) + 0.5) * step
    rows = n - (np.arange(size) + 0.5) * step
    lon, lat = np.meshgrid(cols, rows)
    values = f(lon, lat).astype(np.float32)  # type: ignore[operator]
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=1,
                       dtype="float32", crs="EPSG:4326", transform=from_origin(w, n, step, step),
                       nodata=-9999.0) as dst:  # fmt: skip
        dst.write(values, 1)


@pytest.fixture(scope="module")
def share(tmp_path_factory: pytest.TempPathFactory) -> HeightShare:
    root = tmp_path_factory.mktemp("share")
    _grid(root / "glo30" / "dem.tif", W, N, STEP, 400, _dem_value)
    _grid(root / "geoid" / "egm08.tif", 34.0, 33.0, 0.05, 60, _geoid_value)
    config = HeightConfig.model_validate({
        "folders": [{"name": "glo30", "folder": "h:glo30", "datum": "egm2008"}],
        "geoids": {"egm2008": "h:geoid/egm08.tif"},
    })  # fmt: skip
    roots = StorageRoots({"h": root})
    cache = root / "cache"
    update_index(config.folders[0], roots, cache)
    return HeightShare(config, roots, cache)


def _pixels(n: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 999, n), rng.uniform(0, 999, n)


def test_given_heights_round_trip(share: HeightShare) -> None:
    line, samp = _pixels()
    h = np.full(line.size, 450.0)
    g = image_to_ground(CAMERA, line, samp, h, datum="ellipsoid", share=share)
    assert g.converged.all()
    assert g.source == ["request"] * line.size
    back = ground_to_image(CAMERA, g.lon, g.lat, g.height, datum="ellipsoid", share=share)
    assert np.abs(back.line - line).max() < 1e-6
    assert np.abs(back.sample - samp).max() < 1e-6
    assert back.inside.all()


def test_heights_in_a_geoid_datum_are_converted(share: HeightShare) -> None:
    line, samp = _pixels()
    h = np.full(line.size, 430.0)  # above EGM2008
    g = image_to_ground(CAMERA, line, samp, h, datum="egm2008", share=share)
    # The ray was cut at the ellipsoidal height H + N there.
    li, sa = MODEL.ground_to_image(g.lon, g.lat, h + _geoid_value(g.lon, g.lat))
    assert np.abs(li - line).max() < 1e-3
    assert np.abs(sa - samp).max() < 1e-3
    np.testing.assert_allclose(g.height, h)
    back = ground_to_image(CAMERA, g.lon, g.lat, h, datum="egm2008", share=share)
    assert np.abs(back.line - line).max() < 1e-3


def test_rays_meet_the_terrain(share: HeightShare) -> None:
    line, samp = _pixels()
    g = image_to_ground(CAMERA, line, samp, None, datum="egm2008", share=share)
    assert g.converged.all()
    assert set(g.source) == {"glo30"}
    np.testing.assert_allclose(g.height, _dem_value(g.lon, g.lat), atol=0.05)
    ell = g.height + _geoid_value(g.lon, g.lat)
    li, sa = MODEL.ground_to_image(g.lon, g.lat, ell)
    assert np.abs(li - line).max() < 0.01
    assert np.abs(sa - samp).max() < 0.01
    # The same points above the ellipsoid: the same ground, heights N higher.
    e = image_to_ground(CAMERA, line, samp, None, datum="ellipsoid", share=share)
    np.testing.assert_allclose(e.lon, g.lon, atol=1e-9)
    np.testing.assert_allclose(e.height, ell, atol=0.01)
    # And back to the image on the terrain, with no height given.
    back = ground_to_image(CAMERA, g.lon, g.lat, None, datum="egm2008", share=share)
    assert np.abs(back.line - line).max() < 0.01
    np.testing.assert_allclose(back.height, g.height, atol=0.05)
    assert set(back.source) == {"glo30"}


def test_a_point_off_the_image_or_the_terrain(share: HeightShare) -> None:
    lon = np.array([MODEL.lon_off, MODEL.lon_off + 0.01])
    lat = np.array([MODEL.lat_off, MODEL.lat_off])
    r = ground_to_image(CAMERA, lon, lat, np.array([400.0, 400.0]), datum="ellipsoid",
                        share=share)  # fmt: skip
    assert r.inside.tolist() == [True, False]
    # Off the DEM (it ends at 35.23 E): no height, no position.
    r = ground_to_image(CAMERA, np.array([MODEL.lon_off, 35.235]), lat, None, datum="ellipsoid",
                        share=share)  # fmt: skip
    assert np.isnan(r.line[1])
    assert not r.inside[1]
    assert r.source == ["glo30", None]
    assert r.inside[0]
    with pytest.raises(TransformError, match="no tiles"):  # none of them on it
        ground_to_image(CAMERA, np.array([35.25]), np.array([31.77]), None, datum="ellipsoid",
                        share=share)  # fmt: skip


def test_a_clips_rpc_answers_in_the_whole_images_frame(share: HeightShare) -> None:
    # The clip starts at (100, 200): its RPC's pixel (0, 0) is the image's (100, 200).
    scalars = {k: getattr(MODEL, k) for k in SCALARS}
    scalars["line_off"] -= 100.0
    scalars["samp_off"] -= 200.0
    clip_model = RpcModel.from_coefficients(dict(zip(COEFFS, MODEL.coeffs.T, strict=True)),
                                            **scalars)  # fmt: skip
    clip = Camera(clip_model, (1000, 1000), (100.0, 200.0))
    line, samp = np.array([500.0]), np.array([600.0])
    g = image_to_ground(clip, line, samp, np.array([450.0]), datum="ellipsoid", share=share)
    li, sa = clip_model.ground_to_image(g.lon, g.lat, np.array([450.0]))
    assert abs(li[0] - 400.0) < 1e-6
    assert abs(sa[0] - 400.0) < 1e-6
    back = ground_to_image(clip, g.lon, g.lat, g.height, datum="ellipsoid", share=share)
    assert abs(back.line[0] - 500.0) < 1e-6
    assert abs(back.sample[0] - 600.0) < 1e-6


def test_refusals(share: HeightShare, tmp_path: Path) -> None:
    one = np.array([1.0])
    with pytest.raises(TransformError, match="egm96"):
        image_to_ground(CAMERA, one, one, one, datum="egm96", share=share)
    bare = HeightShare(None, StorageRoots({}), None)
    assert bare.datums == ("ellipsoid",)
    with pytest.raises(TransformError, match="give a height"):
        image_to_ground(CAMERA, one, one, None, datum="ellipsoid", share=bare)
    with pytest.raises(TransformError, match="vertical datum"):
        ground_to_image(CAMERA, one, one, one, datum="egm2008", share=bare)
    many = np.zeros(MAX_POINTS + 1)
    with pytest.raises(TransformError, match="give 1 to"):
        image_to_ground(CAMERA, many, many, many, datum="ellipsoid", share=share)
    with pytest.raises(TransformError, match="finite"):
        image_to_ground(CAMERA, np.array([np.nan]), one, one, datum="ellipsoid", share=share)
    with pytest.raises(TransformError, match="latitude"):
        ground_to_image(CAMERA, one, np.array([91.0]), one, datum="ellipsoid", share=share)
    with pytest.raises(TransformError, match="span"):
        ground_to_image(CAMERA, np.array([35.0, 38.0]), np.array([31.0, 31.0]), None,
                        datum="ellipsoid", share=share)  # fmt: skip
    with pytest.raises(ValueError, match="indexes"):
        HeightShare(share.config, share.roots, None)
