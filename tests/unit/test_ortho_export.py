"""The orthorectified copy of an image (georeg.geometry.ortho_export)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.enums import MaskFlags
from rasterio.transform import from_origin

from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import TargetGrid
from georeg.geometry.ortho_export import (
    _LAYOUTS,
    _block,
    _cast,
    _fits,
    ortho_grid,
    target_crs,
    write_ortho,
)
from georeg.geometry.rpc import InverseResult
from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model
from georeg.parsers.rpc import open_image
from georeg.settings import OrthoFormat

MODEL = scene_model(scene=SMALL_SCENE)
FLAT = HeightService.from_dem(
    Grid(np.full((40, 40), 400.0, np.float32), from_origin(35.20, 31.78, 0.0005, 0.0005)), None
)
UTM = CRS.from_epsg(32636)


@pytest.fixture
def image(tmp_path: Path) -> Path:
    """A 4-band uint16 image of 250 x 250 pixels with an RPC (small: the coverage run
    resamples it in plain Python)."""
    path = tmp_path / "image.tif"
    data = np.random.default_rng(3).integers(0, 4096, (4, 250, 250), dtype=np.uint16)
    open_rpc_image(path, MODEL, data).close()
    return path


def test_every_band_keeps_its_type_and_range(image: Path, tmp_path: Path) -> None:
    out = tmp_path / "ortho.tif"
    made = write_ortho(image, MODEL, FLAT, out, crs="EPSG:32636", work=tmp_path)
    with rasterio.open(out) as dst:
        assert (dst.count, dst.dtypes) == (4, ("uint16",) * 4)
        assert dst.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
        data, mask = dst.read(), dst.read_masks(1)
    assert (data[:, mask == 0] == 0).all()
    assert made.coverage == pytest.approx((mask > 0).mean())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["image.tif", "ortho.tif"]


def test_a_nodata_value_instead_of_a_mask(image: Path, tmp_path: Path) -> None:
    out = tmp_path / "ortho.tif"
    write_ortho(image, MODEL, FLAT, out, crs="EPSG:32636", work=tmp_path, nodata=0)
    with rasterio.open(out) as dst:
        assert dst.nodata == 0
        assert dst.mask_flag_enums[0] == [MaskFlags.nodata]
        assert (dst.read(1) == 0).any()
    with pytest.raises(ValueError, match="does not fit uint16"):
        write_ortho(image, MODEL, FLAT, out, crs="EPSG:32636", work=tmp_path, nodata=-1)


@pytest.mark.parametrize(("layout", "tiled"), [("GeoTIFF", True), ("GeoTIFF-striped", False)])
def test_a_plain_geotiff_when_asked_for(
    image: Path, tmp_path: Path, layout: str, tiled: bool
) -> None:
    """Lior, 12 Dec: a COG unless a plain GeoTIFF is asked for; the same pixels either way."""
    cog, plain = tmp_path / "cog.tif", tmp_path / "plain.tif"
    write_ortho(image, MODEL, FLAT, cog, crs="EPSG:32636", work=tmp_path)
    write_ortho(image, MODEL, FLAT, plain, crs="EPSG:32636", work=tmp_path,
                layout=layout)  # type: ignore[arg-type]  # fmt: skip
    with rasterio.open(cog) as a, rasterio.open(plain) as b:
        assert "LAYOUT" not in b.tags(ns="IMAGE_STRUCTURE")
        assert b.profile["tiled"] is tiled
        assert b.overviews(1) == []
        assert (b.crs, b.transform) == (a.crs, a.transform)
        assert (b.read() == a.read()).all()
        assert (b.read_masks(1) == a.read_masks(1)).all()
        assert b.mask_flag_enums[0] == [MaskFlags.per_dataset]


def test_every_format_in_the_settings_has_a_layout() -> None:
    assert set(get_args(OrthoFormat)) == set(_LAYOUTS)


def test_a_nodata_value_must_fit_the_pixels() -> None:
    assert _fits(0, np.dtype(np.uint16))
    assert not _fits(-1, np.dtype(np.uint16))
    assert not _fits(0.5, np.dtype(np.uint8))
    assert _fits(-9999, np.dtype(np.float32))
    assert not _fits(0.1, np.dtype(np.float32))  # float32 holds 0.1 only approximately


def test_values_are_rounded_and_kept_in_range() -> None:
    out = np.empty(4, np.uint16)
    _cast(np.array([-5.4, 70_000.0, np.nan, 2.6], np.float32), np.dtype(np.uint16), out)
    assert out.tolist() == [0, 65535, 0, 3]  # cubic resampling overshoots at edges
    real = np.empty(2, np.float32)
    _cast(np.array([np.nan, 2.6], np.float32), np.dtype(np.float32), real)
    assert real.tolist() == pytest.approx([0.0, 2.6])


def test_a_block_the_image_misses_is_not_written(image: Path, tmp_path: Path) -> None:
    far = TargetGrid(UTM, from_origin(0.0, 1_000_000.0, 1.0, 1.0), 64, 64)
    with open_image(image) as src:
        assert _block(src, MODEL, FLAT, far, None, None, None) == 0  # type: ignore[arg-type]


def test_the_grid_and_its_pixel(image: Path) -> None:
    grid, pixel = ortho_grid(MODEL, FLAT, (1000, 1000), UTM)
    assert pixel == pytest.approx(1.0, rel=0.1)  # the image's own GSD
    assert grid.transform.a == pytest.approx(pixel, rel=2e-3)  # UTM: about a metre a unit
    grid, pixel = ortho_grid(MODEL, FLAT, (1000, 1000), UTM, pixel_m=2.5)
    assert (pixel, grid.width) == (2.5, pytest.approx(400, rel=0.2))
    with pytest.raises(ValueError, match="positive number of metres"):
        ortho_grid(MODEL, FLAT, (1000, 1000), UTM, pixel_m=0.0)
    with pytest.raises(ValueError, match="too large"):
        ortho_grid(MODEL, FLAT, (1000, 1000), UTM, pixel_m=1e-4)


def test_the_crs_must_be_a_map_crs() -> None:
    assert target_crs("EPSG:4326").is_geographic
    with pytest.raises(ValueError, match="unknown CRS"):
        target_crs("EPSG:999999")
    with pytest.raises(ValueError, match="not a map CRS"):
        target_crs("EPSG:4978")  # geocentric


def test_edges_off_the_model_are_refused() -> None:
    class Nowhere:
        height_off = 400.0

        def image_to_ground(self, line: Any, samp: Any, height: Any) -> InverseResult:
            nan = np.full(np.shape(line), np.nan)
            return InverseResult(nan, nan, np.zeros(nan.shape, bool), 0)

    with pytest.raises(ValueError, match="do not project to the ground"):
        ortho_grid(Nowhere(), FLAT, (1000, 1000), UTM)  # type: ignore[arg-type]
