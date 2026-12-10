"""GDAL gives the same RPC results on every platform (plan: Linux and Windows within 0.05 px).

The golden file holds GDAL's forward and inverse RPC results on the synthetic scene,
written on Linux by tools/make_rpc_golden.py. CI runs this on Linux, Windows and macOS,
each with the same pinned rasterio wheel and its bundled GDAL and PROJ.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.rpc import RPC
from rasterio.transform import RPCTransformer

from georeg.geometry.synthetic import scene_model
from georeg.parsers.rpc import rpc_to_gdal_metadata

GOLDEN = json.loads(
    (Path(__file__).parent.parent / "data" / "rpc_golden.json").read_text(encoding="utf-8")
)
MODEL = scene_model(**GOLDEN["model"])
TOL_PX = 0.05


def _ground() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = GOLDEN["ground"]
    return np.array(g["lon"]), np.array(g["lat"]), np.array(g["h"])


def test_golden_was_made_with_the_pinned_gdal() -> None:
    assert GOLDEN["rasterio"] == rasterio.__version__, "re-run tools/make_rpc_golden.py"


def test_gdal_forward_matches_golden() -> None:
    lon, lat, h = _ground()
    with RPCTransformer(RPC.from_gdal(rpc_to_gdal_metadata(MODEL))) as t:
        rows, cols = t.rowcol(lon, lat, zs=h, op=lambda x: x)
    f = GOLDEN["forward"]
    np.testing.assert_allclose(np.asarray(rows) - 0.5, f["line"], atol=TOL_PX, rtol=0)
    np.testing.assert_allclose(np.asarray(cols) - 0.5, f["samp"], atol=TOL_PX, rtol=0)


def test_gdal_inverse_matches_golden_in_pixels() -> None:
    *_, h = _ground()
    f, inv = GOLDEN["forward"], GOLDEN["inverse"]
    line, samp = np.array(f["line"]), np.array(f["samp"])
    with RPCTransformer(RPC.from_gdal(rpc_to_gdal_metadata(MODEL))) as t:
        gx, gy = t.xy(line + 0.5, samp + 0.5, zs=h, offset="ul")
    # Compare in image pixels: project both ground answers with the same model.
    a = MODEL.ground_to_image(np.asarray(gx), np.asarray(gy), h)
    b = MODEL.ground_to_image(np.array(inv["lon"]), np.array(inv["lat"]), h)
    np.testing.assert_allclose(a[0], b[0], atol=TOL_PX, rtol=0)
    np.testing.assert_allclose(a[1], b[1], atol=TOL_PX, rtol=0)


def test_our_model_matches_golden() -> None:
    lon, lat, h = _ground()
    line, samp = MODEL.ground_to_image(lon, lat, h)
    np.testing.assert_allclose(line, GOLDEN["forward"]["line"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(samp, GOLDEN["forward"]["samp"], atol=1e-6, rtol=0)
