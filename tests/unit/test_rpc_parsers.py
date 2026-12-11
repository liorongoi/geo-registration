from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.rpc import RPC

from georeg.geometry import RpcModel
from georeg.geometry.rpc import COEFFS, SCALARS
from georeg.geometry.synthetic import SCENE, ground_points, scene_model
from georeg.parsers.rpc import (
    MAX_TEXT_BYTES,
    RpcFormatError,
    parse_rpc_text,
    read_rpc,
    read_rpc_text,
    rpc_from_gdal_metadata,
    rpc_to_gdal_metadata,
    rpc_to_text,
)

MODEL = scene_model()


def _key(field: str) -> str:
    return field.replace("lon_", "long_").upper()


def rpc_text(m: RpcModel, *, extra: str = "") -> str:
    """The ``KEY: value unit`` layout of ``_RPC.TXT`` sidecars."""
    unit = {"line": "pixels", "samp": "pixels", "lat": "degrees", "lon": "degrees",
            "height": "meters"}  # fmt: skip
    lines = ["ERR_BIAS: +001.25 meters", "ERR_RAND:   +000.50 meters"]
    lines += [f"{_key(k)}: {getattr(m, k):+.15E} {unit[k.split('_')[0]]}" for k in SCENE]
    for i, name in enumerate(COEFFS):
        lines += [f"{name.upper()}_COEFF_{j + 1}: {m.coeffs[j, i]:+.17E}" for j in range(20)]
    return "\n".join(lines) + "\n" + extra


def assert_same(a: RpcModel, b: RpcModel) -> None:
    lon, lat, h = ground_points(a, 100)
    np.testing.assert_allclose(a.ground_to_image(lon, lat, h), b.ground_to_image(lon, lat, h),
                               atol=1e-9)  # fmt: skip
    np.testing.assert_allclose(a.coeffs, b.coeffs, rtol=1e-14, atol=0)


# ---------------------------------------------------------------- GDAL metadata


def test_gdal_metadata_round_trip() -> None:
    md = rpc_to_gdal_metadata(MODEL) | {"ERR_BIAS": "-1", "ERR_RAND": "0.7"}
    m = rpc_from_gdal_metadata(md)
    assert_same(m, MODEL)
    assert math.isnan(m.err_bias)  # GDAL's -1 means unknown
    assert m.err_rand == 0.7


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"LINE_OFF": None}, "missing RPC key LINE_OFF"),
        ({"SAMP_NUM_COEFF": "1 2 3"}, "expected 20 values, got 3"),
        ({"LAT_SCALE": "abc"}, "LAT_SCALE: not a number"),
        ({"LINE_DEN_COEFF": "0 " * 20}, "all coefficients are zero"),
        ({"HEIGHT_SCALE": "0"}, "height_scale: must be non-zero"),
        ({"LAT_OFF": "nan"}, "lat_off: must be finite"),
        ({"LAT_OFF": "31.7 furlongs"}, "LAT_OFF: not a number"),
        ({"ERR_BIAS": "inf"}, "ERR_BIAS: must be finite"),
    ],
)
def test_gdal_metadata_errors(change: dict[str, str | None], message: str) -> None:
    md = rpc_to_gdal_metadata(MODEL)
    for k, v in change.items():
        if v is None:
            del md[k]
        else:
            md[k] = v
    with pytest.raises(RpcFormatError, match=message):
        rpc_from_gdal_metadata(md)


def test_gdal_metadata_with_units() -> None:
    """GDAL keeps the units of ``_RPC.TXT`` values in its RPC metadata."""
    md = {
        k: f"{v} meters" if k.startswith("HEIGHT") else v
        for k, v in rpc_to_gdal_metadata(MODEL).items()
    }
    md |= {"ERR_BIAS": "+001.25 meters", "ERR_RAND": "-1"}
    m = rpc_from_gdal_metadata(md)
    assert_same(m, MODEL)
    assert m.err_bias == 1.25


# ---------------------------------------------------------------- _RPC.TXT text


def test_text_round_trip_with_units_and_noise() -> None:
    text = "# vendor header\n\n" + rpc_text(MODEL, extra="SATELLITE_ID: C1\nNOT A KEY LINE\n")
    m = parse_rpc_text(text)
    assert_same(m, MODEL)
    assert m.err_bias == 1.25
    assert m.err_rand == 0.5


def test_text_keys_are_case_insensitive() -> None:
    assert_same(parse_rpc_text(rpc_text(MODEL).lower()), MODEL)


def test_text_repeated_key() -> None:
    with pytest.raises(RpcFormatError, match="LINE_OFF: repeated"):
        parse_rpc_text(rpc_text(MODEL, extra="LINE_OFF: 5 pixels\n"))


def test_text_missing_terms() -> None:
    text = "\n".join(
        ln for ln in rpc_text(MODEL).splitlines()
        if not ln.startswith(("SAMP_DEN_COEFF_7:", "SAMP_DEN_COEFF_20:"))
    )  # fmt: skip
    with pytest.raises(RpcFormatError, match=r"SAMP_DEN_COEFF: missing terms \[7, 20\]"):
        parse_rpc_text(text)


def test_text_missing_scalar() -> None:
    text = "\n".join(ln for ln in rpc_text(MODEL).splitlines() if not ln.startswith("LAT_OFF"))
    with pytest.raises(RpcFormatError, match="missing RPC key LAT_OFF"):
        parse_rpc_text(text)


def test_text_bad_number() -> None:
    text = rpc_text(MODEL).replace("LINE_NUM_COEFF_3: ", "LINE_NUM_COEFF_3: x")
    with pytest.raises(RpcFormatError, match="LINE_NUM_COEFF: not a number"):
        parse_rpc_text(text)


def test_text_too_long() -> None:
    with pytest.raises(RpcFormatError, match="over"):
        parse_rpc_text("x" * (MAX_TEXT_BYTES + 1))


def test_read_text_file_errors(tmp_path: Path) -> None:
    big = tmp_path / "big_RPC_ORG.TXT"
    big.write_bytes(b" " * (MAX_TEXT_BYTES + 1))
    with pytest.raises(RpcFormatError, match=r"big_RPC_ORG\.TXT: .* bytes, over"):
        read_rpc_text(big)
    binary = tmp_path / "enc_RPC.TXT"
    binary.write_bytes(b"\x89\xff\x00garbage")
    with pytest.raises(RpcFormatError, match=r"enc_RPC\.TXT: not a plain-text RPC file"):
        read_rpc_text(binary)
    with pytest.raises(RpcFormatError, match="not a regular file"):
        read_rpc_text(tmp_path)
    partial = tmp_path / "p_RPC.TXT"
    partial.write_text("LINE_OFF: 1 pixels\n")
    with pytest.raises(RpcFormatError, match=r"^p_RPC.TXT: "):
        read_rpc_text(partial)


# ---------------------------------------------------------------- image lookup


def _write_image(path: Path, model: RpcModel | None = None) -> None:
    rpcs = RPC.from_gdal(rpc_to_gdal_metadata(model)) if model else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver="GTiff", width=16, height=16, count=1,
                           dtype="uint8", rpcs=rpcs) as dst:  # fmt: skip
            dst.write(np.zeros((1, 16, 16), np.uint8))


def test_read_embedded(tmp_path: Path) -> None:
    img = tmp_path / "scene.tif"
    _write_image(img, MODEL)
    assert_same(read_rpc(img), MODEL)


def test_read_gdal_rpc_txt_sidecar(tmp_path: Path) -> None:
    """GDAL reads ``<stem>_RPC.TXT`` itself and reports its values with units."""
    img = tmp_path / "scene.tif"
    _write_image(img)
    (tmp_path / "scene_RPC.TXT").write_text(rpc_text(MODEL))
    m = read_rpc(img)
    assert_same(m, MODEL)
    assert m.err_bias == 1.25


def test_read_rpc_org_sidecar(tmp_path: Path) -> None:
    img = tmp_path / "C1_BAND_A.tif"
    _write_image(img)
    (tmp_path / "C1_BAND_A_RPC_ORG.TXT").write_text(rpc_text(MODEL))
    # An encoded _RPC.TXT next to it must not be picked up instead.
    (tmp_path / "C1_BAND_A_RPC.TXT").write_bytes(b"\x01\x02\x03")
    assert_same(read_rpc(img), MODEL)


def test_read_shared_band_sidecar(tmp_path: Path) -> None:
    img = tmp_path / "BAND3.tif"
    _write_image(img)
    (tmp_path / "BAND_RPC.txt").write_text(rpc_text(MODEL))
    assert_same(read_rpc(img), MODEL)


def test_shared_band_sidecar_only_for_band_images(tmp_path: Path) -> None:
    img = tmp_path / "other.tif"
    _write_image(img)
    (tmp_path / "BAND_RPC.txt").write_text(rpc_text(MODEL))
    with pytest.raises(RpcFormatError, match=r"other\.tif: no RPC found"):
        read_rpc(img)


def test_read_invalid_embedded(tmp_path: Path) -> None:
    img = tmp_path / "bad.tif"
    _write_image(img, MODEL)
    with rasterio.open(img, "r+") as dst:
        dst.update_tags(ns="RPC", LINE_SCALE="0")
    with pytest.raises(RpcFormatError, match=r"bad\.tif: line_scale: must be non-zero"):
        read_rpc(img)


def test_written_text_reads_back_exactly(tmp_path: Path) -> None:
    """:func:`rpc_to_text` round-trips through our parser and through GDAL's sidecar reader."""
    assert_same(parse_rpc_text(rpc_to_text(MODEL)), MODEL)
    img = tmp_path / "scene.tif"
    _write_image(img)
    (tmp_path / "scene_RPC.TXT").write_text(rpc_to_text(MODEL))
    m = read_rpc(img)
    assert_same(m, MODEL)
    np.testing.assert_array_equal(m.coeffs, MODEL.coeffs)
    unknown = parse_rpc_text(rpc_to_text(RpcModel.from_coefficients(
        dict(zip(COEFFS, MODEL.coeffs.T, strict=True)),
        **{k: getattr(MODEL, k) for k in SCALARS},
    )))  # fmt: skip
    assert math.isnan(unknown.err_bias)
    assert math.isnan(unknown.err_rand)
