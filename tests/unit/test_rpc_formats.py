"""Every supplier's RPC layout reads back exactly, and every writer round-trips."""

from __future__ import annotations

import io
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import rasterio
import rasterio.shutil
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.errors import NotGeoreferencedWarning

from georeg.geometry import RpcModel
from georeg.geometry.synthetic import SMALL_SCENE, scene_model
from georeg.parsers.rpc import RpcFormatError, read_rpc, rpc_to_gdal_metadata, rpc_to_text
from georeg.parsers.rpc_write import (
    MAX_NITF_ERROR_PX,
    TRE_LENGTH,
    RpcFormat,
    format_for,
    nitf_rpc_tres,
    rpc00b,
    rpc_from_rpc00b,
    rpc_to_rpb,
    write_rpc,
)

MODEL = scene_model()
#: A model as a correction leaves it: offsets and scales off the round values.
CORRECTED = MODEL.reframed(
    (MODEL.lon_off + 1.3e-5, MODEL.lat_off - 0.7e-5, MODEL.height_off + 0.4, MODEL.lon_scale,
     MODEL.lat_scale, MODEL.height_scale),
    (MODEL.line_off, MODEL.samp_off, MODEL.line_scale, MODEL.samp_scale),
    origin=(0.37, -1.21),
)  # fmt: skip


def max_error_px(a: RpcModel, b: RpcModel) -> float:
    """Largest (line, sample) difference over ``a``'s validity box."""
    t = np.linspace(-1.0, 1.0, 9)
    u, v, w = (g.ravel() for g in np.meshgrid(t, t, t, indexing="ij"))
    lon, lat = u * a.lon_scale + a.lon_off, v * a.lat_scale + a.lat_off
    h = w * a.height_scale + a.height_off
    return float(np.abs(np.subtract(a.ground_to_image(lon, lat, h),
                                    b.ground_to_image(lon, lat, h))).max())  # fmt: skip


def _image(path: Path, driver: str = "GTiff", rpc: RpcModel | None = None) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver=driver, width=16, height=16, count=1,
                           dtype="uint8") as dst:  # fmt: skip
            dst.write(np.zeros((1, 16, 16), np.uint8))
            if rpc is not None:
                dst.update_tags(ns="RPC", **rpc_to_gdal_metadata(rpc))
    return path


def _nitf(folder: Path, rpc: RpcModel = MODEL) -> Path:
    """A NITF 2.1 image with an RPC00B TRE and nothing else. GDAL writes the TRE, then
    it is replaced by this module's (GDAL rounds the offsets in place)."""
    tif = _image(folder / "src.tif", rpc=rpc)
    out = folder / "image.ntf"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        rasterio.shutil.copy(tif, out, driver="NITF")
    out.with_name(out.name + ".aux.xml").unlink(missing_ok=True)  # the TRE only
    tif.unlink()
    data = bytearray(out.read_bytes())
    ((at, _),) = nitf_rpc_tres(io.BytesIO(data))
    data[at : at + TRE_LENGTH] = rpc00b(rpc)[0]
    out.write_bytes(bytes(data))
    return out


# ------------------------------------------------------------------ reading layouts


def _maxar_xml(folder: Path) -> Path:
    """Maxar's ``<isd>`` XML with the RPB block, no ``.RPB`` file."""
    md = rpc_to_gdal_metadata(MODEL)
    names = (("ERRBIAS", "ERR_BIAS"), ("ERRRAND", "ERR_RAND"), ("LINEOFFSET", "LINE_OFF"),
             ("SAMPOFFSET", "SAMP_OFF"), ("LATOFFSET", "LAT_OFF"), ("LONGOFFSET", "LONG_OFF"),
             ("HEIGHTOFFSET", "HEIGHT_OFF"), ("LINESCALE", "LINE_SCALE"),
             ("SAMPSCALE", "SAMP_SCALE"), ("LATSCALE", "LAT_SCALE"),
             ("LONGSCALE", "LONG_SCALE"), ("HEIGHTSCALE", "HEIGHT_SCALE"))  # fmt: skip
    body = "".join(f"<{a}>{md[b]}</{a}>" for a, b in names)
    for a, b in (("LINENUMCOEF", "LINE_NUM_COEFF"), ("LINEDENCOEF", "LINE_DEN_COEFF"),
                 ("SAMPNUMCOEF", "SAMP_NUM_COEFF"), ("SAMPDENCOEF", "SAMP_DEN_COEFF")):  # fmt: skip
        body += f"<{a}List><{a}>{md[b]}</{a}></{a}List>"
    (folder / "16OCT01-P1BS.XML").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<isd><RPB><SATID>WV03</SATID>'
        f"<BANDID>P</BANDID><SPECID>RPC00B</SPECID><IMAGE>{body}</IMAGE></RPB></isd>\n"
    )
    return _image(folder / "16OCT01-P1BS.TIF")


def _dimap_rpc(profile: str, origin: int) -> Callable[[Path], Path]:
    """Pléiades (pixel (1, 1) at the corner) or Pléiades Neo (0, 0) ``RPC_*.XML``."""

    def make(folder: Path) -> Path:
        md = rpc_to_gdal_metadata(MODEL)
        name = "PHR1B_P_202001011030000_SEN_1-1"
        inverse = "".join(
            f"<{k}_{i}>{v}</{k}_{i}>"
            for k in ("SAMP_NUM_COEFF", "SAMP_DEN_COEFF", "LINE_NUM_COEFF", "LINE_DEN_COEFF")
            for i, v in enumerate(md[k].split(), start=1)
        )
        validity = "".join(
            f"<{k}>{float(md[k]) + (origin if k in ('LINE_OFF', 'SAMP_OFF') else 0)!r}</{k}>"
            for k in ("LONG_SCALE", "LONG_OFF", "LAT_SCALE", "LAT_OFF", "HEIGHT_SCALE",
                      "HEIGHT_OFF", "SAMP_SCALE", "SAMP_OFF", "LINE_SCALE", "LINE_OFF")
        )  # fmt: skip
        (folder / f"RPC_{name}.XML").write_text(
            '<?xml version="1.0"?>\n<Dimap_Document><Metadata_Identification>'
            '<METADATA_FORMAT version="2.0">DIMAP</METADATA_FORMAT>'
            f"<METADATA_PROFILE>{profile}</METADATA_PROFILE></Metadata_Identification>"
            f"<Rational_Function_Model><Global_RFM><Inverse_Model>{inverse}</Inverse_Model>"
            f"<RFM_Validity>{validity}</RFM_Validity></Global_RFM></Rational_Function_Model>"
            "</Dimap_Document>\n"
        )
        return _image(folder / f"IMG_{name}_R1C1.TIF")

    return make


def _sidecar(image: str, sidecar: str, text: Callable[[RpcModel], str]) -> Callable[[Path], Path]:
    def make(folder: Path) -> Path:
        (folder / sidecar).write_text(text(MODEL))
        return _image(folder / image)

    return make


LAYOUTS: dict[str, Callable[[Path], Path]] = {
    "GeoTIFF RPC tag": lambda d: _image(d / "image.tif", rpc=MODEL),
    "NITF RPC00B TRE": _nitf,
    "_RPC.TXT (GeoEye, KOMPSAT, Planet)": _sidecar("po_1.tif", "po_1_RPC.TXT", rpc_to_text),
    "_rpc.txt": _sidecar("po_1.tif", "po_1_rpc.txt", rpc_to_text),
    ".RPB (Maxar)": _sidecar("16OCT01.TIF", "16OCT01.RPB", rpc_to_rpb),
    ".RPC (KOMPSAT)": _sidecar("K3_X.tif", "K3_X.RPC", rpc_to_text),
    ".rpc (EROS)": _sidecar("E1.tif", "E1.rpc", rpc_to_text),
    "Maxar ISD XML": _maxar_xml,
    "Pléiades RPC XML": _dimap_rpc("PHR_SENSOR", 1),
    "Pléiades Neo RPC XML": _dimap_rpc("PNEO_SENSOR", 0),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_supplier_layout_reads_back(tmp_path: Path, layout: str) -> None:
    got = read_rpc(LAYOUTS[layout](tmp_path))
    # The NITF TRE holds 7 significant digits; the others full precision.
    assert max_error_px(MODEL, got) < (MAX_NITF_ERROR_PX if "NITF" in layout else 1e-6)


# ----------------------------------------------------------------------- writing


@pytest.mark.parametrize(
    ("name", "fmt"),
    [("a_RPC.TXT", RpcFormat.TEXT), ("a.rpc", RpcFormat.TEXT), ("a.RPB", RpcFormat.RPB),
     ("a.TIF", RpcFormat.GEOTIFF), ("a.tiff", RpcFormat.GEOTIFF), ("a.NTF", RpcFormat.NITF),
     ("a.nitf", RpcFormat.NITF)],
)  # fmt: skip
def test_format_from_the_name(name: str, fmt: RpcFormat) -> None:
    assert format_for(Path(name)) is fmt


def test_other_names_are_text() -> None:
    assert format_for(Path("corrected")) is RpcFormat.TEXT


@pytest.mark.parametrize(
    ("image", "out"),
    [("po_1.tif", "po_1_RPC.TXT"), ("K3_X.tif", "K3_X.RPC"), ("16OCT01.TIF", "16OCT01.RPB")],
)
def test_sidecars_round_trip_exactly(tmp_path: Path, image: str, out: str) -> None:
    written = write_rpc(CORRECTED, tmp_path / out)
    assert written.error_px == 0.0
    assert max_error_px(CORRECTED, read_rpc(_image(tmp_path / image))) < 1e-6


def test_geotiff_copy_carries_the_new_rpc(tmp_path: Path) -> None:
    src = _image(tmp_path / "in.tif", rpc=MODEL)
    written = write_rpc(CORRECTED, tmp_path / "out.tif", src)
    assert written.format is RpcFormat.GEOTIFF
    assert max_error_px(CORRECTED, read_rpc(tmp_path / "out.tif")) < 1e-6
    assert max_error_px(MODEL, read_rpc(src)) < 1e-6  # the input is untouched


def test_nitf_copy_replaces_only_the_tre(tmp_path: Path) -> None:
    src = _nitf(tmp_path)
    before = src.read_bytes()
    written = write_rpc(CORRECTED, tmp_path / "out.ntf", src)
    after = (tmp_path / "out.ntf").read_bytes()
    assert written.format is RpcFormat.NITF
    assert 0.0 < written.error_px < MAX_NITF_ERROR_PX
    assert len(after) == len(before)
    ((at, tag),) = nitf_rpc_tres(io.BytesIO(after))
    assert tag == "RPC00B"
    assert before[:at] == after[:at]
    assert before[at + TRE_LENGTH :] == after[at + TRE_LENGTH :]
    # GDAL reads what was written; the error is the one reported.
    assert max_error_px(CORRECTED, read_rpc(tmp_path / "out.ntf")) == pytest.approx(
        written.error_px, rel=1e-6
    )
    assert src.read_bytes() == before


def test_nitf_rpc00a_keeps_its_term_order(tmp_path: Path) -> None:
    src = _nitf(tmp_path)
    data = bytearray(src.read_bytes())
    ((at, _),) = nitf_rpc_tres(io.BytesIO(data))
    tre, _ = rpc00b(MODEL, "RPC00A")
    data[at - 11 : at + TRE_LENGTH] = b"RPC00A01041" + tre
    src.write_bytes(bytes(data))
    assert max_error_px(MODEL, read_rpc(src)) < MAX_NITF_ERROR_PX  # GDAL reads RPC00A
    write_rpc(CORRECTED, tmp_path / "out.ntf", src)
    assert nitf_rpc_tres(io.BytesIO((tmp_path / "out.ntf").read_bytes()))[0][1] == "RPC00A"
    assert max_error_px(CORRECTED, read_rpc(tmp_path / "out.ntf")) < MAX_NITF_ERROR_PX


@pytest.mark.parametrize("scene", [None, SMALL_SCENE])
@pytest.mark.parametrize("tag", ["RPC00B", "RPC00A"])
def test_rpc00b_rounds_only_the_coefficients(scene: dict[str, float] | None, tag: str) -> None:
    model = scene_model(scene=scene)
    corrected = model.reframed(
        (model.lon_off + 3e-6, model.lat_off, model.height_off + 0.37, model.lon_scale,
         model.lat_scale, model.height_scale),
        (model.line_off, model.samp_off, model.line_scale, model.samp_scale), origin=(0.5, 0.25),
    )  # fmt: skip
    tre, error = rpc00b(corrected, tag)
    assert len(tre) == TRE_LENGTH
    back = rpc_from_rpc00b(tre, tag)
    # The offsets were moved onto the fields' grid, not rounded in place (GDAL's way,
    # which moves the image by up to half a pixel).
    assert back.line_off == round(back.line_off)
    assert error == pytest.approx(max_error_px(corrected, back), rel=1e-9)
    assert error < MAX_NITF_ERROR_PX


@pytest.mark.parametrize(
    ("change", "message"),
    [({"line_off": -5.0}, "does not fit"), ({"samp_off": 2e5}, "does not fit")],
)
def test_rpc00b_refuses_values_its_fields_cannot_hold(
    change: dict[str, float], message: str
) -> None:
    m = MODEL.reframed(
        (MODEL.lon_off, MODEL.lat_off, MODEL.height_off, MODEL.lon_scale, MODEL.lat_scale,
         MODEL.height_scale),
        (change.get("line_off", MODEL.line_off), change.get("samp_off", MODEL.samp_off),
         MODEL.line_scale, MODEL.samp_scale),
    )  # fmt: skip
    with pytest.raises(RpcFormatError, match=message):
        rpc00b(m)


def test_rpc00b_parse_errors() -> None:
    tre, _ = rpc00b(MODEL)
    with pytest.raises(RpcFormatError, match="bytes, expected"):
        rpc_from_rpc00b(tre[:-1])
    with pytest.raises(RpcFormatError, match="not a number"):
        rpc_from_rpc00b(b"x" + tre[1:20] + b"?" * 12 + tre[32:])
    with pytest.raises(ValueError, match="RPC00A or RPC00B"):
        rpc00b(MODEL, "RPC00C")


def test_nitf_header_errors(tmp_path: Path) -> None:
    with pytest.raises(RpcFormatError, match="not a NITF"):
        nitf_rpc_tres(io.BytesIO(b"GIF89a" + b"\0" * 500))
    good = _nitf(tmp_path).read_bytes()
    data = bytearray(good)
    data[354:360] = b"xxxxxx"  # HL
    with pytest.raises(RpcFormatError, match="malformed"):
        nitf_rpc_tres(io.BytesIO(data))
    hl = int(good[354:360])
    with pytest.raises(RpcFormatError, match="cut short"):
        nitf_rpc_tres(io.BytesIO(good[: hl + 200]))
    data = bytearray(good)
    data[hl : hl + 2] = b"XX"
    with pytest.raises(RpcFormatError, match="does not start with IM"):
        nitf_rpc_tres(io.BytesIO(data))


def test_image_copies_need_the_right_image(tmp_path: Path) -> None:
    tif = _image(tmp_path / "in.tif", rpc=MODEL)
    with pytest.raises(ValueError, match="pass the image"):
        write_rpc(MODEL, tmp_path / "out.ntf")
    with pytest.raises(RpcFormatError, match="not a NITF"):
        write_rpc(MODEL, tmp_path / "out.ntf", tif)
    with pytest.raises(RpcFormatError, match="not a GeoTIFF"):
        write_rpc(MODEL, tmp_path / "out.tif", _nitf(tmp_path))
    no_rpc = _image(tmp_path / "plain.ntf", driver="NITF")
    with pytest.raises(RpcFormatError, match="0 RPC TREs"):
        write_rpc(MODEL, tmp_path / "out2.ntf", no_rpc)


def test_rpb_ids_are_checked() -> None:
    with pytest.raises(ValueError, match="sat_id"):
        rpc_to_rpb(MODEL, sat_id='WV"; x')


def test_coefficients_outside_the_field() -> None:
    from georeg.parsers import rpc_write  # noqa: PLC0415

    assert rpc_write._coeff(3.2e-11) == "+0.000000E+0"  # no effect on any pixel
    assert rpc_write._coeff(-1.25e-3) == "-1.250000E-3"
    with pytest.raises(RpcFormatError, match="too large"):
        rpc_write._coeff(1e10)
    tre = bytearray(rpc00b(MODEL)[0])
    tre[321 : 321 + 12 * 20] = b"+0.000000E+0" * 20  # a line denominator of zeros
    with pytest.raises(RpcFormatError, match="all coefficients are zero"):
        rpc_from_rpc00b(bytes(tre))


def _copy_nitf(folder: Path, name: str, rpc: RpcModel | None = MODEL, **options: str) -> Path:
    tif = _image(folder / f"{name}.tif", rpc=rpc)
    out = folder / f"{name}.ntf"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        rasterio.shutil.copy(tif, out, driver="NITF", **options)
    out.with_name(out.name + ".aux.xml").unlink(missing_ok=True)
    return out


def test_nitf_2_0_with_and_without_a_downgrade_event(tmp_path: Path) -> None:
    # GDAL writes NITF 2.1 only. Its security fields take as many bytes as 2.0's, in the
    # file header and the image subheader, so blanking them gives a NITF 2.0 file.
    data = bytearray(_copy_nitf(tmp_path, "v20").read_bytes())
    hl = int(data[354:360])
    data[4:9] = b"02.00"
    for at in (119, hl + 123):
        data[at : at + 167] = b"U" + b" " * 166
    data = bytes(data)
    ((at, tag),) = nitf_rpc_tres(io.BytesIO(data))
    assert data[at - 11 : at] == b"RPC00B01041"
    # The optional downgrade event adds 40 bytes to the file header.
    fl = int(data[342:354])
    grown = (data[:280] + b"999998" + b" " * 40 + data[286:342] + b"%012d%06d" % (fl + 40, hl + 40)
             + data[360:])  # fmt: skip
    assert nitf_rpc_tres(io.BytesIO(grown)) == [(at + 40, tag)]


def test_rpc_text_in_a_comment_is_not_a_tre(tmp_path: Path) -> None:
    # The tag's bytes in an image comment (ICOM) are not a TRE: the TRE list is walked.
    fake = "RPC00B01041" + "9" * 69
    assert nitf_rpc_tres(io.BytesIO(_copy_nitf(tmp_path, "c", None, ICOM=fake).read_bytes())) == []
    found = nitf_rpc_tres(io.BytesIO(_copy_nitf(tmp_path, "d", ICOM=fake).read_bytes()))
    assert [tag for _, tag in found] == ["RPC00B"]


def test_nitf_write_refuses_a_model_it_would_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from georeg.parsers import rpc_write  # noqa: PLC0415

    monkeypatch.setattr(rpc_write, "MAX_NITF_ERROR_PX", 0.0)
    with pytest.raises(RpcFormatError, match="would move the model"):
        write_rpc(CORRECTED, tmp_path / "out.ntf", _nitf(tmp_path))
    assert not (tmp_path / "out.ntf").exists()


@settings(max_examples=40, deadline=None)
@given(
    st.tuples(st.floats(-1e-3, 1e-3), st.floats(-1e-3, 1e-3), st.floats(-50, 50),
              st.floats(-40, 40), st.floats(-40, 40), st.floats(0.9, 1.3))
)  # fmt: skip
def test_rpc00b_keeps_any_correction_within_its_cap(
    change: tuple[float, float, float, float, float, float],
) -> None:
    dlon, dlat, dh, line, samp, grow = change
    m = MODEL.reframed(
        (MODEL.lon_off + dlon, MODEL.lat_off + dlat, MODEL.height_off + dh,
         MODEL.lon_scale * grow, MODEL.lat_scale * grow, MODEL.height_scale * grow),
        (MODEL.line_off, MODEL.samp_off, MODEL.line_scale * grow, MODEL.samp_scale * grow),
        origin=(line, samp),
    )  # fmt: skip
    tre, error = rpc00b(m)
    back = rpc_from_rpc00b(tre)
    assert error == pytest.approx(max_error_px(m, back), rel=1e-2)  # 11^3 vs 9^3 points
    assert error < MAX_NITF_ERROR_PX
    # The written box holds the model's own.
    for field in ("lon", "lat", "height", "line", "samp"):
        off, scale = getattr(m, f"{field}_off"), getattr(m, f"{field}_scale")
        b_off, b_scale = getattr(back, f"{field}_off"), getattr(back, f"{field}_scale")
        assert b_off - b_scale <= off - scale + 1e-9
        assert b_off + b_scale >= off + scale - 1e-9
