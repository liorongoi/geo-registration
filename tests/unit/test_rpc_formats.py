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
import rasterio.transform
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.errors import NotGeoreferencedWarning

from georeg.geometry import RpcModel
from georeg.geometry.rpc import COEFFS, N_TERMS, SCALARS
from georeg.geometry.rpc import max_image_difference as max_error_px
from georeg.geometry.synthetic import SMALL_SCENE, scene_model
from georeg.parsers.rpc import RpcFormatError, read_rpc, rpc_to_gdal_metadata, rpc_to_text
from georeg.parsers.rpc_dimap import MAX_DIRECT_ERROR_PX, fit_direct
from georeg.parsers.rpc_write import (
    MAX_NITF_ERROR_PX,
    TRE_LENGTH,
    RpcFormat,
    check_image_copy,
    format_for,
    nitf_rpc_tres,
    rpc00b,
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


def _image(path: Path, driver: str = "GTiff", rpc: RpcModel | None = None) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver=driver, width=16, height=16, count=1,
                           dtype="uint8") as dst:  # fmt: skip
            dst.write(np.zeros((1, 16, 16), np.uint8))
            if rpc is not None:
                dst.update_tags(ns="RPC", **rpc_to_gdal_metadata(rpc))
    return path


def _copy_nitf(folder: Path, name: str, rpc: RpcModel | None = MODEL, **options: str) -> Path:
    tif = _image(folder / f"{name}.tif", rpc=rpc)
    out = folder / f"{name}.ntf"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        rasterio.shutil.copy(tif, out, driver="NITF", **options)
    out.with_name(out.name + ".aux.xml").unlink(missing_ok=True)
    return out


def _nitf(folder: Path, rpc: RpcModel = MODEL) -> Path:
    """A NITF 2.1 image with an RPC00B TRE and nothing else. GDAL writes the TRE, then
    it is replaced by this module's (GDAL rounds the offsets in place)."""
    out = _copy_nitf(folder, "image", rpc)
    data = bytearray(out.read_bytes())
    ((at, _),) = nitf_rpc_tres(io.BytesIO(data))
    data[at : at + TRE_LENGTH] = rpc00b(rpc)[0]
    out.write_bytes(bytes(data))
    return out


def parse_rpc00b(data: bytes, tag: str = "RPC00B") -> RpcModel:
    """The model in a TRE's data, read with the field widths of the NITF standard."""
    assert len(data) == TRE_LENGTH
    text = data.decode("ascii")
    pos, values = 0, []
    for w in (1, 7, 7, 6, 5, 8, 9, 5, 6, 5, 8, 9, 5):
        values.append(float(text[pos : pos + w]))
        pos += w
    cs = np.array([float(text[pos + 12 * i : pos + 12 * i + 12]) for i in range(4 * N_TERMS)])
    cs = cs.reshape(4, N_TERMS).T
    if tag == "RPC00A":  # GDAL's map: RPC00B's term i is RPC00A's term _IN_A[i]
        cs = cs[[0, 1, 2, 3, 4, 5, 6, 10, 7, 8, 9, 11, 14, 17, 12, 15, 18, 13, 16, 19]]
    order = ("line_off", "samp_off", "lat_off", "lon_off", "height_off", "line_scale",
             "samp_scale", "lat_scale", "lon_scale", "height_scale")  # the TRE's order  # fmt: skip
    assert set(order) == set(SCALARS)
    return RpcModel.from_coefficients(dict(zip(COEFFS, cs.T, strict=True)),
                                      **dict(zip(order, values[3:], strict=True)))  # fmt: skip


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


DIMAP_NAME = "PHR1B_P_202001011030000_SEN_1-1"


def dimap_xml(model: RpcModel, profile: str, origin: int) -> str:
    """A Pléiades (pixel (1, 1) at the corner) or Pléiades Neo ((0, 0)) ``RPC_*.XML``,
    with both models, a comment and an attribute holding ``>``."""
    md = rpc_to_gdal_metadata(model)
    neo = profile == "PNEO_SENSOR"
    inverse_tag, direct_tag = (("GroundtoImage_Values", "ImagetoGround_Values") if neo
                               else ("Inverse_Model", "Direct_Model"))  # fmt: skip
    inverse = "".join(
        f"<{k}_{i}>{v}</{k}_{i}>"
        for k in ("SAMP_NUM_COEFF", "SAMP_DEN_COEFF", "LINE_NUM_COEFF", "LINE_DEN_COEFF")
        for i, v in enumerate(md[k].split(), start=1)
    )
    names = ("LON", "LAT") if neo else ("SAMP", "LINE")
    coeffs, _ = fit_direct(model)
    direct = "".join(
        f"<{name}_COEFF_{i + 1}>{coeffs[i, col]!r}</{name}_COEFF_{i + 1}>"
        for col, name in enumerate((f"{names[0]}_NUM", f"{names[0]}_DEN", f"{names[1]}_NUM",
                                    f"{names[1]}_DEN"))
        for i in range(20)
    )  # fmt: skip
    validity = "".join(
        f"<{k}>{float(md[k]) + (origin if k in ('LINE_OFF', 'SAMP_OFF') else 0)!r}</{k}>"
        for k in ("LONG_SCALE", "LONG_OFF", "LAT_SCALE", "LAT_OFF", "HEIGHT_SCALE",
                  "HEIGHT_OFF", "SAMP_SCALE", "SAMP_OFF", "LINE_SCALE", "LINE_OFF")
    )  # fmt: skip
    return (
        '<?xml version="1.0"?>\n<Dimap_Document><!-- supplier note -->'
        '<Metadata_Identification><METADATA_FORMAT version="2.0" note="a>b">DIMAP'
        f"</METADATA_FORMAT><METADATA_PROFILE>{profile}</METADATA_PROFILE>"
        "</Metadata_Identification><Rational_Function_Model><Global_RFM>"
        f"<{direct_tag}>{direct}<ERR_BIAS_X>0.5</ERR_BIAS_X></{direct_tag}>"
        f"<{inverse_tag}>{inverse}<ERR_BIAS_ROW>1.5</ERR_BIAS_ROW></{inverse_tag}>"
        f"<RFM_Validity>{validity}</RFM_Validity></Global_RFM></Rational_Function_Model>"
        "</Dimap_Document>\n"
    )


def _dimap_rpc(profile: str, origin: int) -> Callable[[Path], Path]:
    def make(folder: Path) -> Path:
        (folder / f"RPC_{DIMAP_NAME}.XML").write_text(dimap_xml(MODEL, profile, origin))
        return _image(folder / f"IMG_{DIMAP_NAME}_R1C1.TIF")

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
    assert write_rpc(CORRECTED, tmp_path / out, tmp_path / image) == 0.0
    assert max_error_px(CORRECTED, read_rpc(_image(tmp_path / image))) < 1e-6


def test_geotiff_copy_carries_the_new_rpc(tmp_path: Path) -> None:
    src = _image(tmp_path / "in.tif", rpc=MODEL)
    assert write_rpc(CORRECTED, tmp_path / "out.tif", src) == 0.0
    assert max_error_px(CORRECTED, read_rpc(tmp_path / "out.tif")) < 1e-6
    assert max_error_px(MODEL, read_rpc(src)) < 1e-6  # the input is untouched


def test_nitf_copy_replaces_only_the_tre(tmp_path: Path) -> None:
    src = _nitf(tmp_path)
    before = src.read_bytes()
    error = write_rpc(CORRECTED, tmp_path / "out.ntf", src)
    after = (tmp_path / "out.ntf").read_bytes()
    assert 0.0 < error < MAX_NITF_ERROR_PX
    assert len(after) == len(before)
    ((at, tag),) = nitf_rpc_tres(io.BytesIO(after))
    assert tag == "RPC00B"
    assert before[:at] == after[:at]
    assert before[at + TRE_LENGTH :] == after[at + TRE_LENGTH :]
    # GDAL reads what was written; the error is the one reported.
    assert max_error_px(CORRECTED, read_rpc(tmp_path / "out.ntf")) == pytest.approx(error, rel=1e-6)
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
    back = parse_rpc00b(tre, tag)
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
    with pytest.raises(RpcFormatError, match="not a NITF"):
        write_rpc(MODEL, tmp_path / "out.ntf", tif)
    with pytest.raises(RpcFormatError, match="not a GeoTIFF"):
        write_rpc(MODEL, tmp_path / "out.tif", _nitf(tmp_path))
    no_rpc = _image(tmp_path / "plain.ntf", driver="NITF")
    with pytest.raises(RpcFormatError, match="0 RPC TREs"):
        write_rpc(MODEL, tmp_path / "out2.ntf", no_rpc)


def test_coefficients_outside_the_field() -> None:
    from georeg.parsers import rpc_write  # noqa: PLC0415

    assert rpc_write._coeff(3.2e-11) == "+0.000000E+0"  # no effect on any pixel
    assert rpc_write._coeff(-1.25e-3) == "-1.250000E-3"
    with pytest.raises(RpcFormatError, match="too large"):
        rpc_write._coeff(1e10)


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
    back = parse_rpc00b(tre)
    assert error == pytest.approx(max_error_px(m, back), rel=1e-9)
    assert error < MAX_NITF_ERROR_PX
    # The written box holds the model's own.
    for field in ("lon", "lat", "height", "line", "samp"):
        off, scale = getattr(m, f"{field}_off"), getattr(m, f"{field}_scale")
        b_off, b_scale = getattr(back, f"{field}_off"), getattr(back, f"{field}_scale")
        assert b_off - b_scale <= off - scale + 1e-9
        assert b_off + b_scale >= off + scale - 1e-9


def _rich_nitf(folder: Path, kind: str) -> Path:
    """A NITF with the image subheader's optional fields: corner coordinates (IGEOLO), a
    compression rate (COMRAT), over nine bands (XBANDS) or a colour table (LUTs)."""
    profile: dict[str, object] = {"driver": "GTiff", "width": 64, "height": 64, "count": 1,
                                  "dtype": "uint8"}  # fmt: skip
    options: dict[str, str] = {}
    if kind == "geolocated":
        corner = rasterio.transform.from_origin(35.0, 32.0, 1e-4, 1e-4)
        profile |= {"crs": "EPSG:4326", "transform": corner}
    elif kind == "compressed":
        options["IC"] = "C3"
    elif kind == "many bands":
        profile["count"] = 10
    tif = folder / f"{kind}.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(tif, "w", **profile) as dst:  # type: ignore[arg-type]
            dst.write(np.zeros((dst.count, 64, 64), np.uint8))
            dst.update_tags(ns="RPC", **rpc_to_gdal_metadata(MODEL))
            if kind == "colour table":
                dst.write_colormap(1, {0: (0, 0, 0, 255), 1: (255, 0, 0, 255)})
        out = folder / f"{kind}.ntf"
        rasterio.shutil.copy(tif, out, driver="NITF", **options)
    return out


@pytest.mark.parametrize("kind", ["geolocated", "compressed", "many bands", "colour table"])
def test_rpc_tre_found_past_optional_subheader_fields(tmp_path: Path, kind: str) -> None:
    data = _rich_nitf(tmp_path, kind).read_bytes()
    ((at, tag),) = nitf_rpc_tres(io.BytesIO(data))
    assert (tag, data[at - 11 : at]) == ("RPC00B", b"RPC00B01041")


def test_rpc_tre_of_the_wrong_length(tmp_path: Path) -> None:
    data = bytearray(_nitf(tmp_path).read_bytes())
    ((at, _),) = nitf_rpc_tres(io.BytesIO(data))
    data[at - 5 : at] = b"01040"
    with pytest.raises(RpcFormatError, match="1040 bytes"):
        nitf_rpc_tres(io.BytesIO(data))
    data[at - 5 : at] = b"-1000"  # a negative length would walk backwards
    with pytest.raises(RpcFormatError, match="not a count"):
        nitf_rpc_tres(io.BytesIO(data))
    data[at - 5 : at] = b"99999"
    with pytest.raises(RpcFormatError, match="runs past its TRE area"):
        nitf_rpc_tres(io.BytesIO(data))


def test_check_image_copy(tmp_path: Path) -> None:
    check_image_copy(RpcFormat.NITF, _nitf(tmp_path))
    check_image_copy(RpcFormat.GEOTIFF, _image(tmp_path / "a.tif", rpc=MODEL))
    check_image_copy(RpcFormat.TEXT, tmp_path / "anything")  # no image to check
    with pytest.raises(RpcFormatError, match="0 RPC TREs"):
        check_image_copy(RpcFormat.NITF, _copy_nitf(tmp_path, "plain", None))


def test_zero_coefficient() -> None:
    from georeg.parsers import rpc_write  # noqa: PLC0415

    assert rpc_write._coeff(0.0) == "+0.000000E+0"


@pytest.mark.parametrize(("profile", "origin"), [("PHR_SENSOR", 1), ("PNEO_SENSOR", 0)])
def test_dimap_copy_carries_both_models(tmp_path: Path, profile: str, origin: int) -> None:
    import xml.etree.ElementTree as ET  # noqa: PLC0415 (our own test file)

    src = _dimap_rpc(profile, origin)(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / f"RPC_{DIMAP_NAME}.XML"
    error = write_rpc(CORRECTED, out, src)
    assert 0.0 < error < MAX_DIRECT_ERROR_PX
    text = out.read_text()
    assert "<!-- supplier note -->" in text
    assert 'note="a>b"' in text
    assert "<ERR_BIAS_ROW>1.5</ERR_BIAS_ROW>" in text
    # GDAL reads the new ground-to-image model, in its own pixel convention.
    _image(out_dir / src.name)
    assert max_error_px(CORRECTED, read_rpc(out_dir / src.name)) < 1e-6
    # The image-to-ground model is the one fitted to the new model.
    root = ET.fromstring(text)  # noqa: S314 (our own test file)
    direct = root.find(".//ImagetoGround_Values" if origin == 0 else ".//Direct_Model")
    assert direct is not None
    names = ("LON_NUM", "LON_DEN", "LAT_NUM", "LAT_DEN") if origin == 0 else (
        "SAMP_NUM", "SAMP_DEN", "LINE_NUM", "LINE_DEN")  # fmt: skip
    got = np.array([[float(direct.findtext(f"{n}_COEFF_{i}") or "nan") for n in names]
                    for i in range(1, 21)])  # fmt: skip
    np.testing.assert_array_equal(got, fit_direct(CORRECTED)[0])


def test_dimap_keeps_the_text_of_unchanged_values(tmp_path: Path) -> None:
    # The model GDAL read, written back: only the refitted image-to-ground model changes.
    src = _dimap_rpc("PHR_SENSOR", 1)(tmp_path)
    rpc = tmp_path / f"RPC_{DIMAP_NAME}.XML"
    out = tmp_path / "out.xml"
    write_rpc(read_rpc(src), out, src)
    before, after = rpc.read_text(), out.read_text()
    cut = before.index("<Inverse_Model>")
    assert after[: after.index("<Inverse_Model>")] != before[:cut]  # Direct_Model refitted
    assert after[after.index("<Inverse_Model>") :] == before[cut:]


def test_dimap_errors(tmp_path: Path) -> None:
    src = _dimap_rpc("PHR_SENSOR", 1)(tmp_path)
    rpc = tmp_path / f"RPC_{DIMAP_NAME}.XML"
    good = rpc.read_text()
    out = tmp_path / "out.xml"
    for broken, message in (
        (good.replace("<Dimap_Document>", '<!DOCTYPE d [<!ENTITY x "y">]><Dimap_Document>', 1),
         "DOCTYPE"),
        (good.replace("<LINE_SCALE>", "<LINE_SCALE_X>").replace("</LINE_SCALE>",
                                                               "</LINE_SCALE_X>"), "LINE_SCALE"),
        (good.replace("Inverse_Model", "Other_Model"), "no ground-to-image"),
        # In the image-to-ground model, which comes first (GDAL reads only the other).
        (good.replace("<SAMP_NUM_COEFF_3>", "<SAMP_NUM_X>", 1).replace(
            "</SAMP_NUM_COEFF_3>", "</SAMP_NUM_X>", 1), "no Direct_Model/SAMP_NUM_COEFF_3"),
        (good[:-30], "not XML"),
        (good.replace("<LINE_OFF>", "<LINE_OFF>x", 1), "LINE_OFF is not a number"),
    ):  # fmt: skip
        rpc.write_text(broken)
        with pytest.raises(RpcFormatError, match=message):
            write_rpc(CORRECTED, out, src)
    rpc.write_text(good.replace("Inverse_Model", "Other_Model"))
    with pytest.raises(RpcFormatError, match="no ground-to-image"):  # before the run
        check_image_copy(RpcFormat.DIMAP, src)
    rpc.unlink()
    with pytest.raises(RpcFormatError, match="0 DIMAP"):
        check_image_copy(RpcFormat.DIMAP, _image(tmp_path / "plain.tif"))


def test_dimap_doctype_refused_in_any_encoding() -> None:
    from georeg.parsers.rpc_dimap import _leaf_spans  # noqa: PLC0415

    doc = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE d [<!ENTITY x "y">]><d>&x;</d>'
    with pytest.raises(RpcFormatError, match="DOCTYPE"):
        _leaf_spans(doc.encode("utf-16"))


def test_dimap_without_an_image_to_ground_model(tmp_path: Path) -> None:
    src = _dimap_rpc("PHR_SENSOR", 1)(tmp_path)
    rpc = tmp_path / f"RPC_{DIMAP_NAME}.XML"
    text = rpc.read_text()
    a, b = text.index("<Direct_Model>"), text.index("</Direct_Model>") + len("</Direct_Model>")
    rpc.write_text(text[:a] + text[b:])
    assert write_rpc(CORRECTED, tmp_path / "out.xml", src) == 0.0


def test_dimap_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from georeg.parsers import rpc_dimap  # noqa: PLC0415

    src = _dimap_rpc("PHR_SENSOR", 1)(tmp_path)
    rpc = tmp_path / f"RPC_{DIMAP_NAME}.XML"
    good = rpc.read_text()
    out = tmp_path / "out.xml"
    # A second image-to-ground block (GDAL reads only the other model, so it opens).
    rpc.write_text(good.replace("</Global_RFM>", "<Direct_Model><SAMP_NUM_COEFF_1>1"
                                "</SAMP_NUM_COEFF_1></Direct_Model></Global_RFM>"))  # fmt: skip
    with pytest.raises(RpcFormatError, match="2 Direct_Model/SAMP_NUM_COEFF_1 values"):
        write_rpc(CORRECTED, out, src)
    rpc.write_text(good)
    monkeypatch.setattr(rpc_dimap, "MAX_DIRECT_ERROR_PX", 0.0)
    with pytest.raises(RpcFormatError, match="image-to-ground model is off"):
        write_rpc(CORRECTED, out, src)
    monkeypatch.setattr(rpc_dimap, "MAX_XML_BYTES", 100)
    with pytest.raises(RpcFormatError, match="over 100 bytes"):
        write_rpc(CORRECTED, out, src)


def test_direct_fit_needs_the_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    class Nowhere:
        lon, lat = np.full(3, np.nan), np.full(3, np.nan)

    monkeypatch.setattr(RpcModel, "image_to_ground", lambda *_, **__: Nowhere())
    with pytest.raises(RpcFormatError, match="does not reach the ground"):
        fit_direct(MODEL)


def _cog(folder: Path, compress: str, **options: str) -> Path:
    """A Cloud-Optimized GeoTIFF with an RPC and overviews, as Planet delivers."""
    tif = folder / "plain.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(tif, "w", driver="GTiff", width=600, height=500, count=1,
                           dtype="uint8") as dst:  # fmt: skip
            rng = np.random.default_rng(1)
            dst.write(rng.integers(0, 255, (1, 500, 600), dtype=np.uint8))
            dst.update_tags(ns="RPC", **rpc_to_gdal_metadata(MODEL))
        out = folder / f"cog_{compress}.tif"
        rasterio.shutil.copy(tif, out, driver="COG", COMPRESS=compress, BLOCKSIZE="256",
                             OVERVIEWS="AUTO", **options)  # fmt: skip
    return out


def _pixels_and_layout(path: Path) -> tuple[np.ndarray, str | None, int]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            return src.read(), src.tags(ns="IMAGE_STRUCTURE").get("LAYOUT"), len(src.overviews(1))


@pytest.mark.parametrize("compress", ["DEFLATE", "LZW", "NONE"])
def test_a_cog_copy_stays_a_cog_with_the_same_pixels(tmp_path: Path, compress: str) -> None:
    src = _cog(tmp_path, compress)
    out = tmp_path / "out.tif"
    assert write_rpc(CORRECTED, out, src) == 0.0
    assert max_error_px(CORRECTED, read_rpc(out)) < 1e-6
    pixels, layout, overviews = _pixels_and_layout(out)
    before, _, overviews_before = _pixels_and_layout(src)
    assert layout == "COG"
    assert overviews == overviews_before > 0
    np.testing.assert_array_equal(pixels, before)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([src.name, "out.tif", "plain.tif"])


def test_a_lossy_cog_is_updated_without_re_encoding(tmp_path: Path) -> None:
    src = _cog(tmp_path, "JPEG", QUALITY="75")
    out = tmp_path / "out.tif"
    assert write_rpc(CORRECTED, out, src) == 0.0
    assert max_error_px(CORRECTED, read_rpc(out)) < 1e-6
    np.testing.assert_array_equal(_pixels_and_layout(out)[0], _pixels_and_layout(src)[0])


def test_a_cog_keeps_its_predictor(tmp_path: Path) -> None:
    src = _cog(tmp_path, "DEFLATE", PREDICTOR="2")
    out = tmp_path / "out.tif"
    write_rpc(CORRECTED, out, src)
    with rasterio.open(out) as dst:
        assert dst.tags(ns="IMAGE_STRUCTURE").get("PREDICTOR") == "2"
    np.testing.assert_array_equal(_pixels_and_layout(out)[0], _pixels_and_layout(src)[0])


def test_a_failed_cog_copy_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _cog(tmp_path, "DEFLATE")

    def broken(*args: object, **kw: object) -> None:
        Path(str(args[1])).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(rasterio.shutil, "copy", broken)
    with pytest.raises(OSError, match="disk full"):
        write_rpc(CORRECTED, tmp_path / "out.tif", src)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([src.name, "plain.tif"])
