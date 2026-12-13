"""Write an RPC model in the formats image suppliers deliver it in.

Images come from many suppliers, so a corrected RPC goes out in the format the supplier
used, chosen by the output file's name (:func:`format_for`):

* ``*.txt`` (``<image>_RPC.TXT``) and any other name: ``KEY: value`` text (GeoEye,
  KOMPSAT, Planet, NRSC),
* ``*.rpb``: the Maxar (DigitalGlobe) ``.RPB`` sidecar,
* ``*.rpc``: ``KEY: value`` text under the name KOMPSAT and EROS use,
* ``*.tif`` / ``*.tiff``: a copy of a GeoTIFF input with the RPC in its RPC tag,
* ``*.ntf`` / ``*.nitf``: a copy of a NITF input with its RPC00B (or RPC00A) TRE replaced
  in place, every other byte unchanged,
* ``*.xml`` (``RPC_*.XML``): a copy of the Pléiades, Pléiades Neo or SPOT DIMAP RPC file
  found with the image, its values replaced (see :mod:`georeg.parsers.rpc_dimap`).

Text, ``.RPB`` and GeoTIFF keep full precision. A NITF TRE has fixed-width fields: whole
pixels for the image offsets, 4 decimals of a degree for the ground offsets and 7
significant digits for each coefficient (about 0.01 px on a 20,000-line image). The model
is first renormalised onto offsets and scales those fields hold exactly
(:meth:`RpcModel.reframed`, which is exact: a cubic in shifted and scaled variables is
still a cubic), so only the coefficients are rounded; the error that leaves is measured
over the model's validity box and reported, and the write is refused above
:data:`MAX_NITF_ERROR_PX`. GDAL's own NITF writer rounds the offsets as they are, which
moves the image by up to half a pixel.
"""

from __future__ import annotations

import math
import re
import shutil
import uuid
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, Final, Literal

import numpy as np
import rasterio
import rasterio.shutil

from georeg.geometry.rpc import N_TERMS, RpcModel, max_image_difference
from georeg.parsers.rpc import (
    MAX_TEXT_BYTES,
    RpcFormatError,
    open_image,
    quiet_georef,
    read_rpc_text,
    rpc_from_gdal_metadata,
    rpc_to_gdal_metadata,
    rpc_to_text,
)
from georeg.parsers.rpc_dimap import check_dimap, write_dimap

#: Largest error, in pixels, that rounding a model into a NITF RPC00B TRE may add. Seven
#: significant digits leave about 1e-2 px on a 20,000-line image (a supplier's own TRE
#: carries the same rounding); the cap is the plan's 0.05 px agreement tolerance.
MAX_NITF_ERROR_PX: Final = 0.05


class RpcFormat(StrEnum):
    TEXT = "rpc-text"
    RPB = "rpb"
    GEOTIFF = "geotiff"
    NITF = "nitf"
    DIMAP = "dimap"


_BY_SUFFIX: Final = {
    ".txt": RpcFormat.TEXT,
    ".rpc": RpcFormat.TEXT,
    ".rpb": RpcFormat.RPB,
    ".tif": RpcFormat.GEOTIFF,
    ".tiff": RpcFormat.GEOTIFF,
    ".ntf": RpcFormat.NITF,
    ".nitf": RpcFormat.NITF,
    ".xml": RpcFormat.DIMAP,
}


#: The formats written as a copy of the image (or of its DIMAP), not as a sidecar.
IMAGE_COPY: Final = frozenset({RpcFormat.GEOTIFF, RpcFormat.NITF, RpcFormat.DIMAP})


def format_for(path: Path) -> RpcFormat:
    """The RPC format a file of this name holds: ``_RPC.TXT`` text for any other name."""
    return _BY_SUFFIX.get(path.suffix.lower(), RpcFormat.TEXT)


# ------------------------------------------------------------------------------- .RPB

#: ``.RPB`` names of the GDAL RPC keys, in the order Maxar writes them.
_RPB_NAMES: Final = (
    ("ERR_BIAS", "errBias"), ("ERR_RAND", "errRand"),
    ("LINE_OFF", "lineOffset"), ("SAMP_OFF", "sampOffset"), ("LAT_OFF", "latOffset"),
    ("LONG_OFF", "longOffset"), ("HEIGHT_OFF", "heightOffset"), ("LINE_SCALE", "lineScale"),
    ("SAMP_SCALE", "sampScale"), ("LAT_SCALE", "latScale"), ("LONG_SCALE", "longScale"),
    ("HEIGHT_SCALE", "heightScale"), ("LINE_NUM_COEFF", "lineNumCoef"),
    ("LINE_DEN_COEFF", "lineDenCoef"), ("SAMP_NUM_COEFF", "sampNumCoef"),
    ("SAMP_DEN_COEFF", "sampDenCoef"),
)  # fmt: skip


def rpc_to_rpb(model: RpcModel) -> str:
    """The model as a Maxar ``.RPB`` file, at full precision; GDAL reads it back."""
    md = rpc_to_gdal_metadata(model)
    lines = ['satId = "UNKNOWN";', 'bandId = "P";', 'SpecId = "RPC00B";', "BEGIN_GROUP = IMAGE"]
    for key, name in _RPB_NAMES:
        if key.endswith("_COEFF"):
            values = md[key].split()
            lines.append(f"\t{name} = (")
            lines += [f"\t\t\t{v}," for v in values[:-1]] + [f"\t\t\t{values[-1]});"]
        else:
            lines.append(f"\t{name} = {md[key]};")
    return "\n".join([*lines, "END_GROUP = IMAGE", "END;"]) + "\n"


#: ``name = value;``: a value in parentheses may span lines, any other ends on its line (so
#: ``BEGIN_GROUP = IMAGE``, which has no ``;``, does not swallow the line after it).
_RPB_VALUE = re.compile(r"^\s*(\w+)\s*=\s*(\([^)]*\)|[^;\n]*);", re.MULTILINE)


def parse_rpb(text: str) -> RpcModel:
    """A Maxar ``.RPB`` file's model, as :func:`rpc_to_rpb` writes it and GDAL reads it."""
    if len(text) > MAX_TEXT_BYTES:
        raise RpcFormatError(f"RPC text is {len(text)} characters, over {MAX_TEXT_BYTES}")
    found = {m.group(1): m.group(2) for m in _RPB_VALUE.finditer(text)}
    md = {key: found[name].strip().strip("()").replace(",", " ")
          for key, name in _RPB_NAMES if name in found}  # fmt: skip
    return rpc_from_gdal_metadata(md)


def read_rpc_file(path: Path) -> RpcModel:
    """The model in an RPC sidecar: an ``.RPB``, or ``_RPC.TXT``-style text."""
    if path.suffix.lower() != ".rpb":
        return read_rpc_text(path)
    if not path.is_file():
        raise RpcFormatError(f"{path.name}: not a regular file")
    with path.open("rb") as f:
        data = f.read(MAX_TEXT_BYTES + 1)
    try:
        return parse_rpb(data.decode("ascii"))
    except UnicodeDecodeError:
        raise RpcFormatError(f"{path.name}: not a plain-text RPC file") from None
    except RpcFormatError as e:
        raise RpcFormatError(f"{path.name}: {e}") from None


# --------------------------------------------------------------------------- RPC00B

#: RPC00A orders the 20 terms differently: RPC00B's term ``i`` is RPC00A's term
#: ``_IN_A[i]`` (GDAL's map, from its NITF reader; GDAL ticket 2040).
_IN_A: Final = [0, 1, 2, 3, 4, 5, 6, 10, 7, 8, 9, 11, 14, 17, 12, 15, 18, 13, 16, 19]
TRE_LENGTH: Final = 1041


def _fixed(value: float, width: int, decimals: int, *, signed: bool) -> str:
    text = f"{value:+0{width}.{decimals}f}" if signed else f"{value:0{width}.{decimals}f}"
    if len(text) != width or (not signed and text.startswith("-")):
        raise RpcFormatError(f"{value} does not fit a {width}-character NITF RPC field")
    return text


def _coeff(value: float) -> str:
    """``±N.NNNNNNE±N``: 7 significant digits and a one-digit exponent."""
    if value == 0.0:
        return "+0.000000E+0"
    mantissa, exponent = f"{value:+.6E}".split("E")
    e = int(exponent)
    if e < -9:  # below 1e-9 of the term's scale: no effect on any pixel
        return "+0.000000E+0"
    if e > 9:
        raise RpcFormatError(f"coefficient {value} is too large for a NITF RPC field")
    return f"{mantissa}E{e:+d}"


def _nitf_frame(model: RpcModel) -> RpcModel:
    """The model renormalised onto offsets and scales the TRE's fields hold exactly,
    covering at least its own validity box."""

    def up(x: float, decimals: int) -> float:
        return float(math.ceil(abs(x) * 10**decimals) / 10**decimals)

    m = model
    offs = (round(m.lon_off, 4), round(m.lat_off, 4), float(round(m.height_off)),
            float(round(m.line_off)), float(round(m.samp_off)))  # fmt: skip
    # Each scale grows by the offset's move, so the new box holds the old one.
    old = ((m.lon_off, m.lon_scale, 4), (m.lat_off, m.lat_scale, 4),
           (m.height_off, m.height_scale, 0), (m.line_off, m.line_scale, 0),
           (m.samp_off, m.samp_scale, 0))  # fmt: skip
    lon_s, lat_s, h_s, line_s, samp_s = (
        up(abs(s) + abs(o - new), d) for (o, s, d), new in zip(old, offs, strict=True)
    )
    lon, lat, h, line, samp = offs
    return model.reframed((lon, lat, h, lon_s, lat_s, h_s), (line, samp, line_s, samp_s))


RpcTag = Literal["RPC00A", "RPC00B"]


def rpc00b(model: RpcModel, tag: RpcTag = "RPC00B") -> tuple[bytes, float]:
    """The model as the data of a NITF ``RPC00B`` (or ``RPC00A``) TRE, and the largest
    error its rounding adds, in pixels."""
    m = _nitf_frame(model)
    # One common factor on numerator and denominator leaves the ratio as it is; with the
    # denominators' constant term at 1, as suppliers write them, rounding treats each
    # term alike.
    c = m.coeffs.copy()
    for k in (0, 2):
        if c[0, k + 1] != 0.0:
            c[:, k : k + 2] /= c[0, k + 1]
    text = [[_coeff(x) for x in col] for col in c.T]  # each column in RPC00B term order
    written = m.with_coeffs(np.array([[float(x) for x in col] for col in text]).T)
    error = max_image_difference(model, written)

    def err(v: float) -> str:
        # The field has no "unknown" (the other formats write -1): 0 stands for it.
        return _fixed(v if math.isfinite(v) else 0.0, 7, 2, signed=False)

    fields = [
        "1", err(model.err_bias), err(model.err_rand),
        _fixed(m.line_off, 6, 0, signed=False), _fixed(m.samp_off, 5, 0, signed=False),
        _fixed(m.lat_off, 8, 4, signed=True), _fixed(m.lon_off, 9, 4, signed=True),
        _fixed(m.height_off, 5, 0, signed=True),
        _fixed(m.line_scale, 6, 0, signed=False), _fixed(m.samp_scale, 5, 0, signed=False),
        _fixed(m.lat_scale, 8, 4, signed=True), _fixed(m.lon_scale, 9, 4, signed=True),
        _fixed(m.height_scale, 5, 0, signed=True),
    ]  # fmt: skip
    for col in text:
        if tag == "RPC00A":  # RPC00A's term _IN_A[i] is RPC00B's term i
            col = [col[_IN_A.index(j)] for j in range(N_TERMS)]  # noqa: PLW2901
        fields += col
    data = "".join(fields).encode("ascii")
    assert len(data) == TRE_LENGTH, len(data)  # noqa: S101 (fixed by the field widths)
    return data, error


# ------------------------------------------------------------------------------ NITF

#: Bytes of the NITF 2.0 / 2.1 file header before its length fields (FL, HL, NUMI),
#: when NITF 2.0's optional downgrade event (FSDEVT) is absent.
_FL_AT: Final = 342
#: NITF 2.0's FSDWNG field.
_FSDWNG_AT: Final = 280


class _Cursor:
    """Reads the fixed-width fields of a NITF header in order, from a seekable file:
    only the header bytes are read, never the pixels."""

    def __init__(self, f: BinaryIO, at: int) -> None:
        self.f, self.at = f, at

    def text(self, n: int) -> bytes:
        self.f.seek(self.at)
        field = self.f.read(n)
        if len(field) != n:
            raise RpcFormatError("NITF header is cut short")
        self.at += n
        return field

    def skip(self, n: int) -> None:
        self.at += n

    def int(self, n: int) -> int:
        """A count or length: digits only (no sign, so the walk only moves forward)."""
        raw = self.text(n)
        if not raw.isdigit():
            raise RpcFormatError(f"NITF field {raw!r} is not a count")
        return int(raw)


def _image_tres(f: BinaryIO, start: int, v20: bool) -> list[tuple[int, RpcTag]]:
    """The RPC TREs in the image subheader at ``start``: walks its fields to the user
    and extended TRE areas (UDID, IXSHD), then their TREs one by one (CETAG, CEL)."""
    c = _Cursor(f, start)
    if c.text(2) != b"IM":
        raise RpcFormatError("NITF image subheader does not start with IM")
    c.text(10 + 14 + 17 + 80)  # IID1, IDATIM, TGTID, IID2
    if v20:
        c.text(1 + 40 + 40 + 40 + 20 + 20)  # ISCLAS .. ISCTLN
        if c.text(6) == b"999998":  # ISDWNG, then ISDEVT
            c.text(40)
    else:
        c.text(1 + 2 + 11 + 2 + 20 + 2 + 8 + 4 + 1 + 8 + 43 + 1 + 40 + 1 + 8 + 15)
    c.text(1 + 42 + 8 + 8 + 3 + 8 + 8 + 2 + 1)  # ENCRYP .. PJUST
    icords = c.text(1)
    if icords not in (b" ", b"N"):
        c.text(60)  # IGEOLO
    c.skip(80 * c.int(1))  # NICOM, ICOMn
    if c.text(2) not in (b"NC", b"NM"):  # IC, then COMRAT
        c.text(4)
    bands = c.int(1)
    if bands == 0:
        bands = c.int(5)  # XBANDS
    for _ in range(bands):
        c.text(2 + 6 + 1 + 3)  # IREPBAND, ISUBCAT, IFC, IMFLT
        luts = c.int(1)
        if luts:
            c.skip(luts * c.int(5))  # NELUT, then the LUTs
    c.text(1 + 1 + 4 + 4 + 4 + 4 + 2 + 3 + 3 + 10 + 4)  # ISYNC .. IMAG
    return _rpc_tres_in_areas(c)


def _rpc_tres_in_areas(c: _Cursor) -> list[tuple[int, RpcTag]]:
    """The RPC TREs in the two TRE areas the cursor is at, walked TRE by TRE."""
    found: list[tuple[int, RpcTag]] = []
    for _ in range(2):  # UDIDL / UDOFL / UDID, then IXSHDL / IXSOFL / IXSHD
        length = c.int(5)
        if length == 0:
            continue
        c.text(3)
        end = c.at + length - 3
        while c.at < end:
            tag, cel = c.text(6).decode("ascii", errors="replace"), c.int(5)
            if c.at + cel > end:
                raise RpcFormatError(f"NITF TRE {tag!r} runs past its TRE area")
            if tag in ("RPC00A", "RPC00B"):
                if cel != TRE_LENGTH:
                    raise RpcFormatError(f"{tag} TRE is {cel} bytes, expected {TRE_LENGTH}")
                found.append((c.at, "RPC00A" if tag == "RPC00A" else "RPC00B"))
            c.skip(cel)
    return found


def nitf_rpc_tres(f: BinaryIO) -> list[tuple[int, RpcTag]]:
    """Where the RPC TREs of a NITF file are: (file offset of the TRE's data, tag), from
    its image subheaders."""
    c = _Cursor(f, 0)
    head = c.text(9)
    if head[:4] != b"NITF" or head[4:9] not in (b"02.10", b"02.00"):
        raise RpcFormatError("not a NITF 2.0 or 2.1 file")
    v20 = head[4:9] == b"02.00"
    downgraded = v20 and _Cursor(f, _FSDWNG_AT).text(6) == b"999998"  # then FSDEVT follows
    c = _Cursor(f, _FL_AT + (40 if downgraded else 0) + 12)
    try:
        hl, numi = c.int(6), c.int(3)
        sizes = [(c.int(6), c.int(10)) for _ in range(numi)]
    except RpcFormatError:
        raise RpcFormatError("NITF file header is malformed") from None
    found: list[tuple[int, RpcTag]] = []
    start = hl
    for lish, li in sizes:
        found += _image_tres(f, start, v20)
        start += lish + li
    return found


def _nitf_tre(image: Path) -> tuple[int, RpcTag]:
    """The one RPC TRE of a NITF image: where its data is, and its tag."""
    with image.open("rb") as f:
        tres = nitf_rpc_tres(f)
    if len(tres) != 1:
        raise RpcFormatError(
            f"{image.name}: {len(tres)} RPC TREs; only a NITF with one image segment and one "
            "RPC TRE can be written"
        )
    return tres[0]


def _write_nitf(model: RpcModel, image: Path, out: Path) -> float:
    """Copy ``image`` to ``out`` and overwrite the copy's one RPC TRE in place."""
    at, tag = _nitf_tre(image)
    tre, error = rpc00b(model, tag)
    if not error <= MAX_NITF_ERROR_PX:
        raise RpcFormatError(f"the NITF {tag} TRE would move the model by {error:.3g} px")
    shutil.copyfile(image, out)
    with out.open("r+b") as f:
        f.seek(at)
        f.write(tre)
    return error


def check_image_copy(fmt: RpcFormat, image: Path) -> None:
    """Raise unless ``image`` can carry an RPC written as ``fmt``: a GeoTIFF for a
    GeoTIFF copy, a NITF with one RPC TRE for a NITF copy, one readable DIMAP ``RPC_*.XML``
    with a ground-to-image model for a DIMAP copy. Checks the headers (or the XML) only."""
    if fmt is RpcFormat.NITF:
        _nitf_tre(image)
    elif fmt is RpcFormat.DIMAP:
        check_dimap(image)
    elif fmt is RpcFormat.GEOTIFF:
        with open_image(image) as src:
            if src.driver != "GTiff":
                raise RpcFormatError(f"{image.name}: not a GeoTIFF, so no GeoTIFF RPC tag to write")


_PREDICTORS: Final = {"1": "NO", "2": "STANDARD", "3": "FLOATING_POINT"}
#: TIFF compressions that GDAL re-encodes without changing a pixel.
_LOSSLESS: Final = frozenset({"NONE", "LZW", "DEFLATE", "ZSTD", "PACKBITS", "LZMA"})


def _write_geotiff(model: RpcModel, image: Path, out: Path) -> None:
    """A copy of ``image`` with ``model`` in its RPC tag. A Cloud-Optimized GeoTIFF (as
    Planet delivers) stays one: GDAL refuses to update a COG in place, so the COG driver
    writes the copy from an in-memory VRT of the input that carries the new tag, with the
    input's compression, predictor, tiles and overviews: one read, one write, every pixel
    as it was. A COG with lossy compression (JPEG) is updated in place instead, so no pixel
    is re-encoded; it is then a plain tiled GeoTIFF."""
    with open_image(image) as src:
        if src.driver != "GTiff":
            raise RpcFormatError(f"{image.name}: not a GeoTIFF, so no GeoTIFF RPC tag to write")
        layout = src.tags(ns="IMAGE_STRUCTURE")
        compression = layout.get("COMPRESSION", "NONE").upper()
        tile = src.block_shapes[0][1]  # COG tiles are square
        # GDAL reports the TIFF predictor as its number; the COG driver takes a name.
        predictor = _PREDICTORS.get(layout.get("PREDICTOR", "1"), "NO")
    if layout.get("LAYOUT") != "COG" or compression not in _LOSSLESS:
        shutil.copyfile(image, out)
        with open_image(out, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as dst:
            dst.update_tags(ns="RPC", **rpc_to_gdal_metadata(model))
        return
    vrt = f"/vsimem/georeg_rpc_{uuid.uuid4().hex}.vrt"
    try:
        with quiet_georef():
            rasterio.shutil.copy(image, vrt, driver="VRT")
            with rasterio.open(vrt, "r+") as dst:
                dst.update_tags(ns="RPC", **rpc_to_gdal_metadata(model))
            rasterio.shutil.copy(vrt, out, driver="COG", COMPRESS=compression,
                                 BLOCKSIZE=str(tile), PREDICTOR=predictor,
                                 OVERVIEWS="FORCE_USE_EXISTING")  # fmt: skip
    finally:
        if rasterio.shutil.exists(vrt):
            rasterio.shutil.delete(vrt)


def write_rpc(model: RpcModel, out: Path, image: Path, fmt: RpcFormat | None = None) -> float:
    """Write ``model`` to ``out`` in ``fmt`` (default: the format its name says; see the
    module notes); GeoTIFF and NITF outputs are copies of ``image``, the image whose
    pixels the model describes, with the RPC replaced, and a DIMAP output a copy of its
    ``RPC_*.XML``. Returns the largest change the format made to the model, in pixels (0
    when it holds it exactly): for NITF the rounding of the TRE, for DIMAP the round-trip
    error of the refitted image-to-ground model (the ground-to-image model is exact)."""
    fmt = format_for(out) if fmt is None else fmt
    if fmt is RpcFormat.NITF:
        return _write_nitf(model, image, out)
    if fmt is RpcFormat.DIMAP:
        return write_dimap(model, image, out)
    if fmt is RpcFormat.GEOTIFF:
        _write_geotiff(model, image, out)
    else:
        out.write_text(rpc_to_text(model) if fmt is RpcFormat.TEXT else rpc_to_rpb(model))
    return 0.0
