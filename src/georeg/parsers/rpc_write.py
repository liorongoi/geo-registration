"""Write an RPC model in the formats image suppliers deliver it in.

Images come from many suppliers, so a corrected RPC goes out in the format the supplier
used, chosen by the output file's name (:func:`format_for`):

* ``*.txt`` (``<image>_RPC.TXT``): ``KEY: value`` text (GeoEye, KOMPSAT, Planet, NRSC),
* ``*.rpb``: the Maxar (DigitalGlobe) ``.RPB`` sidecar,
* ``*.rpc``: ``KEY: value`` text under the name KOMPSAT and EROS use,
* ``*.tif`` / ``*.tiff``: a copy of a GeoTIFF input with the RPC in its RPC tag,
* ``*.ntf`` / ``*.nitf``: a copy of a NITF input with its RPC00B (or RPC00A) TRE replaced
  in place, every other byte unchanged.

Text, ``.RPB`` and GeoTIFF keep full precision. A NITF TRE has fixed-width fields: whole
pixels for the image offsets, 4 decimals of a degree for the ground offsets and 7
significant digits for each coefficient. The model is first renormalised onto offsets
and scales those fields hold exactly (:meth:`RpcModel.reframed`, which is exact: a cubic
in shifted and scaled variables is still a cubic), so only the coefficients are rounded;
the error that leaves is measured over the model's validity box and reported, and the
write is refused above :data:`MAX_NITF_ERROR_PX`. GDAL's own NITF writer rounds the
offsets as they are, which moves the image by up to half a pixel.
"""

from __future__ import annotations

import math
import shutil
import warnings
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from georeg.geometry.rpc import N_TERMS, RpcModel, unit_cube
from georeg.parsers.rpc import RpcFormatError, rpc_to_gdal_metadata, rpc_to_text

#: Largest error, in pixels, that rounding a model into a NITF RPC00B TRE may add.
MAX_NITF_ERROR_PX: Final = 0.01


class RpcFormat(StrEnum):
    TEXT = "rpc-text"
    RPB = "rpb"
    GEOTIFF = "geotiff"
    NITF = "nitf"


_BY_SUFFIX: Final = {
    ".txt": RpcFormat.TEXT,
    ".rpc": RpcFormat.TEXT,
    ".rpb": RpcFormat.RPB,
    ".tif": RpcFormat.GEOTIFF,
    ".tiff": RpcFormat.GEOTIFF,
    ".ntf": RpcFormat.NITF,
    ".nitf": RpcFormat.NITF,
}


def format_for(path: Path) -> RpcFormat:
    """The RPC format a file of this name holds."""
    try:
        return _BY_SUFFIX[path.suffix.lower()]
    except KeyError:
        names = ", ".join(sorted(_BY_SUFFIX))
        raise RpcFormatError(f"{path.name}: unknown RPC output format; use {names}") from None


@dataclass(frozen=True, slots=True)
class WrittenRpc:
    format: RpcFormat
    #: Largest change the format's precision made to the model, in pixels (0 when the
    #: format holds the model exactly).
    error_px: float = 0.0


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


def rpc_to_rpb(model: RpcModel, sat_id: str = "UNKNOWN", band_id: str = "P") -> str:
    """The model as a Maxar ``.RPB`` file, at full precision; GDAL reads it back."""
    for name, value in (("sat_id", sat_id), ("band_id", band_id)):
        if not value.isalnum():
            raise ValueError(f"{name} must be letters and digits, got {value!r}")
    md = rpc_to_gdal_metadata(model)
    lines = [f'satId = "{sat_id}";', f'bandId = "{band_id}";', 'SpecId = "RPC00B";',
             "BEGIN_GROUP = IMAGE"]  # fmt: skip
    for key, name in _RPB_NAMES:
        if key.endswith("_COEFF"):
            values = md[key].split()
            lines.append(f"\t{name} = (")
            lines += [f"\t\t\t{v}," for v in values[:-1]] + [f"\t\t\t{values[-1]});"]
        else:
            lines.append(f"\t{name} = {md[key]};")
    return "\n".join([*lines, "END_GROUP = IMAGE", "END;"]) + "\n"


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
    ground = (round(m.lon_off, 4), round(m.lat_off, 4), float(round(m.height_off)),
              up(m.lon_scale, 4), up(m.lat_scale, 4), up(m.height_scale, 0))  # fmt: skip
    image = (float(round(model.line_off)), float(round(model.samp_off)),
             up(model.line_scale, 0), up(model.samp_scale, 0))  # fmt: skip
    return model.reframed(ground, image)


def _max_error_px(model: RpcModel, other: RpcModel) -> float:
    """Largest (line, sample) difference between the two over ``model``'s validity box."""
    u, v, w = unit_cube(11)
    lon = u * model.lon_scale + model.lon_off
    lat = v * model.lat_scale + model.lat_off
    h = w * model.height_scale + model.height_off
    a, b = (
        np.array(model.ground_to_image(lon, lat, h)),
        np.array(other.ground_to_image(lon, lat, h)),
    )
    return float(np.max(np.abs(a - b)))


def rpc00b(model: RpcModel, tag: str = "RPC00B") -> tuple[bytes, float]:
    """The model as the data of a NITF ``RPC00B`` (or ``RPC00A``) TRE, and the largest
    error its rounding adds, in pixels."""
    if tag not in ("RPC00A", "RPC00B"):
        raise ValueError(f"tag must be RPC00A or RPC00B, got {tag!r}")
    m = _nitf_frame(model)
    # One common factor on numerator and denominator leaves the ratio as it is; with the
    # denominators' constant term at 1, as suppliers write them, rounding treats each
    # term alike.
    c = m.coeffs.copy()
    for k in (0, 2):
        if c[0, k + 1] != 0.0:
            c[:, k : k + 2] /= c[0, k + 1]
    rounded = np.vectorize(lambda x: float(_coeff(x)))(c)
    written = m.with_coeffs(rounded)
    error = _max_error_px(model, written)

    def err(v: float) -> str:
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
    terms = rounded
    if tag == "RPC00A":
        terms = np.empty_like(rounded)
        terms[_IN_A] = rounded
    for col in range(4):
        fields += [_coeff(x) for x in terms[:, col]]
    data = "".join(fields).encode("ascii")
    assert len(data) == TRE_LENGTH, len(data)  # noqa: S101 (fixed by the field widths)
    return data, error


def rpc_from_rpc00b(data: bytes, tag: str = "RPC00B") -> RpcModel:
    """Parse the data of a NITF ``RPC00B`` (or ``RPC00A``) TRE."""
    if len(data) != TRE_LENGTH:
        raise RpcFormatError(f"{tag}: {len(data)} bytes, expected {TRE_LENGTH}")
    text = data.decode("ascii", errors="replace")
    widths = (1, 7, 7, 6, 5, 8, 9, 5, 6, 5, 8, 9, 5)
    pos, values = 0, []
    for w in widths:
        values.append(text[pos : pos + w])
        pos += w
    coeffs = [text[pos + 12 * i : pos + 12 * (i + 1)] for i in range(4 * N_TERMS)]
    try:
        nums = [float(v) for v in values[1:]]
        cs = np.array([float(x) for x in coeffs]).reshape(4, N_TERMS).T
    except ValueError:
        raise RpcFormatError(f"{tag}: a field is not a number") from None
    if tag == "RPC00A":
        cs = cs[_IN_A]
    keys = ("line_off", "samp_off", "lat_off", "lon_off", "height_off", "line_scale",
            "samp_scale", "lat_scale", "lon_scale", "height_scale")  # fmt: skip
    try:
        return RpcModel.from_coefficients(
            dict(zip(("line_num", "line_den", "samp_num", "samp_den"), cs.T, strict=True)),
            err_bias=nums[0],
            err_rand=nums[1],
            **dict(zip(keys, nums[2:], strict=True)),
        )
    except ValueError as e:
        raise RpcFormatError(f"{tag}: {e}") from None


# ------------------------------------------------------------------------------ NITF

#: Bytes of the NITF 2.0 / 2.1 file header before its length fields (FL, HL, NUMI),
#: when NITF 2.0's optional downgrade event (FSDEVT) is absent.
_FL_AT: Final = 342
_MAX_HEADER: Final = 10**6


def nitf_rpc_tres(data: bytes) -> list[tuple[int, str]]:
    """Where the RPC TREs of a NITF file are: (offset of the TRE's data, tag), from the
    image subheaders (not the pixels or other segments)."""
    if data[:4] != b"NITF" or data[4:9] not in (b"02.10", b"02.00"):
        raise RpcFormatError("not a NITF 2.0 or 2.1 file")
    at = _FL_AT
    if data[4:9] == b"02.00" and data[280:286] == b"999998":
        at += 40  # FSDEVT
    try:
        hl, numi = int(data[at + 12 : at + 18]), int(data[at + 18 : at + 21])
        sizes = [(int(data[at + 21 + 16 * i : at + 27 + 16 * i]),
                  int(data[at + 27 + 16 * i : at + 37 + 16 * i])) for i in range(numi)]  # fmt: skip
    except ValueError:
        raise RpcFormatError("NITF file header is malformed") from None
    found: list[tuple[int, str]] = []
    start = hl
    for lish, li in sizes:
        sub = data[start : start + min(lish, _MAX_HEADER)]
        for tag in (b"RPC00B", b"RPC00A"):
            i = sub.find(tag + b"%05d" % TRE_LENGTH)
            while i >= 0:
                found.append((start + i + 11, tag.decode()))
                i = sub.find(tag + b"%05d" % TRE_LENGTH, i + 1)
        start += lish + li
    return found


def _write_nitf(model: RpcModel, image: Path, out: Path) -> float:
    data = bytearray(image.read_bytes())
    tres = nitf_rpc_tres(bytes(data))
    if len(tres) != 1:
        raise RpcFormatError(
            f"{image.name}: {len(tres)} RPC TREs; only a NITF with one image segment and one "
            "RPC TRE can be written"
        )
    (at, tag) = tres[0]
    tre, error = rpc00b(model, tag)
    if not error <= MAX_NITF_ERROR_PX:
        raise RpcFormatError(f"the NITF {tag} TRE would move the model by {error:.3g} px")
    data[at : at + TRE_LENGTH] = tre
    out.write_bytes(bytes(data))
    return error


def _write_geotiff(model: RpcModel, image: Path, out: Path) -> None:
    with rasterio.open(image) as src:
        if src.driver != "GTiff":
            raise RpcFormatError(f"{image.name}: not a GeoTIFF, so no GeoTIFF RPC tag to write")
    shutil.copyfile(image, out)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(out, "r+") as dst:
            dst.update_tags(ns="RPC", **rpc_to_gdal_metadata(model))


def write_rpc(
    model: RpcModel, out: Path, image: Path | None = None, fmt: RpcFormat | None = None
) -> WrittenRpc:
    """Write ``model`` to ``out`` in ``fmt`` (default: the format its name says; see the
    module notes). GeoTIFF and NITF outputs are copies of ``image`` with the RPC
    replaced."""
    fmt = format_for(out) if fmt is None else fmt
    if fmt in (RpcFormat.GEOTIFF, RpcFormat.NITF) and image is None:
        raise ValueError(f"a {fmt} output is a copy of the image: pass the image")
    if fmt is RpcFormat.TEXT:
        out.write_text(rpc_to_text(model))
    elif fmt is RpcFormat.RPB:
        out.write_text(rpc_to_rpb(model))
    elif fmt is RpcFormat.GEOTIFF:
        assert image is not None  # noqa: S101 (checked above)
        _write_geotiff(model, image, out)
    else:
        assert image is not None  # noqa: S101 (checked above)
        return WrittenRpc(fmt, _write_nitf(model, image, out))
    return WrittenRpc(fmt)


__all__ = [
    "MAX_NITF_ERROR_PX",
    "RpcFormat",
    "WrittenRpc",
    "format_for",
    "nitf_rpc_tres",
    "rpc00b",
    "rpc_from_rpc00b",
    "rpc_to_rpb",
    "write_rpc",
]
