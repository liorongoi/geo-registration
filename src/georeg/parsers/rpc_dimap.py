"""Write a corrected RPC into a Pléiades, Pléiades Neo or SPOT 6/7 DIMAP ``RPC_*.XML``.

The supplier's own file is copied with only the RPC values replaced, every other byte
unchanged: the validity box (``RFM_Validity``), the ground-to-image model (Pléiades
``Inverse_Model``, Pléiades Neo ``GroundtoImage_Values``) and the image-to-ground model
(``Direct_Model`` / ``ImagetoGround_Values``), which is refitted to the new model.

Conventions, as GDAL reads the file (``reader_pleiades.cpp``) and as rpcm (Centre Borelli)
reads both models:

* Pléiades and SPOT number the corner pixel (1, 1), Pléiades Neo (0, 0); a tile's model
  is the product's shifted by the tile's place. Both are kept by writing each image
  offset moved by the file's own difference from the model GDAL reads from it.
* The image-to-ground model is a cubic ratio in normalised (column, row, height), the
  column in the RPC00B longitude slot and the row in the latitude slot. Pléiades names its
  longitude coefficients ``SAMP_*`` and latitude ``LINE_*``; Pléiades Neo ``LON_*`` and
  ``LAT_*``.
"""

from __future__ import annotations

import re
import warnings

# Expat with DOCTYPEs refused by a handler (as defusedxml does), whatever the encoding:
# no entity can be declared, so none is expanded or fetched.
import xml.parsers.expat  # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
from pathlib import Path
from typing import Final

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from georeg.geometry.rpc import N_TERMS, RpcModel, rpc_terms, unit_cube
from georeg.parsers.rpc import RpcFormatError, read_rpc

#: Larger files are not RPC files (a real one is about 20 KiB).
MAX_XML_BYTES: Final = 1024 * 1024
#: Largest error, in pixels, the refitted image-to-ground model may have (its round trip
#: through the ground-to-image model, over the validity box).
MAX_DIRECT_ERROR_PX: Final = 0.05

_RPC_NAME: Final = re.compile(r"^RPC_.*\.XML$", re.IGNORECASE)
_SCALARS: Final = {
    "LINE_OFF": "line_off", "SAMP_OFF": "samp_off", "LAT_OFF": "lat_off",
    "LONG_OFF": "lon_off", "HEIGHT_OFF": "height_off", "LINE_SCALE": "line_scale",
    "SAMP_SCALE": "samp_scale", "LAT_SCALE": "lat_scale", "LONG_SCALE": "lon_scale",
    "HEIGHT_SCALE": "height_scale",
}  # fmt: skip
#: (ground-to-image block, image-to-ground block, its longitude and latitude names), by
#: product family.
_LAYOUTS: Final = (
    ("Inverse_Model", "Direct_Model", "SAMP", "LINE"),  # Pléiades, SPOT 6/7
    ("GroundtoImage_Values", "ImagetoGround_Values", "LON", "LAT"),  # Pléiades Neo
)


def dimap_rpc_file(image: Path) -> Path:
    """The DIMAP ``RPC_*.XML`` GDAL found with ``image``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)  # raw imagery
        with rasterio.open(image) as src:
            found = [Path(f) for f in src.files if _RPC_NAME.match(Path(f).name)]
    if len(found) != 1:
        raise RpcFormatError(f"{image.name}: {len(found)} DIMAP RPC_*.XML files found with it")
    return found[0]


def _leaf_spans(data: bytes) -> dict[str, list[tuple[int, int]]]:
    """Byte spans of the text of each element without child elements, by path
    (``a/b/c``). Documents with a DOCTYPE (and so entities) are refused."""
    parser = xml.parsers.expat.ParserCreate()
    parser.SetParamEntityParsing(xml.parsers.expat.XML_PARAM_ENTITY_PARSING_NEVER)
    stack: list[tuple[str, int, bool]] = []  # name, text start, has children
    spans: dict[str, list[tuple[int, int]]] = {}

    def start(name: str, _: object) -> None:
        if stack:
            stack[-1] = (stack[-1][0], stack[-1][1], True)
        at = parser.CurrentByteIndex
        stack.append((name, _tag_end(data, at), False))

    def end(name: str) -> None:
        _, text_at, parent = stack.pop()
        at = parser.CurrentByteIndex
        if not parent and data[at : at + 2] == b"</":  # not <x/>
            path = "/".join([*(s[0] for s in stack), name])
            spans.setdefault(path, []).append((text_at, at))

    def doctype(*_: object) -> None:
        raise RpcFormatError("DIMAP RPC file has a DOCTYPE; refused")

    parser.StartDoctypeDeclHandler = doctype
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    try:
        parser.Parse(data, True)
    except xml.parsers.expat.ExpatError as e:
        raise RpcFormatError(f"DIMAP RPC file is not XML: {e}") from None
    return spans


def _tag_end(data: bytes, at: int) -> int:
    """The byte after the ``>`` closing the start tag at ``at``, outside quoted values."""
    quote = None
    for i in range(at, len(data)):
        c = data[i : i + 1]
        if quote:
            quote = None if c == quote else quote
        elif c in (b'"', b"'"):
            quote = c
        elif c == b">":
            return i + 1
    return len(data)  # not reached: expat has checked every tag is closed


def _number(text: bytes) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _one(spans: dict[str, list[tuple[int, int]]], suffix: str) -> tuple[int, int] | None:
    hits = [s for p, ss in spans.items() if p == suffix or p.endswith("/" + suffix) for s in ss]
    if len(hits) > 1:
        raise RpcFormatError(f"DIMAP RPC file has {len(hits)} {suffix} values")
    return hits[0] if hits else None


def fit_direct(model: RpcModel, n: int = 15) -> tuple[np.ndarray, float]:
    """The image-to-ground model of ``model``: (20, 4) coefficients (longitude numerator
    and denominator, latitude numerator and denominator) in normalised (column, row,
    height), fitted on an n^3 grid over the validity box; and its largest round-trip
    error in pixels, checked on the grid's midpoints."""

    u, v, w = unit_cube(n)  # column, row, height
    g = model.image_to_ground(v * model.line_scale + model.line_off,
                              u * model.samp_scale + model.samp_off,
                              w * model.height_scale + model.height_off)  # fmt: skip
    lon, lat = g.lon, g.lat
    ok = np.isfinite(lon) & np.isfinite(lat)
    if ok.sum() < 4 * N_TERMS:
        raise RpcFormatError("the model does not reach the ground over its validity box")
    t = rpc_terms(u[ok], v[ok], w[ok])
    coeffs = np.zeros((N_TERMS, 4))
    for k, (y, off, scale) in enumerate(((lon, model.lon_off, model.lon_scale),
                                         (lat, model.lat_off, model.lat_scale))):  # fmt: skip
        yn = (y[ok] - off) / scale
        # num(x) - yn * (den(x) - 1) = yn, with the denominator's constant term at 1.
        # (Reweighting by 1 / den(x) did not help: the cubic ratio's form is the limit.)
        a = np.hstack([t, -yn[:, None] * t[:, 1:]])
        sol = np.linalg.lstsq(a, yn, rcond=None)[0]
        coeffs[:, 2 * k] = sol[:N_TERMS]
        coeffs[:, 2 * k + 1] = np.concatenate([[1.0], sol[N_TERMS:]])
    # Round trip on points between the fitted ones: image -> ground (fit) -> image.
    u, v, w = unit_cube(n, mid=True)
    line, samp = v * model.line_scale + model.line_off, u * model.samp_scale + model.samp_off
    h = w * model.height_scale + model.height_off
    t = rpc_terms(u, v, w)
    lon = (t @ coeffs[:, 0]) / (t @ coeffs[:, 1]) * model.lon_scale + model.lon_off
    lat = (t @ coeffs[:, 2]) / (t @ coeffs[:, 3]) * model.lat_scale + model.lat_off
    bl, bs = model.ground_to_image(lon, lat, h)
    error = float(max(np.max(np.abs(bl - line)), np.max(np.abs(bs - samp))))
    return coeffs, error


def _read_dimap(
    image: Path,
) -> tuple[Path, bytes, dict[str, list[tuple[int, int]]], tuple[str, str, str, str]]:
    """The DIMAP ``RPC_*.XML`` found with ``image``: its path, bytes, leaf spans (see
    :func:`_leaf_spans`) and layout (an entry of :data:`_LAYOUTS`)."""
    source = dimap_rpc_file(image)
    with source.open("rb") as f:
        data = f.read(MAX_XML_BYTES + 1)
    if len(data) > MAX_XML_BYTES:
        raise RpcFormatError(f"{source.name}: over {MAX_XML_BYTES} bytes")
    spans = _leaf_spans(data)
    layout = next((lay for lay in _LAYOUTS if _one(spans, f"{lay[0]}/LINE_NUM_COEFF_1")), None)
    if layout is None:
        raise RpcFormatError(f"{source.name}: no ground-to-image RPC model")
    return source, data, spans, layout


def check_dimap(image: Path) -> None:
    """Raise unless the DIMAP ``RPC_*.XML`` found with ``image`` can be written: one such
    file, at most :data:`MAX_XML_BYTES`, XML without a DOCTYPE, with a ground-to-image
    model."""
    _read_dimap(image)


def write_dimap(model: RpcModel, image: Path, out: Path) -> float:
    """Copy the DIMAP ``RPC_*.XML`` found with ``image`` to ``out`` with ``model`` in it;
    returns the refitted image-to-ground model's error in pixels (0 if the file has
    none)."""
    source, data, spans, layout = _read_dimap(image)
    inverse, direct, lon_name, lat_name = layout
    values: dict[tuple[int, int], float] = {}

    def need(suffix: str) -> tuple[int, int]:
        span = _one(spans, suffix)
        if span is None:
            raise RpcFormatError(f"{source.name}: no {suffix}")
        return span

    def put(suffix: str, value: float) -> None:
        values[need(suffix)] = value

    # The file's image offsets differ from the model GDAL reads from it by its pixel
    # convention and the image's tile: keep that difference.
    read = read_rpc(image)
    for key, field in _SCALARS.items():
        span = need(f"RFM_Validity/{key}")
        value = float(getattr(model, field))
        if key in ("LINE_OFF", "SAMP_OFF"):
            own = _number(data[span[0] : span[1]])
            if own is None:
                raise RpcFormatError(f"{source.name}: {key} is not a number")
            value += own - getattr(read, field)
        values[span] = value
    for col, name in enumerate(("LINE_NUM", "LINE_DEN", "SAMP_NUM", "SAMP_DEN")):
        for i in range(N_TERMS):
            put(f"{inverse}/{name}_COEFF_{i + 1}", float(model.coeffs[i, col]))
    error = 0.0
    if _one(spans, f"{direct}/{lon_name}_NUM_COEFF_1") is not None:
        coeffs, error = fit_direct(model)
        if not error <= MAX_DIRECT_ERROR_PX:
            raise RpcFormatError(f"the refitted image-to-ground model is off by {error:.3g} px")
        names = (f"{lon_name}_NUM", f"{lon_name}_DEN", f"{lat_name}_NUM", f"{lat_name}_DEN")
        for col, name in enumerate(names):
            for i in range(N_TERMS):
                put(f"{direct}/{name}_COEFF_{i + 1}", float(coeffs[i, col]))
    parts, pos = [], 0
    for (a, b), value in sorted(values.items()):
        old = data[a:b]
        parts += [data[pos:a], old if _number(old) == value else repr(value).encode("ascii")]
        pos = b
    out.write_bytes(b"".join([*parts, data[pos:]]))
    return error
