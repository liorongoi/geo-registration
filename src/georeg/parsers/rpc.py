"""Read RPC00B models from images and sidecar files.

Most vendor formats are read through GDAL, which already parses RPCs embedded in
GeoTIFF and NITF, ``.RPB`` and ``_RPC.TXT`` sidecars, WorldView XML and Pléiades /
Pléiades Neo DIMAP. :func:`read_rpc` asks GDAL first, then looks for the sidecars GDAL
does not associate with the image:

* ``<stem>_RPC_ORG.TXT`` (Cartosat-1 stereo products, where ``_RPC.TXT`` is encoded),
* ``BAND_RPC.txt`` shared by ``BAND1`` to ``BAND4`` (Cartosat-3 multispectral).

Those are parsed by :func:`parse_rpc_text`, which reads the ``KEY: value [unit]`` layout
of ``_RPC.TXT`` files (``LINE_NUM_COEFF_1`` to ``_20`` and so on).

Inputs are untrusted files: sizes are capped, every value must parse as a finite number,
and anything missing or repeated is an error rather than a default.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import rasterio
from rasterio.errors import NotGeoreferencedWarning

from georeg.geometry.rpc import N_TERMS, SCALARS, RpcModel

#: Larger sidecars are not RPC files (a real one is about 3 KiB).
MAX_TEXT_BYTES: Final = 256 * 1024

#: RPC field -> GDAL RPC metadata key, for the ten offsets and scales.
_GDAL_KEYS: Final = {s: s.replace("lon_", "long_").upper() for s in SCALARS}
_COEFF_KEYS: Final = {
    "line_num": "LINE_NUM_COEFF",
    "line_den": "LINE_DEN_COEFF",
    "samp_num": "SAMP_NUM_COEFF",
    "samp_den": "SAMP_DEN_COEFF",
}
_LINE_RE: Final = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(\S+)")
_BAND_RE: Final = re.compile(r"^band\d+$", re.IGNORECASE)
#: Units that ``_RPC.TXT`` files put after a value; GDAL keeps them in its metadata.
_UNITS: Final = frozenset({"pixels", "degrees", "meters", "metres"})


class RpcFormatError(ValueError):
    """An RPC source is missing, malformed or not a valid RPC00B model."""


def _number(key: str, raw: str) -> float:
    """A float from ``raw``, which may end in a known unit (``+0500.000 meters``)."""
    parts = raw.split()
    if len(parts) == 2 and parts[1].lower() in _UNITS:
        raw = parts[0]
    try:
        return float(raw)
    except ValueError:
        raise RpcFormatError(f"{key}: not a number: {raw[:40]!r}") from None


def rpc_from_gdal_metadata(md: Mapping[str, str]) -> RpcModel:
    """Build a model from GDAL's ``RPC`` metadata domain (``LINE_OFF``, ...)."""
    try:
        scalars = {f: _number(k, md[k]) for f, k in _GDAL_KEYS.items()}
        coeffs = {}
        for f, k in _COEFF_KEYS.items():
            parts = md[k].split()
            if len(parts) != N_TERMS:
                raise RpcFormatError(f"{k}: expected {N_TERMS} values, got {len(parts)}")
            coeffs[f] = [_number(k, p) for p in parts]
    except KeyError as e:
        raise RpcFormatError(f"missing RPC key {e.args[0]}") from None
    # GDAL writes -1 for an unknown error estimate.
    errs: dict[str, float] = {}
    for f, k in (("err_bias", "ERR_BIAS"), ("err_rand", "ERR_RAND")):
        if k not in md:
            continue
        v = _number(k, md[k])
        if not math.isfinite(v):
            raise RpcFormatError(f"{k}: must be finite, got {v}")
        if v >= 0:
            errs[f] = v
    try:
        return RpcModel.from_coefficients(
            line_num=coeffs["line_num"],
            line_den=coeffs["line_den"],
            samp_num=coeffs["samp_num"],
            samp_den=coeffs["samp_den"],
            **errs,
            **scalars,
        )
    except ValueError as e:
        raise RpcFormatError(str(e)) from None


def parse_rpc_text(text: str) -> RpcModel:
    """Parse an ``_RPC.TXT``-style file: one ``KEY: value [unit]`` per line.

    Coefficients are ``<NAME>_COEFF_1`` to ``_20``. Unknown keys are ignored; repeated
    known keys are an error.
    """
    if len(text) > MAX_TEXT_BYTES:
        raise RpcFormatError(f"RPC text is {len(text)} characters, over {MAX_TEXT_BYTES}")
    wanted = set(_GDAL_KEYS.values()) | {"ERR_BIAS", "ERR_RAND"}
    wanted |= {f"{k}_{i}" for k in _COEFF_KEYS.values() for i in range(1, N_TERMS + 1)}
    found: dict[str, str] = {}
    for line in text.splitlines():
        m = _LINE_RE.match(line)
        if not m:
            continue
        key = m.group(1).upper()
        if key not in wanted:
            continue
        if key in found:
            raise RpcFormatError(f"{key}: repeated")
        found[key] = m.group(2)
    md = {k: v for k, v in found.items() if "_COEFF_" not in k}
    for k in _COEFF_KEYS.values():
        md[k] = " ".join(found.get(f"{k}_{i}", "nan") for i in range(1, N_TERMS + 1))
        if missing := [i for i in range(1, N_TERMS + 1) if f"{k}_{i}" not in found]:
            raise RpcFormatError(f"{k}: missing terms {missing}")
    return rpc_from_gdal_metadata(md)


def read_rpc_text(path: Path) -> RpcModel:
    """Read and parse an ``_RPC.TXT``-style sidecar."""
    if not path.is_file():
        raise RpcFormatError(f"{path.name}: not a regular file")
    size = path.stat().st_size
    if size > MAX_TEXT_BYTES:
        raise RpcFormatError(f"{path.name}: {size} bytes, over {MAX_TEXT_BYTES}")
    # Read no more than the cap even if the file grew after the size check.
    with path.open("rb") as f:
        data = f.read(MAX_TEXT_BYTES + 1)
    try:
        return parse_rpc_text(data.decode("ascii"))
    except UnicodeDecodeError:
        raise RpcFormatError(f"{path.name}: not a plain-text RPC file") from None
    except RpcFormatError as e:
        raise RpcFormatError(f"{path.name}: {e}") from None


def _sidecar(image: Path) -> Path | None:
    """The first sidecar GDAL does not associate itself, matched case-insensitively."""
    names = [f"{image.stem.lower()}_rpc_org.txt"]
    if _BAND_RE.match(image.stem):
        names.append("band_rpc.txt")
    by_lower = {p.name.lower(): p for p in image.parent.iterdir() if p.is_file()}
    return next((by_lower[n] for n in names if n in by_lower), None)


def read_rpc(image: Path) -> RpcModel:
    """The RPC model of an image, from GDAL or a known sidecar.

    Raises :class:`RpcFormatError` if none is found or it is invalid. Errors opening the
    image itself (missing file, unsupported format) come from rasterio unchanged.
    """
    with warnings.catch_warnings():
        # Raw (Level-1) imagery has no geotransform, which is expected here.
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(image) as src:
            md = src.tags(ns="RPC")
    if md:
        try:
            return rpc_from_gdal_metadata(md)
        except RpcFormatError as e:
            raise RpcFormatError(f"{image.name}: {e}") from None
    side = _sidecar(image)
    if side is None:
        raise RpcFormatError(f"{image.name}: no RPC found (embedded, GDAL sidecar or known file)")
    return read_rpc_text(side)
