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

import contextlib
import math
import re
import warnings
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import DatasetReader

from georeg.geometry.rpc import COEFFS, N_TERMS, SCALARS, RpcModel
from georeg.parsers.raster import open_raster

#: Larger sidecars are not RPC files (a real one is about 3 KiB).
MAX_TEXT_BYTES: Final = 256 * 1024

#: RPC field -> GDAL RPC metadata key, for the ten offsets and scales.
GDAL_KEYS: Final = {s: s.replace("lon_", "long_").upper() for s in SCALARS}
#: Coefficient field -> GDAL key (``line_num`` -> ``LINE_NUM_COEFF``).
_COEFF_KEYS: Final = {c: f"{c.upper()}_COEFF" for c in COEFFS}
#: Single-value keys of ``_RPC.TXT`` text, in the order it is written.
_SCALAR_TEXT_KEYS: Final = (*GDAL_KEYS.values(), "ERR_BIAS", "ERR_RAND")
#: Keys read from ``_RPC.TXT`` text; anything else is ignored.
_TEXT_KEYS: Final = frozenset(
    [*_SCALAR_TEXT_KEYS] + [f"{k}_{i}" for k in _COEFF_KEYS.values() for i in range(1, N_TERMS + 1)]
)
_LINE_RE: Final = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*?)\s*$")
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
        scalars = {f: _number(k, md[k]) for f, k in GDAL_KEYS.items()}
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
        return RpcModel.from_coefficients(coeffs, **errs, **scalars)
    except ValueError as e:
        raise RpcFormatError(str(e)) from None


def rpc_to_gdal_metadata(model: RpcModel) -> dict[str, str]:
    """The inverse of :func:`rpc_from_gdal_metadata`, with values at full precision."""
    md = {k: repr(getattr(model, f)) for f, k in GDAL_KEYS.items()}
    for i, k in enumerate(_COEFF_KEYS.values()):
        md[k] = " ".join(repr(float(x)) for x in model.coeffs[:, i])
    for f in ("err_bias", "err_rand"):
        v = getattr(model, f)
        md[f.upper()] = repr(v) if math.isfinite(v) else "-1"
    return md


def rpc_to_text(model: RpcModel) -> str:
    """The model as ``_RPC.TXT`` text, which :func:`parse_rpc_text` and GDAL read back.

    Values are written at full precision and without units; a missing vendor error is
    ``-1``, as GDAL writes it.
    """
    md = rpc_to_gdal_metadata(model)
    lines = [f"{k}: {md[k]}" for k in _SCALAR_TEXT_KEYS]
    for k in _COEFF_KEYS.values():
        lines += [f"{k}_{i}: {x}" for i, x in enumerate(md[k].split(), start=1)]
    return "\n".join(lines) + "\n"


def parse_rpc_text(text: str) -> RpcModel:
    """Parse an ``_RPC.TXT``-style file: one ``KEY: value [unit]`` per line.

    Coefficients are ``<NAME>_COEFF_1`` to ``_20``. Unknown keys are ignored; repeated
    known keys are an error.
    """
    if len(text) > MAX_TEXT_BYTES:
        raise RpcFormatError(f"RPC text is {len(text)} characters, over {MAX_TEXT_BYTES}")
    found: dict[str, str] = {}
    for line in text.splitlines():
        m = _LINE_RE.match(line)
        if not m or (key := m.group(1).upper()) not in _TEXT_KEYS:
            continue
        if key in found:
            raise RpcFormatError(f"{key}: repeated")
        # The whole rest of the line: _number decides which units may follow a value.
        found[key] = m.group(2)
    md = {k: v for k, v in found.items() if "_COEFF_" not in k}
    for k in _COEFF_KEYS.values():
        if missing := [i for i in range(1, N_TERMS + 1) if f"{k}_{i}" not in found]:
            raise RpcFormatError(f"{k}: missing terms {missing}")
        md[k] = " ".join(found[f"{k}_{i}"] for i in range(1, N_TERMS + 1))
    return rpc_from_gdal_metadata(md)


def read_sidecar(path: Path, parse: Callable[[str], RpcModel]) -> RpcModel:
    """Read a plain-text RPC sidecar of at most :data:`MAX_TEXT_BYTES` and ``parse`` it;
    errors name the file."""
    if not path.is_file():
        raise RpcFormatError(f"{path.name}: not a regular file")
    size = path.stat().st_size
    if size > MAX_TEXT_BYTES:
        raise RpcFormatError(f"{path.name}: {size} bytes, over {MAX_TEXT_BYTES}")
    # Read no more than the cap even if the file grew after the size check.
    with path.open("rb") as f:
        data = f.read(MAX_TEXT_BYTES + 1)
    try:
        return parse(data.decode("ascii"))
    except UnicodeDecodeError:
        raise RpcFormatError(f"{path.name}: not a plain-text RPC file") from None
    except RpcFormatError as e:
        raise RpcFormatError(f"{path.name}: {e}") from None


def read_rpc_text(path: Path) -> RpcModel:
    """Read and parse an ``_RPC.TXT``-style sidecar."""
    return read_sidecar(path, parse_rpc_text)


def find_sidecar(image: Path, beside: Mapping[str, Path] | None = None) -> Path | None:
    """The first sidecar GDAL does not associate itself, matched case-insensitively.
    ``beside``, the files of its folder by lower-case name, saves listing it for each image."""
    names = [f"{image.stem.lower()}_rpc_org.txt"]
    if _BAND_RE.match(image.stem):
        names.append("band_rpc.txt")
    by_lower = beside
    if by_lower is None:
        by_lower = {p.name.lower(): p for p in image.parent.iterdir() if p.is_file()}
    return next((by_lower[n] for n in names if n in by_lower), None)


@contextlib.contextmanager
def quiet_georef() -> Iterator[None]:
    """Silence GDAL's warning that a raw image has no geotransform: it has an RPC."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        yield


def open_image(path: str | Path, mode: str = "r", **options: str) -> DatasetReader:
    """Open a raw image: it has an RPC, not a geotransform, so GDAL's warning is expected.
    ``options`` are GDAL open options (see :func:`open_raster`)."""
    with quiet_georef():
        return open_raster(path, mode, **options)


def read_rpc(
    image: Path, src: DatasetReader | None = None, beside: Mapping[str, Path] | None = None
) -> RpcModel:
    """The RPC model of an image, from GDAL or a known sidecar; ``src``, the image already
    open, saves opening it again, and ``beside`` (see :func:`find_sidecar`) listing its folder.

    Raises :class:`RpcFormatError` if none is found or it is invalid. Errors opening the
    image itself (missing file, unsupported format) come from rasterio unchanged.
    """
    if src is None:
        with open_image(image) as opened:
            md = opened.tags(ns="RPC")
    else:
        md = src.tags(ns="RPC")
    if md:
        try:
            return rpc_from_gdal_metadata(md)
        except RpcFormatError as e:
            raise RpcFormatError(f"{image.name}: {e}") from None
    side = find_sidecar(image, beside)
    if side is None:
        raise RpcFormatError(f"{image.name}: no RPC found (embedded, GDAL sidecar or known file)")
    return read_rpc_text(side)
