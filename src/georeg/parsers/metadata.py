"""Sensor metadata: what the vendor's files say about an image.

GDAL reads the vendor files next to the image (WorldView ``.IMD``, Pléiades and Pléiades
Neo ``DIM_*.XML``) into its ``IMD`` metadata domain, and a normalised summary into
``IMAGERY``. A Pléiades product opened by its ``DIM_*.XML`` (GDAL's DIMAP driver) has
neither, so they are read from the image file the DIMAP names. GDAL does not read the
Cartosat ``*_MET.TXT`` (NRSC ``Key=Value`` lines), so this module reads that itself. It
picks out what the run needs: the satellite, the acquisition time, the viewing geometry (an
image far off nadir moves with height errors, so its accuracy depends on it), the ground
sample distance and the colour of each band.

Values a product does not give are None: nothing is inferred from the sensor's type.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from rasterio._err import CPLE_BaseError
from rasterio.enums import ColorInterp
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import DatasetReader

from georeg import untrusted_json
from georeg.geometry.ortho import Band
from georeg.parsers.raster import open_raster

#: A downloaded product's licence tag (georeg.connectors.image_search.LICENCE_FILE).
LICENCE_FILE: Final = "georeg-licence.json"

#: WorldView band orders by the ``.IMD`` ``bandId`` ("Multi" has 4 or 8 bands), as the
#: files store them: "P" panchromatic, "C" coastal, "Y" yellow, "RE" red edge.
_DG_BANDS: Final[dict[str, tuple[tuple[str, ...], ...]]] = {
    "P": (("P",),),
    "RGB": (("R", "G", "B"),),
    "BGRN": (("B", "G", "R", "N"),),
    "NRG": (("N", "R", "G"),),
    "Multi": (("B", "G", "R", "N"), ("C", "B", "G", "Y", "R", "RE", "N", "N2")),
}
_COLOURS: Final = {ColorInterp.red: "R", ColorInterp.green: "G", ColorInterp.blue: "B",
                   ColorInterp.gray: "P", ColorInterp.pan: "P", ColorInterp.nir: "N",
                   ColorInterp.alpha: "A"}  # fmt: skip


@dataclass(frozen=True, slots=True)
class SensorMetadata:
    #: Satellite, as GDAL normalises it (for example "WV03", "PNEO 3").
    satellite: str | None = None
    #: Acquisition time (UTC).
    acquired: datetime | None = None
    #: Angle between the view direction and nadir at the satellite, degrees.
    off_nadir_deg: float | None = None
    #: Angle between the view direction and the vertical on the ground, degrees: a
    #: height error of dh moves the image by dh * tan(incidence).
    incidence_deg: float | None = None
    sun_elevation_deg: float | None = None
    #: Ground sample distance at the scene centre, metres.
    gsd_m: float | None = None
    #: The colour of each band in file order ("P", "R", "G", "B", "N", ...; "A" alpha),
    #: if known.
    bands: tuple[str, ...] | None = None
    #: The supplier's order ID, when its metadata names one (FR-SRC-004).
    order_id: str | None = None
    #: The provider and licence a downloaded product's licence file names (FR-SRC-004).
    provider: str | None = None
    licence: str | None = None

    @property
    def view_angle(self) -> tuple[float, str] | None:
        """The incidence angle (degrees, unsigned) and its name; the off-nadir angle, a
        little smaller, when the product gives no incidence. None when neither is given,
        or the angle is not below 90 degrees (broken metadata: no view of the ground)."""
        if self.incidence_deg is not None:
            angle, name = abs(self.incidence_deg), "incidence"
        elif self.off_nadir_deg is not None:
            angle, name = abs(self.off_nadir_deg), "off-nadir angle (no incidence given)"
        else:
            return None
        return (angle, name) if angle < 90.0 else None


def _float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(text.strip().strip('"'))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _worldview(imd: dict[str, str], count: int) -> SensorMetadata:
    def get(key: str) -> float | None:
        return _float(imd.get(f"IMAGE_1.{key}"))

    sat_el = get("meanSatEl")
    orders = _DG_BANDS.get(imd.get("bandId", "").strip('"'), ())
    return SensorMetadata(
        off_nadir_deg=get("meanOffNadirViewAngle"),
        incidence_deg=None if sat_el is None else 90.0 - sat_el,
        sun_elevation_deg=get("meanSunEl"),
        gsd_m=get("meanCollectedGSD"),
        bands=next((b for b in orders if len(b) == count), None),  # one that fits the file
        order_id=imd.get("productOrderId", "").strip().strip('"') or None,
    )


_SPECTRAL: Final = re.compile(r"Band_Measurement_List\.Band_Spectral_Range(?:_(\d+))?\.(\w+)$")
#: Colours by the centre of a band's spectral range, micrometres (upper bounds): deep
#: blue ("C", as WorldView's coastal), blue, green, red, red edge, near infrared.
_BY_WAVELENGTH: Final = ((0.45, "C"), (0.52, "B"), (0.59, "G"), (0.70, "R"), (0.75, "RE"),
                         (1.0, "N"))  # fmt: skip


def _dimap_bands(imd: dict[str, str], count: int) -> tuple[str, ...] | None:
    """The band colours from the DIMAP's ``Band_Spectral_Range`` blocks, one per band of
    the file in file order (as GDAL's DIMAP driver reads them; on the Pléiades 1B MS
    sample B0..B3, blue, green, red, near infrared, which matched as such): the centre of
    each band's range gives its colour. None when the blocks do not fit a file of
    ``count`` bands."""
    blocks: dict[int, dict[str, str]] = {}
    for k, v in imd.items():
        if m := _SPECTRAL.search(k):
            blocks.setdefault(int(m[1] or 1), {})[m[2]] = v.strip()
    if sorted(blocks) != list(range(1, count + 1)):
        return None
    if count == 1:
        return ("P",) if blocks[1].get("BAND_ID", "").upper() in ("P", "PAN") else None
    colours = []
    for block in (blocks[i] for i in range(1, count + 1)):
        low, high = _float(block.get("MIN")), _float(block.get("MAX"))
        if low is None or high is None:
            return None
        centre = (low + high) / 2 * (1e-3 if block.get("MEASURE_UNIT") == "nanometer" else 1)
        colours.append(next((c for top, c in _BY_WAVELENGTH if centre < top), "?"))
    return tuple(colours)


def _dimap(imd: dict[str, str], count: int) -> SensorMetadata:
    """Pléiades and Pléiades Neo: the angles of the scene centre (the
    ``Located_Geometric_Values`` block whose ``LOCATION_TYPE`` is "Center") and the band
    colours."""
    bands = _dimap_bands(imd, count)
    centre = next(
        (k.removesuffix("LOCATION_TYPE") for k, v in imd.items()
         if k.endswith(".LOCATION_TYPE") and "Located_Geometric_Values" in k
         and v.strip().lower() == "center"),
        None,
    )  # fmt: skip
    if centre is None:
        return SensorMetadata(bands=bands)

    def get(name: str) -> float | None:
        keys = [k for k in imd if k.startswith(centre) and k.endswith(f".{name}")]
        return _float(imd[keys[0]]) if len(keys) == 1 else None

    along, across = get("GSD_ALONG_TRACK"), get("GSD_ACROSS_TRACK")
    return SensorMetadata(
        off_nadir_deg=get("VIEWING_ANGLE"),
        incidence_deg=get("INCIDENCE_ANGLE"),
        sun_elevation_deg=get("SUN_ELEVATION"),
        gsd_m=None if along is None or across is None else math.sqrt(along * across),
        bands=bands,
    )


def _met_file(image: Path) -> Path | None:
    """The NRSC ``*_MET.TXT`` of an image: the one whose prefix starts the image's name
    (``221886521_F_MET.TXT`` for ``221886521_F_BAND.tif``), else the only one there."""
    try:
        mets = [f for f in image.parent.iterdir() if f.name.upper().endswith("_MET.TXT")]
    except OSError:
        return None
    named = [f for f in mets if image.stem.upper().startswith(f.name[:-8].upper())]
    if len(named) == 1:
        return named[0]
    return mets[0] if len(mets) == 1 else None


def _nrsc(path: Path) -> SensorMetadata:
    """Cartosat (NRSC) ``*_MET.TXT``: :func:`nrsc_metadata` of the file at ``path``."""
    try:
        text = path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return SensorMetadata()
    return nrsc_metadata(text)


def nrsc_metadata(text: str) -> SensorMetadata:
    """Cartosat (NRSC) ``*_MET.TXT`` text: satellite, pass date, incidence and sun
    elevation."""
    # Whole keys only: SatelliteHeading sits next to SunElevation.
    pairs = (line.partition("=") for line in text.splitlines() if "=" in line)
    met = {k.strip(): v.strip() for k, _, v in pairs}
    try:
        acquired = datetime.strptime(met.get("DateOfPass", ""), "%d%b%y").replace(tzinfo=UTC)
    except ValueError:
        acquired = None
    return SensorMetadata(
        satellite=met.get("SatID") or None,
        acquired=acquired,
        incidence_deg=_float(met.get("AngleIncidence")),
        sun_elevation_deg=_float(met.get("SunElevation")),
    )


def _vendor_tags(src: DatasetReader) -> tuple[dict[str, str], dict[str, str]]:
    """GDAL's ``IMD`` and ``IMAGERY`` metadata of ``src``. GDAL's DIMAP driver (a product
    opened by its ``DIM_*.XML``) fills neither, so they come from the first image file the
    DIMAP names: its reader finds the same ``DIM_*.XML`` (every tile's does). An image
    file that does not open raises (the run could not read its pixels either)."""
    imd, imagery = src.tags(ns="IMD"), src.tags(ns="IMAGERY")
    if imd or src.driver != "DIMAP":
        return imd, imagery
    image_file = next((n for n in src.files if not n.upper().endswith(".XML")), None)
    if image_file is None:
        return imd, imagery
    with warnings.catch_warnings():
        # Raw (Level-1) imagery has no geotransform, which is expected here.
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with open_raster(image_file) as image:
            return image.tags(ns="IMD"), image.tags(ns="IMAGERY")


def read_metadata(src: DatasetReader) -> SensorMetadata:
    """The sensor metadata GDAL found with ``src``, or a Cartosat ``*_MET.TXT`` beside it
    (empty when there is none)."""
    imd, imagery = _vendor_tags(src)
    acquired = None
    if "ACQUISITIONDATETIME" in imagery:
        try:
            acquired = datetime.strptime(imagery["ACQUISITIONDATETIME"], "%Y-%m-%d %H:%M:%S")
            acquired = acquired.replace(tzinfo=UTC)
        except ValueError:
            acquired = None
    if "IMAGE_1.satId" in imd:
        found = _worldview(imd, src.count)
    elif any(k.endswith("Strip_Source.MISSION") for k in imd):
        found = _dimap(imd, src.count)
    elif (met := _met_file(Path(src.name))) is not None:
        found = _nrsc(met)
    else:
        found = SensorMetadata()
    try:
        colours = tuple(_COLOURS.get(c, "?") for c in src.colorinterp)
    except CPLE_BaseError:
        # GDAL reports a sidecar it cannot read (a vendor _RPC.TXT in another layout, say)
        # on the first metadata access. The RPC comes from elsewhere; the colours are
        # unknown, so a multi-band image then needs its order from the vendor or --bands.
        colours = ()
    # The file's own colour interpretation, when the vendor's files gave no band order:
    # red, green and blue, or one grey band beside alpha bands. (A lone grey first band
    # is GDAL's default for any multi-band file, so it says nothing on its own.)
    rgb = len(set(colours) & {"R", "G", "B"}) == 3
    grey = "A" in colours and [c for c in colours if c != "A"] == ["P"]
    bands = found.bands if found.bands is not None or not (rgb or grey) else colours
    tag = _licence_file(Path(src.name))
    return replace(found, satellite=imagery.get("SATELLITEID", found.satellite),
                   acquired=acquired or found.acquired, bands=bands,
                   order_id=found.order_id or tag.get("order_id"),
                   provider=tag.get("provider"), licence=tag.get("licence"))  # fmt: skip


def _licence_file(image: Path) -> dict[str, str]:
    """The licence tag of a product the app downloaded (``georeg-licence.json`` beside
    the image, :mod:`georeg.connectors.image_search`): provider, licence and order ID,
    the ones it gives as text. Empty when there is none or it does not read."""
    try:
        text = (image.parent / LICENCE_FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return {}
    return parse_licence_tag(text)


def parse_licence_tag(text: str) -> dict[str, str]:
    """The provider, licence and order ID a licence tag's JSON ``text`` gives as text;
    empty when it does not read."""
    try:
        tag = untrusted_json.loads(text[:100_000])
    except ValueError:
        return {}
    if not isinstance(tag, dict):
        return {}
    return {k: v.strip() for k in ("provider", "licence", "order_id")
            if isinstance(v := tag.get(k), str) and v.strip()}  # fmt: skip


class BandError(ValueError):
    """The band to match cannot be chosen in an image of ``count`` bands."""

    def __init__(self, message: str, count: int) -> None:
        super().__init__(message)
        self.count = count


class UnknownBandsError(BandError):
    """A multi-band image whose colours neither the file nor its metadata gives."""

    def __init__(self, count: int) -> None:
        super().__init__(
            f"the image has {count} bands and neither the file nor its metadata says which "
            "is red, green and blue: give --bands R,G,B (or one band)",
            count,
        )


def parse_band(text: str) -> Band:
    """``"3,2,1"`` (the red, green and blue bands) or ``"1"`` (one band), 1-based."""
    try:
        values = tuple(int(v) for v in text.split(","))
    except ValueError:
        raise ValueError(f"bands are 1-based integers, got {text}") from None
    if len(values) not in {1, 3} or min(values) < 1:
        raise ValueError(f"give one band or three (R,G,B), got {text}")
    return values[0] if len(values) == 1 else (values[0], values[1], values[2])


#: The usual red, green and blue bands by band count, as a suggestion for the user to
#: confirm, never applied unasked: Maxar's 4-band products are blue, green, red, NIR, and
#: WorldView's 8-band ones coastal, blue, green, yellow, red, red edge, NIR 1 and 2.
_USUAL_RGB: Final = {4: "3,2,1", 8: "5,3,2"}


def band_choices(count: int, most: int) -> tuple[tuple[str, ...], str]:
    """At most ``most`` answers to offer for an image of ``count`` bands whose colours are
    unknown (red, green and blue band numbers, or one band), and the one to suggest."""
    rgb = [c for c in (_USUAL_RGB.get(count), "1,2,3", "3,2,1") if c] if count >= 3 else []
    singles = [str(b) for b in range(1, min(count, most - len(rgb)) + 1)]
    options = tuple(dict.fromkeys([*rgb, *singles]))
    return options, options[0]


def image_band(count: int, meta: SensorMetadata, override: Band | None = None) -> Band:
    """The band to match: ``override`` if given; the only band of a one-band image; the
    panchromatic band; or the luminance of the red, green and blue bands. Raises when
    the colours of a multi-band image are not known, rather than guess them."""
    band = override
    if band is None and count == 1:
        band = 1
    if band is None and meta.bands is not None:
        if "P" in meta.bands:
            band = meta.bands.index("P") + 1
        elif {"R", "G", "B"} <= set(meta.bands):
            r, g, b = (meta.bands.index(c) + 1 for c in "RGB")
            band = (r, g, b)
    if band is None:
        raise UnknownBandsError(count)
    if not all(1 <= b <= count for b in (band if isinstance(band, tuple) else (band,))):
        raise BandError(f"band {band} is not in an image of {count} bands", count)
    return band
