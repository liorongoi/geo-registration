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
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import rasterio
from rasterio._err import CPLE_BaseError
from rasterio.enums import ColorInterp
from rasterio.errors import RasterioIOError
from rasterio.io import DatasetReader

from georeg.geometry.ortho import Band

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
#: DIMAP band IDs by their place in the image file, as GDAL's DIMAP driver numbers them:
#: Pléiades B0..B3 (blue, green, red, near infrared), Pléiades Neo R, G, B, NIR, RE, DB.
_DIMAP_BAND: Final = {"P": 1, "PAN": 1, "B0": 1, "B1": 2, "B2": 3, "B3": 4,
                      "R": 1, "G": 2, "B": 3, "NIR": 4, "RE": 5, "DB": 6}  # fmt: skip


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
    )


def _dimap_bands(imd: dict[str, str], count: int) -> tuple[str, ...] | None:
    """The band colours from the DIMAP ``Band_Display_Order`` (red, green and blue
    channels), None when it does not fit a file of ``count`` bands."""
    ids = {c: next((v.strip().upper() for k, v in imd.items()
                    if k.endswith(f"Band_Display_Order.{c}_CHANNEL")), None)
           for c in ("RED", "GREEN", "BLUE")}  # fmt: skip
    if count == 1 and set(ids.values()) <= {"P", "PAN"} and None not in ids.values():
        return ("P",)
    places = [_DIMAP_BAND.get(i or "", 0) for i in ids.values()]
    if len(set(places)) != 3 or not all(1 <= p <= count for p in places):
        return None
    bands = ["?"] * count
    for colour, place in zip("RGB", places, strict=True):
        bands[place - 1] = colour
    return tuple(bands)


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
    """Cartosat (NRSC) ``*_MET.TXT``: satellite, pass date, incidence and sun elevation."""
    try:
        text = path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return SensorMetadata()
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
    opened by its ``DIM_*.XML``) fills neither, so they come from the image file the
    DIMAP names, whose reader finds the same ``DIM_*.XML``."""
    imd, imagery = src.tags(ns="IMD"), src.tags(ns="IMAGERY")
    if imd or src.driver != "DIMAP":
        return imd, imagery
    for name in src.files:
        if not name.upper().endswith(".XML"):
            try:
                with rasterio.open(name) as image:
                    return image.tags(ns="IMD"), image.tags(ns="IMAGERY")
            except (RasterioIOError, CPLE_BaseError):
                continue
    return imd, imagery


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
    return replace(found, satellite=imagery.get("SATELLITEID", found.satellite),
                   acquired=acquired or found.acquired, bands=bands)  # fmt: skip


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
        raise ValueError(
            f"the image has {count} bands and neither the file nor its metadata says which "
            "is red, green and blue: give --bands R,G,B (or one band)"
        )
    if not all(1 <= b <= count for b in (band if isinstance(band, tuple) else (band,))):
        raise ValueError(f"band {band} is not in an image of {count} bands")
    return band
