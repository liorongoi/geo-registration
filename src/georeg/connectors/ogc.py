"""Reading what a map service offers (SRS FR-CON-004): WMS 1.1.1 and 1.3.0 and WMTS 1.0.0
capabilities, and an ArcGIS REST service's description, so that an administrator can pick
the layer, style, format, CRS and tile matrix set.

Axis order: WMS 1.3.0 bounding boxes and WMTS corners follow the CRS's own axis order,
which for EPSG geographic CRSs (EPSG:4326) is latitude first. :func:`parse_crs` reads the
order from the CRS definition itself (its WKT2 axes), so a projected CRS with northing
first, such as EPSG:3035, is handled too.
"""

from __future__ import annotations

import json
import math
import re

# Entity declarations are refused before parsing (parse_xml), as defusedxml does.
# nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache
from typing import Final

from rasterio.crs import CRS
from rasterio.errors import CRSError

from georeg.connectors.http import ConnectorError, ServiceClient, local, parse_xml

#: Metres per degree in the OGC scale-denominator convention (WMTS 1.0.0, 6.1).
METRES_PER_DEGREE: Final = 2 * math.pi * 6378137.0 / 360.0
#: The OGC "standardized rendering pixel size", in metres.
OGC_PIXEL_M: Final = 0.28e-3

_CRS_FORMS: Final = (
    re.compile(r"^urn:ogc:def:crs:(?P<auth>EPSG|OGC):[\d.]*:(?P<code>\w+)$", re.IGNORECASE),
    re.compile(
        r"^https?://www\.opengis\.net/def/crs/(?P<auth>EPSG|OGC)/[\d.]+/(?P<code>\w+)$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?P<auth>EPSG|OGC|CRS):(?P<code>\w+)$", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class CrsInfo:
    crs: CRS
    #: Whether the CRS's first axis is northing or latitude (so boxes and corners given
    #: in its axis order must be swapped to x, y).
    north_first: bool
    #: Ground metres per CRS unit along a meridian at the equator.
    metres_per_unit: float
    #: Whether the unit shrinks with latitude like a Mercator projection (cos latitude).
    mercator: bool

    def ground_m(self, size: float, lat: float) -> float:
        """Ground metres covered by ``size`` CRS units at latitude ``lat`` (degrees),
        along a meridian (the coarser direction in a geographic CRS)."""
        scale = math.cos(math.radians(lat)) if self.mercator else 1.0
        return size * self.metres_per_unit * scale


def parse_crs(name: str) -> CrsInfo:
    """A CRS as an OGC document names it: ``EPSG:4326``, ``urn:ogc:def:crs:EPSG::3857``,
    ``http://www.opengis.net/def/crs/EPSG/0/32636`` or ``OGC:CRS84``."""
    return _parse_crs(name.strip())


@cache
def _parse_crs(name: str) -> CrsInfo:
    for form in _CRS_FORMS:
        if m := form.match(name):
            auth, code = m["auth"].upper(), m["code"]
            break
    else:
        raise ConnectorError(f"unsupported CRS name {name!r}")
    try:
        crs = CRS.from_user_input(f"OGC:{code}" if auth in {"OGC", "CRS"} else f"EPSG:{code}")
    except CRSError:
        raise ConnectorError(f"unknown CRS {name!r}") from None
    wkt = crs.to_wkt(version="WKT2_2019")
    axes = re.findall(r'AXIS\["[^"]*",(\w+)', wkt)
    north_first = bool(axes) and axes[0].lower() in {"north", "south"}
    per_unit = METRES_PER_DEGREE if crs.is_geographic else float(crs.linear_units_factor[1])
    mercator = re.search(r'METHOD\["(Popular Visualisation Pseudo )?Mercator', wkt) is not None
    return CrsInfo(crs, north_first, per_unit, mercator)


def _text(el: ET.Element | None) -> str:
    return (el.text or "").strip() if el is not None else ""


def _child(el: ET.Element, name: str) -> ET.Element | None:
    return next((c for c in el if local(c.tag) == name), None)


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el if local(c.tag) == name]


def _service_exception(root: ET.Element) -> str | None:
    """The text of an OGC service exception report, if ``root`` is one."""
    if local(root.tag) not in {"ServiceExceptionReport", "ExceptionReport"}:
        return None
    texts = [
        " ".join((e.text or "").split())
        for e in root.iter()
        if local(e.tag) in {"ServiceException", "ExceptionText"}
    ]
    return "; ".join(t for t in texts if t) or "the service reported an error"


# ------------------------------------------------------------------------- WMS


@dataclass(frozen=True, slots=True)
class WmsLayerInfo:
    name: str
    title: str
    styles: tuple[str, ...]
    crs: tuple[str, ...]
    #: (west, south, east, north) in degrees, when the service gives it.
    wgs84_bbox: tuple[float, float, float, float] | None


@dataclass(frozen=True, slots=True)
class WmsCapabilities:
    version: str
    formats: tuple[str, ...]
    layers: tuple[WmsLayerInfo, ...]
    max_width: int | None
    max_height: int | None


def wms_capabilities(client: ServiceClient, version: str = "1.3.0") -> WmsCapabilities:
    """The named layers a WMS offers, with the styles and CRSs each inherits."""
    root = client.get_xml(
        str(client.connection.url),
        {"SERVICE": "WMS", "REQUEST": "GetCapabilities", "VERSION": version},
    )
    if (err := _service_exception(root)) is not None:
        raise ConnectorError(f"GetCapabilities: {client.scrub(err)}")
    if local(root.tag) not in {"WMS_Capabilities", "WMT_MS_Capabilities"}:
        raise ConnectorError("the answer is not WMS capabilities; check the URL")
    capability = _child(root, "Capability")
    service = _child(root, "Service")
    if capability is None:
        raise ConnectorError("the WMS capabilities have no Capability section")
    request = _child(capability, "Request")
    get_map = _child(request, "GetMap") if request is not None else None
    formats = tuple(_text(f) for f in _children(get_map, "Format")) if get_map is not None else ()
    layers: list[WmsLayerInfo] = []

    def walk(
        el: ET.Element,
        styles: tuple[str, ...],
        crs: tuple[str, ...],
        bbox: tuple[float, float, float, float] | None,
    ) -> None:
        styles = styles + tuple(_text(_child(s, "Name")) for s in _children(el, "Style"))
        crs = crs + tuple(_text(c) for c in [*_children(el, "CRS"), *_children(el, "SRS")])
        bbox = _wms_geo_bbox(el) or bbox
        name = _text(_child(el, "Name"))
        if name:
            layers.append(
                WmsLayerInfo(
                    name,
                    _text(_child(el, "Title")) or name,
                    tuple(dict.fromkeys(styles)),
                    tuple(dict.fromkeys(crs)),
                    bbox,
                )
            )
        for sub in _children(el, "Layer"):
            walk(sub, styles, crs, bbox)

    for top in _children(capability, "Layer"):
        walk(top, (), (), None)

    def size(tag: str) -> int | None:
        v = _text(_child(service, tag)) if service is not None else ""
        return int(v) if v.isdigit() and int(v) > 0 else None

    return WmsCapabilities(
        root.get("version", version), formats, tuple(layers), size("MaxWidth"), size("MaxHeight")
    )


def _wms_geo_bbox(el: ET.Element) -> tuple[float, float, float, float] | None:
    try:
        if (b := _child(el, "EX_GeographicBoundingBox")) is not None:
            v = [
                float(_text(_child(b, k)))
                for k in (
                    "westBoundLongitude",
                    "southBoundLatitude",
                    "eastBoundLongitude",
                    "northBoundLatitude",
                )
            ]
            return v[0], v[1], v[2], v[3]
        if (b := _child(el, "LatLonBoundingBox")) is not None:
            return (
                float(b.get("minx", "")),
                float(b.get("miny", "")),
                float(b.get("maxx", "")),
                float(b.get("maxy", "")),
            )
    except ValueError:
        return None
    return None


# ------------------------------------------------------------------------ WMTS


@dataclass(frozen=True, slots=True)
class TileMatrix:
    identifier: str
    scale_denominator: float
    #: Top-left corner, (x, y) in CRS units whatever the CRS's axis order.
    top_left: tuple[float, float]
    tile_width: int
    tile_height: int
    matrix_width: int
    matrix_height: int


@dataclass(frozen=True, slots=True)
class TileMatrixSet:
    identifier: str
    crs_name: str
    matrices: tuple[TileMatrix, ...]

    @property
    def crs(self) -> CrsInfo:
        return parse_crs(self.crs_name)

    def pixel_size(self, m: TileMatrix) -> float:
        """The matrix's pixel size in CRS units."""
        return m.scale_denominator * OGC_PIXEL_M / self.crs.metres_per_unit


@dataclass(frozen=True, slots=True)
class WmtsLayerInfo:
    identifier: str
    title: str
    styles: tuple[str, ...]
    default_style: str
    formats: tuple[str, ...]
    tile_matrix_sets: tuple[str, ...]
    #: REST tile URL templates by format.
    templates: dict[str, str]
    wgs84_bbox: tuple[float, float, float, float] | None


@dataclass(frozen=True, slots=True)
class WmtsCapabilities:
    layers: tuple[WmtsLayerInfo, ...]
    tile_matrix_sets: dict[str, TileMatrixSet]
    #: The KVP GetTile URL, when the service offers KVP.
    kvp_url: str | None


def wmts_capabilities(client: ServiceClient) -> WmtsCapabilities:
    """The layers and tile matrix sets a WMTS offers. ``client``'s URL is either the KVP
    endpoint or the REST ``WMTSCapabilities.xml`` document."""
    url = str(client.connection.url)
    rest = url.lower().endswith(".xml")  # Connection URLs carry no query
    params = {} if rest else {"SERVICE": "WMTS", "REQUEST": "GetCapabilities", "VERSION": "1.0.0"}
    root = client.get_xml(url, params)
    if (err := _service_exception(root)) is not None:
        raise ConnectorError(f"GetCapabilities: {client.scrub(err)}")
    if local(root.tag) != "Capabilities" or (contents := _child(root, "Contents")) is None:
        raise ConnectorError("the answer is not WMTS capabilities; check the URL")
    sets: dict[str, TileMatrixSet] = {}
    for s in _children(contents, "TileMatrixSet"):
        try:
            tms = _tile_matrix_set(s)
        except (ValueError, ConnectorError):
            continue  # a set in a CRS we cannot use: leave it out of the choice
        sets[tms.identifier] = tms
    layers = tuple(_wmts_layer(el) for el in _children(contents, "Layer"))
    return WmtsCapabilities(layers, sets, _kvp_get_tile(root))


def _tile_matrix_set(s: ET.Element) -> TileMatrixSet:
    ident = _text(_child(s, "Identifier"))
    crs_name = _text(_child(s, "SupportedCRS"))
    crs = parse_crs(crs_name)
    matrices = []
    for m in _children(s, "TileMatrix"):
        a, b = (float(v) for v in _text(_child(m, "TopLeftCorner")).split())
        matrices.append(
            TileMatrix(
                _text(_child(m, "Identifier")),
                float(_text(_child(m, "ScaleDenominator"))),
                (b, a) if crs.north_first else (a, b),
                int(_text(_child(m, "TileWidth"))),
                int(_text(_child(m, "TileHeight"))),
                int(_text(_child(m, "MatrixWidth"))),
                int(_text(_child(m, "MatrixHeight"))),
            )
        )
    if not ident or not matrices:
        raise ValueError("empty tile matrix set")
    return TileMatrixSet(ident, crs_name, tuple(matrices))


def _wmts_layer(el: ET.Element) -> WmtsLayerInfo:
    styles = [
        (_text(_child(s, "Identifier")), s.get("isDefault") == "true")
        for s in _children(el, "Style")
    ]
    default = next((n for n, d in styles if d), styles[0][0] if styles else "default")
    templates = {
        r.get("format", ""): r.get("template", "")
        for r in _children(el, "ResourceURL")
        if r.get("resourceType") == "tile" and r.get("template")
    }
    bbox: tuple[float, float, float, float] | None = None
    if (b := _child(el, "WGS84BoundingBox")) is not None:
        try:
            lo = [float(v) for v in _text(_child(b, "LowerCorner")).split()]
            hi = [float(v) for v in _text(_child(b, "UpperCorner")).split()]
            bbox = (lo[0], lo[1], hi[0], hi[1])
        except (ValueError, IndexError):
            pass  # an unreadable box is left out
    links = tuple(_text(_child(lk, "TileMatrixSet")) for lk in _children(el, "TileMatrixSetLink"))
    ident = _text(_child(el, "Identifier"))
    return WmtsLayerInfo(
        ident,
        _text(_child(el, "Title")) or ident,
        tuple(n for n, _ in styles),
        default,
        tuple(_text(f) for f in _children(el, "Format")),
        links,
        templates,
        bbox,
    )


def _kvp_get_tile(root: ET.Element) -> str | None:
    ops = _child(root, "OperationsMetadata")
    if ops is None:
        return None
    for op in _children(ops, "Operation"):
        if op.get("name") != "GetTile":
            continue
        for get in op.iter():
            if local(get.tag) != "Get":
                continue
            encodings = {_text(v) for v in get.iter() if local(v.tag) == "Value"}
            if not encodings or "KVP" in encodings:
                href = next((v for k, v in get.attrib.items() if local(k) == "href"), None)
                if href:
                    return href
    return None


# ---------------------------------------------------------------------- ArcGIS


@dataclass(frozen=True, slots=True)
class ArcGisInfo:
    kind: str  # "MapServer" or "ImageServer"
    wkid: int | None
    max_width: int | None
    max_height: int | None
    #: Pixel size in the service's CRS units (ImageServer only).
    pixel_size: float | None


def arcgis_info(client: ServiceClient) -> ArcGisInfo:
    """An ArcGIS REST MapServer or ImageServer's CRS and export size limit."""
    url = str(client.connection.url).rstrip("/")
    kind = url.rsplit("/", 1)[-1]
    if kind not in {"MapServer", "ImageServer"}:
        raise ConnectorError("an ArcGIS REST URL must end in /MapServer or /ImageServer")
    d = client.get_json(url, {"f": "json"})
    if not isinstance(d, dict):
        raise ConnectorError("the ArcGIS service's description is not a JSON object")
    if isinstance(err := d.get("error"), dict):
        raise ConnectorError(f"ArcGIS: {client.scrub(str(err.get('message', 'error')))}")
    sr = d.get("spatialReference")
    if not (isinstance(sr, dict) and sr):  # the service's own, else its extent's
        extent = d.get("extent")
        sr = extent.get("spatialReference") if isinstance(extent, dict) else None
    if not isinstance(sr, dict):
        sr = {}
    wkid = sr.get("latestWkid") or sr.get("wkid")

    def num(key: str) -> int | None:
        v = d.get(key)
        return int(v) if isinstance(v, int | float) and v > 0 else None

    px = d.get("pixelSizeX")
    return ArcGisInfo(
        kind,
        int(wkid) if isinstance(wkid, int) else None,
        num("maxImageWidth"),
        num("maxImageHeight"),
        float(px) if isinstance(px, int | float) else None,
    )


def exception_text(data: bytes) -> str | None:
    """The message of an OGC exception report or an ArcGIS JSON error in ``data``, or
    None when it is neither (a map request answered with an error instead of a picture)."""
    head = data.lstrip()[:1]
    if head == b"<":
        try:
            found = _service_exception(parse_xml(data, ""))
        except ConnectorError:
            found = None
        return found or "the service answered with a document instead of a picture"
    if head == b"{":
        try:
            d = json.loads(data)
        except ValueError:
            return "the service answered with text instead of a picture"
        if isinstance(d, dict) and isinstance(err := d.get("error"), dict):
            return str(err.get("message", "error"))
        return "the service answered with JSON instead of a picture"
    return None
