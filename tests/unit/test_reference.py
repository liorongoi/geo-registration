"""Reference connectors: WMS, WMTS, XYZ and ArcGIS REST, against fake services whose
pixels encode their own position, so a wrong axis order, offset or level shows."""

from __future__ import annotations

import io
import json
import math
import threading
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import numpy as np
import pytest
import rasterio
from PIL import Image
from pydantic import SecretStr, ValidationError

from georeg import cli
from georeg.connectors import http as http_mod
from georeg.connectors import reference
from georeg.connectors.http import (
    BasicAuth,
    ClientCredentialsAuth,
    Connection,
    ConnectorError,
    ServiceClient,
    TokenAuth,
    parse_xml,
    redact,
)
from georeg.connectors.ogc import (
    arcgis_info,
    exception_text,
    parse_crs,
    wms_capabilities,
    wmts_capabilities,
)
from georeg.connectors.reference import (
    MAX_PIXELS,
    ArcGisLayer,
    Area,
    ReferenceSource,
    WmsLayer,
    WmtsLayer,
    XyzLayer,
    fetch_reference,
    open_provider,
    pick_matrix,
    web_mercator_tms,
)

AREA = Area(34.78, 32.07, 34.80, 32.09, gsd_m=1.0)  # about 2 km square
Handler = Callable[[httpx.Request], httpx.Response]


def _png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def _code(cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """RGBA encoding global pixel (col, row): R, G = col, row mod 251; B = 7; opaque."""
    rgba = np.empty((*cols.shape, 4), np.uint8)
    rgba[..., 0], rgba[..., 1] = cols % 251, rows % 251
    rgba[..., 2], rgba[..., 3] = 7, 255
    return rgba


def _check_code(path: Path, c0: int, r0: int) -> None:
    with rasterio.open(path) as ds:
        data = ds.read()
        assert ds.count == 4
        assert ds.colorinterp[3].name == "alpha"
    rows, cols = np.mgrid[0 : data.shape[1], 0 : data.shape[2]]
    np.testing.assert_array_equal(data[0], (cols + c0) % 251)
    np.testing.assert_array_equal(data[1], (rows + r0) % 251)


def _client(handler: Handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


# ------------------------------------------------------------------- XYZ / WMTS


def _xyz_handler(
    seen: list[httpx.Request], missing: set[tuple[int, int, int]] = frozenset()
) -> Handler:
    lock = threading.Lock()

    def handler(req: httpx.Request) -> httpx.Response:
        with lock:
            seen.append(req)
        z, x, y = (int(v) for v in req.url.path.removesuffix(".png").split("/")[-3:])
        if (z, x, y) in missing:
            return httpx.Response(404)
        rows, cols = np.mgrid[y * 256 : (y + 1) * 256, x * 256 : (x + 1) * 256]
        return httpx.Response(
            200, content=_png(_code(cols, rows)), headers={"content-type": "image/png"}
        )

    return handler


def _mercator_pixel(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = 256 * 2**z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def test_xyz_mosaic_keeps_the_service_pixels_at_the_right_place(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    src = ReferenceSource(
        connection=Connection(url="https://tiles.test/base/", add_ons={"key": "s3cr3t-key"}),
        layer=XyzLayer(template="{z}/{x}/{y}.png"),
    )
    ref = fetch_reference(src, AREA, tmp_path, transport=_client(_xyz_handler(seen)))
    # 1 m asked at 32 deg N: zoom 17 has 1.013 m on the ground (too coarse), 18 has 0.51 m.
    assert ref.level.startswith("18 ")
    x0, _ = _mercator_pixel(AREA.west, AREA.north, 18)
    _, y0 = _mercator_pixel(AREA.west, AREA.north, 18)
    _check_code(ref.path, math.floor(x0), math.floor(y0))
    with rasterio.open(ref.path) as ds:
        assert ds.crs.to_epsg() == 3857
        tags = ds.tags()
        assert ds.overviews(1)  # a COG
    assert tags["GEOREG_PROTOCOL"] == "XYZ"
    assert "s3cr3t" not in str(tags)
    assert tags["GEOREG_REQUEST_POLYGON"].startswith("POLYGON ((34.78 32.07")
    assert all(r.url.params["key"] == "s3cr3t-key" for r in seen)


def test_a_second_fetch_of_the_same_area_uses_the_cache(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    src = ReferenceSource(
        connection=Connection(url="https://tiles.test/"),
        layer=XyzLayer(template="{z}/{x}/{y}.png", max_zoom=15),
    )
    first = fetch_reference(src, AREA, tmp_path, transport=_client(_xyz_handler(seen)))
    n = len(seen)
    again = fetch_reference(src, AREA, tmp_path, transport=_client(_xyz_handler(seen)))
    assert (first.cached, again.cached, again.path) == (False, True, first.path)
    assert len(seen) == n
    assert first.level.startswith("15 ")  # capped by max_zoom
    assert [p.name for p in tmp_path.iterdir()] == [first.path.name]  # no leftovers


def test_missing_tiles_stay_transparent(tmp_path: Path) -> None:
    x, y = _mercator_pixel(AREA.west, AREA.north, 16)
    first = (16, int(x // 256), int(y // 256))
    src = ReferenceSource(
        connection=Connection(url="https://tiles.test/"),
        layer=XyzLayer(template="{z}/{x}/{-y}.png", max_zoom=16),
    )
    seen: list[httpx.Request] = []
    tms_first = (16, first[1], 2**16 - 1 - first[2])
    ref = fetch_reference(src, AREA, tmp_path, transport=_client(_xyz_handler(seen, {tms_first})))
    assert ref.missing == 1
    with rasterio.open(ref.path) as ds:
        assert ds.read(4, window=((0, 1), (0, 1)))[0, 0] == 0
        assert ds.read(4).any()


WMTS_CAPS = """<?xml version="1.0"?>
<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1"
  xmlns:xlink="http://www.w3.org/1999/xlink" version="1.0.0">
 <ows:OperationsMetadata><ows:Operation name="GetTile"><ows:DCP><ows:HTTP>
  <ows:Get xlink:href="https://wmts.test/kvp?"><ows:Constraint name="GetEncoding">
   <ows:AllowedValues><ows:Value>KVP</ows:Value></ows:AllowedValues></ows:Constraint></ows:Get>
 </ows:HTTP></ows:DCP></ows:Operation></ows:OperationsMetadata>
 <Contents>
  <Layer><ows:Title>Ortho</ows:Title><ows:Identifier>ortho</ows:Identifier>
   <ows:WGS84BoundingBox><ows:LowerCorner>34 31</ows:LowerCorner>
    <ows:UpperCorner>36 33</ows:UpperCorner></ows:WGS84BoundingBox>
   <Style isDefault="true"><ows:Identifier>default</ows:Identifier></Style>
   <Format>image/png</Format>
   <TileMatrixSetLink><TileMatrixSet>geo</TileMatrixSet></TileMatrixSetLink>
   {resource}
  </Layer>
  <TileMatrixSet><ows:Identifier>geo</ows:Identifier>
   <ows:SupportedCRS>urn:ogc:def:crs:EPSG::4326</ows:SupportedCRS>
   {matrices}
  </TileMatrixSet>
  <TileMatrixSet><ows:Identifier>odd</ows:Identifier>
   <ows:SupportedCRS>urn:ogc:def:crs:FOO::1</ows:SupportedCRS>
  </TileMatrixSet>
 </Contents>
</Capabilities>"""

#: Pixel sizes in degrees of the fake geographic matrices (latitude first in corners).
_GEO_PX = [8.0e-5, 4.0e-5, 2.0e-5]


def _geo_matrices() -> str:
    out = []
    for i, px in enumerate(_GEO_PX):
        scale = px * 2 * math.pi * 6378137 / 360 / 0.28e-3
        out.append(
            f"<TileMatrix><ows:Identifier>L{i}</ows:Identifier>"
            f"<ScaleDenominator>{scale!r}</ScaleDenominator>"
            "<TopLeftCorner>90 -180</TopLeftCorner><TileWidth>256</TileWidth>"
            f"<TileHeight>256</TileHeight><MatrixWidth>{math.ceil(360 / px / 256)}</MatrixWidth>"
            f"<MatrixHeight>{math.ceil(180 / px / 256)}</MatrixHeight></TileMatrix>"
        )
    return "".join(out)


def _wmts_handler(rest: bool, seen: list[httpx.Request]) -> Handler:
    resource = (
        '<ResourceURL format="image/png" resourceType="tile" template="'
        'https://wmts.test/t/{Style}/{TileMatrixSet}/{TileMatrix}/{TileRow}/{TileCol}.png"/>'
        if rest
        else ""
    )
    caps = WMTS_CAPS.replace("{resource}", resource).replace("{matrices}", _geo_matrices())
    lock = threading.Lock()

    def handler(req: httpx.Request) -> httpx.Response:
        with lock:
            seen.append(req)
        q = req.url.params
        if q.get("REQUEST") == "GetCapabilities":
            return httpx.Response(200, text=caps)
        if rest:
            _, _, style, _, level, row, col = req.url.path.removesuffix(".png").split("/")
            assert style == "default"
        else:
            assert q["LAYER"] == "ortho"
            assert q["TILEMATRIXSET"] == "geo"
            level, row, col = q["TILEMATRIX"], q["TILEROW"], q["TILECOL"]
        assert level == "L2"
        r, c = int(row), int(col)
        rows, cols = np.mgrid[r * 256 : (r + 1) * 256, c * 256 : (c + 1) * 256]
        return httpx.Response(200, content=_png(_code(cols, rows)))

    return handler


@pytest.mark.parametrize("rest", [False, True])
def test_wmts_in_a_latitude_first_crs(tmp_path: Path, rest: bool) -> None:
    seen: list[httpx.Request] = []
    src = ReferenceSource(
        connection=Connection(url="https://wmts.test/kvp"),
        layer=WmtsLayer(layer="ortho", tile_matrix_set="geo"),
    )
    area = Area(34.78013, 32.07017, 34.80011, 32.09019, gsd_m=3.0)
    ref = fetch_reference(src, area, tmp_path, transport=_client(_wmts_handler(rest, seen)))
    # 3 m: L0 is 8.9 m on the ground, L1 4.5 m, L2 2.2 m: L2 is the one not coarser.
    assert ref.level.startswith("L2 ")
    px = _GEO_PX[2]
    c0 = math.floor((area.west + 180) / px)
    r0 = math.floor((90 - area.north) / px)
    _check_code(ref.path, c0, r0)
    with rasterio.open(ref.path) as ds:
        assert ds.crs.to_epsg() == 4326
        assert ds.transform.c == pytest.approx(-180 + c0 * px)
        assert ds.transform.f == pytest.approx(90 - r0 * px)


def test_wmts_capabilities_list_layers_and_sets() -> None:
    seen: list[httpx.Request] = []
    conn = Connection(url="https://wmts.test/kvp")
    with ServiceClient(conn, transport=_client(_wmts_handler(True, seen))) as client:
        caps = wmts_capabilities(client)
    (layer,) = caps.layers
    assert (layer.identifier, layer.default_style, layer.tile_matrix_sets) == (
        "ortho",
        "default",
        ("geo",),
    )
    assert layer.wgs84_bbox == (34, 31, 36, 33)
    assert list(caps.tile_matrix_sets) == ["geo"]  # the set in an unknown CRS is left out
    assert caps.tile_matrix_sets["geo"].matrices[0].top_left == (-180, 90)
    assert caps.kvp_url == "https://wmts.test/kvp?"


def test_wmts_unknown_layer_or_set(tmp_path: Path) -> None:
    t = _client(_wmts_handler(False, []))
    for layer, msg in [
        (WmtsLayer(layer="nope", tile_matrix_set="geo"), "no layer"),
        (WmtsLayer(layer="ortho", tile_matrix_set="odd"), "no tile matrix set"),
    ]:
        src = ReferenceSource(connection=Connection(url="https://wmts.test/kvp"), layer=layer)
        with pytest.raises(ConnectorError, match=msg):
            fetch_reference(src, AREA, tmp_path, transport=t)


def test_pick_matrix_takes_the_finest_when_all_are_coarser() -> None:
    tms = web_mercator_tms()
    assert pick_matrix(tms, Area(0, 0, 1, 1, gsd_m=0.001)).identifier == "24"
    assert pick_matrix(tms, Area(0, 0, 1, 1, gsd_m=1e7)).identifier == "0"


# ----------------------------------------------------------------- WMS / ArcGIS


def _map_handler(
    res: float, *, version: str, seen: list[httpx.Request], north_first: bool, arcgis: bool = False
) -> Handler:
    """Answers GetMap (or ArcGIS export) with pixels encoding round(centre / res)."""
    lock = threading.Lock()

    def handler(req: httpx.Request) -> httpx.Response:
        with lock:
            seen.append(req)
        q = req.url.params
        if arcgis:
            if q.get("f") == "json":
                return httpx.Response(
                    200,
                    json={
                        "spatialReference": {"wkid": 102100, "latestWkid": 3857},
                        "maxImageWidth": 1000,
                        "maxImageHeight": 1000,
                    },
                )
            x0, y0, x1, y1 = (float(v) for v in q["bbox"].split(","))
            w, h = (int(v) for v in q["size"].split(","))
        else:
            assert q["VERSION"] == version
            a, b, c, d = (float(v) for v in q["BBOX"].split(","))
            x0, y0, x1, y1 = (b, a, d, c) if north_first else (a, b, c, d)
            w, h = int(q["WIDTH"]), int(q["HEIGHT"])
        assert (x1 - x0) / w == pytest.approx(res)
        assert (y1 - y0) / h == pytest.approx(res)
        rr, cc = np.meshgrid(
            round(-y1 / res) + np.arange(h), round(x0 / res) + np.arange(w), indexing="ij"
        )
        return httpx.Response(200, content=_png(_code(cc, rr)))

    return handler


@pytest.mark.parametrize(
    ("version", "crs", "north_first"),
    [("1.3.0", "EPSG:4326", True), ("1.1.1", "EPSG:4326", False), ("1.3.0", "EPSG:32636", False)],
)
def test_wms_fetches_in_pieces_on_a_snapped_grid(
    tmp_path: Path, version: str, crs: str, north_first: bool
) -> None:
    info = parse_crs(crs)
    res = AREA.gsd_m / info.ground_m(1.0, AREA.mid_lat)
    seen: list[httpx.Request] = []
    src = ReferenceSource(
        connection=Connection(url="https://wms.test/ows?map=x"),
        layer=WmsLayer(layer="ortho", crs=crs, version=version, max_piece_px=700),
    )
    handler = _map_handler(res, version=version, seen=seen, north_first=north_first)
    ref = fetch_reference(src, AREA, tmp_path, transport=_client(handler))
    with rasterio.open(ref.path) as ds:
        t = ds.transform
        assert t.a == pytest.approx(res)
        c0, r0 = round(t.c / res), round(-t.f / res)
        assert t.c == pytest.approx(c0 * res)  # snapped
    _check_code(ref.path, c0, r0)
    assert ref.pieces == len(seen) > 4
    assert all(r.url.path == "/ows" for r in seen)


def test_wms_service_exception_is_reported_without_secrets(tmp_path: Path) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/vnd.ogc.se_xml"},
            text=(
                '<ServiceExceptionReport version="1.1.1"><ServiceException code="LayerNotDefined">'
                "Layer ortho unknown for key=hunter22</ServiceException></ServiceExceptionReport>"
            ),
        )

    src = ReferenceSource(
        connection=Connection(url="https://wms.test/ows", add_ons={"key": "hunter22"}),
        layer=WmsLayer(layer="ortho"),
    )
    with pytest.raises(ConnectorError) as e:
        fetch_reference(src, AREA, tmp_path, transport=_client(handler))
    assert "LayerNotDefined" not in str(e.value)
    assert "Layer ortho unknown for key=***" in str(e.value)
    assert "hunter22" not in str(e.value)
    assert list(tmp_path.iterdir()) == []  # the partial file is gone


def test_wrong_picture_size_is_refused(tmp_path: Path) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_png(np.zeros((10, 10, 4))))

    src = ReferenceSource(
        connection=Connection(url="https://wms.test/ows"), layer=WmsLayer(layer="o")
    )
    with pytest.raises(ConnectorError, match="10 x 10 picture"):
        fetch_reference(src, AREA, tmp_path, transport=_client(handler))


def test_not_a_picture(tmp_path: Path) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"\x00garbage")

    src = ReferenceSource(
        connection=Connection(url="https://wms.test/ows"), layer=WmsLayer(layer="o")
    )
    with pytest.raises(ConnectorError, match="not a picture"):
        fetch_reference(src, AREA, tmp_path, transport=_client(handler))


def test_arcgis_export_uses_the_service_size_limit(tmp_path: Path) -> None:
    info = parse_crs("EPSG:3857")
    res = AREA.gsd_m / info.ground_m(1.0, AREA.mid_lat)
    seen: list[httpx.Request] = []
    src = ReferenceSource(
        connection=Connection(url="https://ags.test/arcgis/rest/services/Ortho/MapServer"),
        layer=ArcGisLayer(layers="show:0"),
    )
    handler = _map_handler(res, version="", seen=seen, north_first=False, arcgis=True)
    ref = fetch_reference(src, AREA, tmp_path, transport=_client(handler))
    exports = [r for r in seen if r.url.path.endswith("/export")]
    assert len(exports) == ref.pieces
    assert all(int(v) <= 1000 for r in exports for v in r.url.params["size"].split(","))
    assert exports[0].url.params["layers"] == "show:0"
    assert exports[0].url.params["bboxSR"] == "3857"
    with rasterio.open(ref.path) as ds:
        c0, r0 = round(ds.transform.c / res), round(-ds.transform.f / res)
    _check_code(ref.path, c0, r0)


def test_arcgis_url_and_error() -> None:
    with (
        ServiceClient(Connection(url="https://ags.test/x")) as c,
        pytest.raises(ConnectorError, match="MapServer"),
    ):
        arcgis_info(c)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"code": 499, "message": "Token Required"}})

    with (
        ServiceClient(
            Connection(url="https://ags.test/ImageServer"), transport=_client(handler)
        ) as c,
        pytest.raises(ConnectorError, match="Token Required"),
    ):
        arcgis_info(c)


def test_area_too_large(tmp_path: Path) -> None:
    src = ReferenceSource(
        connection=Connection(url="https://wms.test/ows"), layer=WmsLayer(layer="o")
    )
    big = Area(0, 0, 10, 10, gsd_m=1.0)
    assert MAX_PIXELS < 10 * 111_000**2
    with pytest.raises(ConnectorError, match="smaller area"):
        fetch_reference(src, big, tmp_path, transport=_client(lambda _: httpx.Response(500)))


def test_area_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="west < east"):
        Area(1, 0, 0, 1, gsd_m=1)


# ------------------------------------------------------------------ capabilities


WMS_CAPS = """<?xml version="1.0"?>
<!DOCTYPE WMT_MS_Capabilities SYSTEM "http://schemas.opengis.net/wms/1.1.1/capabilities_1_1_1.dtd">
<WMT_MS_Capabilities version="1.1.1">
 <Service><Name>OGC:WMS</Name><MaxWidth>4096</MaxWidth><MaxHeight>4096</MaxHeight></Service>
 <Capability>
  <Request><GetMap><Format>image/png</Format><Format>image/jpeg</Format></GetMap></Request>
  <Layer><Title>root</Title><SRS>EPSG:4326</SRS>
   <LatLonBoundingBox minx="34" miny="31" maxx="36" maxy="33"/>
   <Style><Name>plain</Name></Style>
   <Layer><Name>ortho</Name><Title>Orthophoto</Title><SRS>EPSG:3857</SRS>
    <Style><Name>bright</Name></Style></Layer>
  </Layer>
 </Capability>
</WMT_MS_Capabilities>"""


def test_wms_capabilities_inherit_styles_and_crs() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.params["REQUEST"] == "GetCapabilities"
        return httpx.Response(200, text=WMS_CAPS)

    with ServiceClient(Connection(url="https://wms.test/ows"), transport=_client(handler)) as c:
        caps = wms_capabilities(c, "1.1.1")
    assert caps.version == "1.1.1"
    assert caps.formats == ("image/png", "image/jpeg")
    assert (caps.max_width, caps.max_height) == (4096, 4096)
    (layer,) = caps.layers
    assert layer.styles == ("plain", "bright")
    assert layer.crs == ("EPSG:4326", "EPSG:3857")
    assert layer.wgs84_bbox == (34, 31, 36, 33)


def test_wms_130_capabilities_and_errors() -> None:
    caps130 = (
        '<WMS_Capabilities xmlns="http://www.opengis.net/wms" version="1.3.0"><Capability>'
        "<Layer><Name>a</Name><CRS>CRS:84</CRS><EX_GeographicBoundingBox>"
        "<westBoundLongitude>1</westBoundLongitude><southBoundLatitude>2</southBoundLatitude>"
        "<eastBoundLongitude>3</eastBoundLongitude><northBoundLatitude>4</northBoundLatitude>"
        "</EX_GeographicBoundingBox></Layer></Capability></WMS_Capabilities>"
    )
    docs = iter(
        [
            caps130,
            "<html/>",
            "<WMS_Capabilities/>",
            "<ServiceExceptionReport><ServiceException>bad</ServiceException></ServiceExceptionReport>",
        ]
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=next(docs))

    with ServiceClient(Connection(url="https://wms.test/ows"), transport=_client(handler)) as c:
        caps = wms_capabilities(c)
        assert caps.layers[0].wgs84_bbox == (1, 2, 3, 4)
        assert caps.max_width is None
        with pytest.raises(ConnectorError, match="not WMS capabilities"):
            wms_capabilities(c)
        with pytest.raises(ConnectorError, match="no Capability"):
            wms_capabilities(c)
        with pytest.raises(ConnectorError, match="bad"):
            wms_capabilities(c)


def test_entities_are_refused() -> None:
    bomb = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><x>&a;</x>'
    with pytest.raises(ConnectorError, match="entities"):
        parse_xml(bomb, "doc")
    with pytest.raises(ConnectorError, match="not valid XML"):
        parse_xml(b"<x>", "doc")


def test_parse_crs_forms_and_axis_order() -> None:
    assert parse_crs("urn:ogc:def:crs:EPSG::4326").north_first
    assert parse_crs("http://www.opengis.net/def/crs/EPSG/0/3035").north_first
    assert not parse_crs("urn:ogc:def:crs:OGC:1.3:CRS84").north_first
    assert not parse_crs("EPSG:32636").north_first
    merc = parse_crs("EPSG:3857")
    assert merc.mercator
    assert merc.ground_m(1.0, 60.0) == pytest.approx(0.5)
    assert not parse_crs("EPSG:32636").mercator
    with pytest.raises(ConnectorError, match="unsupported"):
        parse_crs("foo")
    with pytest.raises(ConnectorError, match="unknown"):
        parse_crs("EPSG:1")


def test_exception_text() -> None:
    assert exception_text(b"\x89PNG") is None
    assert exception_text(b"<html>") == "the service answered with a document instead of a picture"
    assert exception_text(b"<a/>") == "the service answered with a document instead of a picture"
    assert exception_text(b'{"error": {"message": "nope"}}') == "nope"
    assert exception_text(b"{}") == "the service answered with JSON instead of a picture"
    assert exception_text(b"{x") == "the service answered with text instead of a picture"


# ------------------------------------------------------------------ HTTP client


def test_credentials_only_go_to_the_connection_origin() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200)

    conn = Connection(
        url="https://svc.test/ows",
        add_ons={"instance": "abc123"},
        auth=BasicAuth(username="u", password=SecretStr("pw")),
    )
    with ServiceClient(conn, transport=_client(handler)) as c:
        c.get("https://svc.test/other", {"a": 1})
        c.get("https://elsewhere.test/tile")
    own, other = seen
    assert own.headers["authorization"].startswith("Basic ")
    assert parse_qs(urlsplit(str(own.url)).query) == {"a": ["1"], "instance": ["abc123"]}
    assert "authorization" not in other.headers
    assert other.url.query == b""


def test_retry_after_then_success_and_quota() -> None:
    answers = iter(
        [
            httpx.Response(429, headers={"retry-after": "3"}),
            httpx.Response(503),
            httpx.Response(200, headers={"x-ratelimit-remaining": "41"}),
        ]
    )
    slept: list[float] = []
    with ServiceClient(
        Connection(url="https://svc.test/"),
        transport=_client(lambda _: next(answers)),
        sleep=slept.append,
    ) as c:
        assert c.get("https://svc.test/x").status_code == 200
        assert c.quota_remaining == 41
    assert slept == [3.0, 2.0]


def test_long_retry_after_and_errors_in_words() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return {
            "/slow": httpx.Response(429, headers={"retry-after": "3600"}),
            "/denied": httpx.Response(401),
            "/teapot": httpx.Response(418),
        }[req.url.path]

    with ServiceClient(
        Connection(url="https://svc.test/"), transport=_client(handler), sleep=lambda _: None
    ) as c:
        with pytest.raises(ConnectorError, match="wait 3600 s"):
            c.get("https://svc.test/slow")
        with pytest.raises(ConnectorError, match="refused"):
            c.get("https://svc.test/denied?key=x")
        with pytest.raises(ConnectorError, match="HTTP 418") as e:
            c.get("https://svc.test/teapot")
        assert "?" not in str(e.value)


def test_dropped_connections_are_retried_then_reported() -> None:
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        raise httpx.ConnectError("boom", request=req)

    with (
        ServiceClient(
            Connection(url="https://svc.test/"), transport=_client(handler), sleep=lambda _: None
        ) as c,
        pytest.raises(ConnectorError, match="could not connect"),
    ):
        c.get("https://svc.test/x?key=secret")
    assert len(calls) == 6


def test_token_and_client_credentials() -> None:
    tokens = iter(["t1", "t2"])
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.url.path == "/token":
            assert req.headers["authorization"].startswith("Basic ")
            return httpx.Response(200, json={"access_token": next(tokens), "expires_in": 3600})
        if req.headers["authorization"] == "Bearer t1" and req.url.path == "/expired":
            return httpx.Response(401)
        return httpx.Response(200)

    cc = ClientCredentialsAuth(
        token_url="https://auth.test/token",  # noqa: S106 (a URL, not a password)
        client_id="id",
        client_secret=SecretStr("sec"),
        scope="read",
    )
    with ServiceClient(
        Connection(url="https://svc.test/", auth=cc), transport=_client(handler)
    ) as c:
        c.get("https://svc.test/a")
        c.get("https://svc.test/b")
        c.get("https://svc.test/expired")  # 401: renewed once
    paths = [(r.url.path, r.headers.get("authorization", "")) for r in seen]
    assert [p for p, _ in paths].count("/token") == 2
    assert paths[-1] == ("/expired", "Bearer t2")

    with ServiceClient(
        Connection(url="https://svc.test/", auth=TokenAuth(token=SecretStr("k"))),
        transport=_client(handler),
    ) as c:
        c.get("https://svc.test/a")
    assert seen[-1].headers["authorization"] == "Bearer k"


def test_token_service_failures() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return {"/bad": httpx.Response(401), "/odd": httpx.Response(200, json={"x": 1})}[
            req.url.path
        ]

    for path, msg in [("/bad", "refused the credentials"), ("/odd", "no access_token")]:
        cc = ClientCredentialsAuth(
            token_url=f"https://auth.test{path}", client_id="id", client_secret=SecretStr("sec")
        )
        with (
            ServiceClient(
                Connection(url="https://svc.test/", auth=cc), transport=_client(handler)
            ) as c,
            pytest.raises(ConnectorError, match=msg),
        ):
            c.get("https://svc.test/a")


def test_connection_validation_and_redaction() -> None:
    with pytest.raises(ValidationError, match="fragment"):
        Connection(url="https://svc.test/#x")
    conn = Connection(
        url="https://svc.test/", auth=BasicAuth(username="u", password=SecretStr("pw"))
    )
    assert "pw" not in repr(conn)
    assert redact("https://u:p@svc.test:8443/a/b?key=1#f") == "https://svc.test:8443/a/b"
    assert redact("http://[::1]/x?y") == "http://[::1]/x"


# ------------------------------------------------------------------------- CLI


def test_cli_fetch_and_layers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                              capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    seen: list[httpx.Request] = []
    handlers = {"tiles.test": _xyz_handler(seen), "wmts.test": _wmts_handler(False, seen)}
    real = http_mod.httpx.Client

    def client(*a: object, transport: object = None, **kw: object) -> httpx.Client:
        return real(*a, transport=_client(lambda r: handlers[r.url.host](r)), **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(http_mod.httpx, "Client", client)
    xyz = tmp_path / "xyz.json"
    xyz.write_text(json.dumps({"connection": {"url": "https://tiles.test/"},
                               "layer": {"kind": "xyz", "template": "{z}/{x}/{y}.png",
                                         "max_zoom": 14}}))  # fmt: skip
    monkeypatch.setenv("GEOREG_SOURCE_PASSWORD", "pw")
    args = ["reference", "fetch", str(xyz), "--box", "34.78,32.07,34.80,32.09", "--gsd", "1",
            "--out", str(tmp_path / "cache"), "--user", "me"]  # fmt: skip
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert '"cached": false' in out
    assert seen[0].headers["authorization"].startswith("Basic ")
    assert cli.main([*args[:-2]]) == 0  # token-less, no user: the cache answers
    assert '"cached": true' in capsys.readouterr().out

    wmts = tmp_path / "wmts.json"
    wmts.write_text(json.dumps({"connection": {"url": "https://wmts.test/kvp"},
                                "layer": {"kind": "wmts", "layer": "ortho",
                                          "tile_matrix_set": "geo"}}))  # fmt: skip
    assert cli.main(["reference", "layers", str(wmts)]) == 0
    assert '"ortho"' in capsys.readouterr().out
    assert cli.main(["reference", "layers", str(xyz)]) == 0

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"connection": {"url": "https://x.test/",
                                              "auth": {"kind": "token", "token": "t"}},
                               "layer": {"kind": "xyz", "template": "{z}/{x}/{y}"}}))  # fmt: skip
    assert cli.main(["reference", "layers", str(bad)]) == 1
    monkeypatch.delenv("GEOREG_SOURCE_PASSWORD")
    assert cli.main(["reference", "layers", str(xyz), "--user", "me"]) == 1
    monkeypatch.setenv("GEOREG_SOURCE_TOKEN", "tok")
    assert cli.main(["reference", "layers", str(wmts)]) == 0
    assert seen[-1].headers["authorization"] == "Bearer tok"
    err = capsys.readouterr().err
    assert "keep credentials out of the source file" in err
    assert "needs the password in GEOREG_SOURCE_PASSWORD" in err


def test_a_pasted_url_is_split_into_sign_in_and_add_ons(tmp_path: Path) -> None:
    conn = Connection(url="https://me%40org:p%3Ass@wmts.test:8443/geo/wmts?token=abc&map=ortho")
    assert str(conn.url) == "https://wmts.test:8443/geo/wmts"
    assert isinstance(conn.auth, BasicAuth)
    assert (conn.auth.username, conn.auth.password.get_secret_value()) == ("me@org", "p:ss")
    assert conn.add_ons == {"token": "abc", "map": "ortho"}
    assert "p:ss" not in repr(conn)
    assert "abc" not in str(conn.url)

    # Fetching with it: Basic sign-in and the add-ons on every request, nowhere else.
    seen: list[httpx.Request] = []
    handler = _wmts_handler(True, seen)
    src = ReferenceSource(
        connection=Connection(url="https://u:pw@wmts.test/kvp?instance=xyz"),
        layer=WmtsLayer(layer="ortho", tile_matrix_set="geo"),
    )
    ref = fetch_reference(src, Area(34.78, 32.07, 34.781, 32.071, gsd_m=3), tmp_path,
                          transport=_client(handler))  # fmt: skip
    assert all(r.headers["authorization"].startswith("Basic ") for r in seen)
    assert all(r.url.params["instance"] == "xyz" for r in seen)
    with rasterio.open(ref.path) as ds:
        tags = str(ds.tags())
    assert "pw" not in tags
    assert "xyz" not in tags


def test_a_pasted_url_conflicts() -> None:
    auth = BasicAuth(username="a", password=SecretStr("b"))
    with pytest.raises(ValidationError, match="not both"):
        Connection(url="https://u:p@svc.test/", auth=auth)
    with pytest.raises(ValidationError, match="user:password@"):
        Connection(url="https://u@svc.test/")
    with pytest.raises(ValidationError, match="twice"):
        Connection(url="https://svc.test/?k=1", add_ons={"k": "2"})
    assert Connection(url="https://svc.test/?k=1", add_ons={"k": "1"}).add_ons == {"k": "1"}
    assert str(Connection(url="https://[::1]:8080").url) == "https://[::1]:8080/"


def test_query_in_url_is_kept_and_add_ons_never_override_the_request() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200)

    conn = Connection.model_validate(
        {"url": "https://h.test/wms?SERVICE=WMS&REQUEST=GetCapabilities&key=k1"}
    )
    with ServiceClient(conn, transport=_client(handler)) as c:
        c.get("https://h.test/mapserv?map=/x.map&", {"request": "GetMap"})
    q = dict(seen[0].url.params)
    assert q == {"map": "/x.map", "request": "GetMap", "SERVICE": "WMS", "key": "k1"}


def test_cache_hit_reports_missing_tiles_and_templates_differ(tmp_path: Path) -> None:
    x, y = _mercator_pixel(AREA.west, AREA.north, 14)
    gone = (14, int(x // 256), int(y // 256))
    seen: list[httpx.Request] = []
    t = _client(_xyz_handler(seen, {gone}))
    layer = XyzLayer(template="{z}/{x}/{y}.png?style=a", max_zoom=14)
    src = ReferenceSource(connection=Connection(url="https://tiles.test/"), layer=layer)
    first = fetch_reference(src, AREA, tmp_path, transport=t)
    again = fetch_reference(src, AREA, tmp_path, transport=t)
    assert first.missing == again.missing == 1
    assert again.cached
    other = src.model_copy(
        update={"layer": layer.model_copy(update={"template": "{z}/{x}/{y}.png?style=b"})}
    )
    assert fetch_reference(other, AREA, tmp_path, transport=t).path != first.path


def test_cli_refuses_a_password_in_the_source_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"connection": {"url": "https://u:pw@x.test/"},
                             "layer": {"kind": "xyz", "template": "{z}/{x}/{y}"}}))  # fmt: skip
    assert cli.main(["reference", "layers", str(f)]) == 1
    assert "keep credentials out" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("lacking", "zoom"),
    [(set(), 18), ({18}, 17), ({18, 17}, 16), ({18, 17, 16}, None)],
)
def test_a_coarser_level_is_fetched_where_the_finest_lacks_the_area(
    tmp_path: Path, lacking: set[int], zoom: int | None
) -> None:
    seen: list[httpx.Request] = []
    draw = _xyz_handler(seen)

    def handler(req: httpx.Request) -> httpx.Response:
        r = draw(req)
        return httpx.Response(404) if int(req.url.path.split("/")[-3]) in lacking else r

    layer = XyzLayer(template="{z}/{x}/{y}.png", max_zoom=18, coarser=2)
    src = ReferenceSource(connection=Connection(url="https://tiles.test/"), layer=layer)
    if zoom is None:
        with pytest.raises(ConnectorError, match="no picture of the area"):
            fetch_reference(src, AREA, tmp_path, transport=_client(handler))
        assert not list(tmp_path.iterdir())  # nothing kept: asked again next time
        return
    ref = fetch_reference(src, AREA, tmp_path, transport=_client(handler))
    assert ref.level.startswith(f"{zoom} ")
    assert ref.missing == 0


def test_a_coarser_level_is_fetched_where_the_finest_is_too_large(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer = XyzLayer(template="{z}/{x}/{y}.png", max_zoom=18)
    conn = Connection(url="https://tiles.test/")
    with ServiceClient(conn) as client:
        g = open_provider(client, layer).plan(AREA).grid
    monkeypatch.setattr(reference, "MAX_PIXELS", g.width * g.height - 1)
    src = ReferenceSource(connection=conn, layer=layer)
    with pytest.raises(ConnectorError, match="use a smaller area"):
        fetch_reference(src, AREA, tmp_path, transport=_client(_xyz_handler([])))
    src = ReferenceSource(connection=conn, layer=layer.model_copy(update={"coarser": 1}))
    ref = fetch_reference(src, AREA, tmp_path, transport=_client(_xyz_handler([])))
    assert ref.level.startswith("17 ")
