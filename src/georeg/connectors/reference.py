"""Reference orthophotos from map services, cached as local COGs (SRS FR-CON-001, 008, 010).

A :class:`ReferenceSource` is a :class:`~georeg.connectors.http.Connection` plus the layer
an administrator picked on it: a WMS layer, a WMTS layer, an XYZ/TMS tile template, or an
ArcGIS REST MapServer or ImageServer. :func:`fetch_reference` fetches the area a job
needs from it and writes one Cloud-Optimized GeoTIFF that the engine reads like any
orthophoto file, so the engine needs no change to use a service (the provider interface of
FR-CON-010: an area and a GSD in, a raster with its metadata out).

The output is RGBA (alpha marks where the service had no data) on the service's own grid:

- WMTS and XYZ: the tile matrix whose ground pixel is the coarsest one not coarser than
  the GSD asked for (or the finest there is), mosaicked without resampling, so the
  reference keeps the service's own pixels.
- WMS and ArcGIS: the CRS the administrator chose, at the GSD asked for, on a grid
  snapped to whole pixels so that the same area always gives the same request; areas
  wider than the service's size limit are fetched in pieces.

Pieces are fetched in parallel (``Connection.concurrency``) and written to disk as they
arrive, so an area of any size takes little memory. A tile the service does not have (404)
stays transparent. The COG carries the provider, layer, level, GSD, fetch time and the
request polygon in its metadata, and never a credential or an add-on.

:func:`fetch_reference` names the file after a hash of the request, so the same area from
the same source is fetched once and reused (the cache of FR-CON-008), and a file is
renamed into place only when complete.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, Literal, Protocol
from urllib.parse import urljoin

import httpx
import numpy as np
import rasterio
import rasterio.shutil
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from rasterio.enums import ColorInterp
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from georeg.connectors.http import Connection, ConnectorError, ServiceClient, redact
from georeg.connectors.ogc import (
    CrsInfo,
    TileMatrix,
    TileMatrixSet,
    arcgis_info,
    exception_text,
    parse_crs,
    wmts_capabilities,
)

#: The largest reference, in pixels, one fetch writes (a 50 km square at 1 m).
MAX_PIXELS: Final = 2_500_000_000
#: Pieces waiting to be written, per request in flight (bounds memory).
_QUEUE_PER_WORKER: Final = 4
#: The edge, in pixels, of a WMS or ArcGIS piece unless the service allows less.
DEFAULT_PIECE_PX: Final = 2048
#: Web Mercator's half-width and the scale denominator of its zoom level 0 (256 px tiles).
_MERCATOR_HALF: Final = 20037508.342789244
_MERCATOR_Z0_SCALE: Final = 559082264.0287178


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WmsLayer(_Model):
    kind: Literal["wms"] = "wms"
    layer: str = Field(min_length=1)
    style: str = ""
    format: str = "image/png"
    #: The CRS to request; a metric projected CRS near the images avoids distortion.
    crs: str = "EPSG:3857"
    version: Literal["1.1.1", "1.3.0"] = "1.3.0"
    max_piece_px: int = Field(default=DEFAULT_PIECE_PX, ge=64, le=16384)


class WmtsLayer(_Model):
    kind: Literal["wmts"] = "wmts"
    layer: str = Field(min_length=1)
    style: str = ""  # empty: the layer's default style
    format: str = "image/png"
    tile_matrix_set: str = Field(min_length=1)


class XyzLayer(_Model):
    """Web Mercator tiles of 256 pixels. ``template`` is joined to the connection URL and
    holds ``{z}``, ``{x}`` and ``{y}`` (or ``{-y}`` for TMS row order)."""

    kind: Literal["xyz"] = "xyz"
    template: str = Field(min_length=5, pattern=r"\{z\}")
    min_zoom: int = Field(default=0, ge=0, le=24)
    max_zoom: int = Field(default=19, ge=0, le=24)


class ArcGisLayer(_Model):
    kind: Literal["arcgis"] = "arcgis"
    crs: str = "EPSG:3857"
    #: MapServer only: which layers to draw, as ArcGIS's ``layers`` parameter ("show:0,2").
    layers: str | None = None
    format: str = "png32"
    max_piece_px: int = Field(default=DEFAULT_PIECE_PX, ge=64, le=16384)


Layer = Annotated[WmsLayer | WmtsLayer | XyzLayer | ArcGisLayer, Field(discriminator="kind")]


class ReferenceSource(_Model):
    """A service and the layer on it that serves as a reference orthophoto."""

    connection: Connection
    layer: Layer


@dataclass(frozen=True, slots=True)
class Area:
    """What a job needs: a box in WGS 84 degrees and a ground pixel size in metres."""

    west: float
    south: float
    east: float
    north: float
    gsd_m: float

    def __post_init__(self) -> None:
        ok = (
            -180 <= self.west < self.east <= 180
            and -90 <= self.south < self.north <= 90
            and math.isfinite(self.gsd_m)
            and self.gsd_m > 0
        )
        if not ok:
            raise ValueError(
                "the area must be west < east and south < north in degrees, with a positive GSD"
            )

    @property
    def mid_lat(self) -> float:
        return (self.south + self.north) / 2

    def polygon_wkt(self) -> str:
        w, s, e, n = self.west, self.south, self.east, self.north
        return f"POLYGON (({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"


@dataclass(frozen=True, slots=True)
class Grid:
    crs: CrsInfo
    transform: Affine
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class Piece:
    """One request: its URL and parameters, and where its picture lands on the grid
    (pixel offsets, which may lie outside it; the part outside is dropped)."""

    url: str
    params: Mapping[str, str | int | float]
    col: int
    row: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class Plan:
    grid: Grid
    pieces: list[Piece]
    #: Words that identify the level fetched (a tile matrix, a zoom, a GSD).
    level: str


class Provider(Protocol):
    """The plug-in interface (FR-CON-010): plan the requests for an area."""

    def plan(self, area: Area) -> Plan: ...

    def identity(self) -> dict[str, str]:
        """What names the service's content, without credentials (stored in the COG)."""
        ...


@dataclass(frozen=True, slots=True)
class Reference:
    path: Path
    #: Whether the file was already in the cache.
    cached: bool
    grid: Grid
    level: str
    pieces: int
    #: Pieces the service did not have (HTTP 404), left transparent.
    missing: int
    quota_remaining: int | None


# ------------------------------------------------------------------- providers


def _snapped_grid(info: CrsInfo, area: Area, res: float) -> tuple[Affine, int, int]:
    """A north-up grid of square ``res`` pixels covering ``area``, with its corner on a
    multiple of ``res``, so the same area always gives the same grid."""
    x0, y0, x1, y1 = transform_bounds(
        "EPSG:4326", info.crs, area.west, area.south, area.east, area.north, densify_pts=21
    )
    if not all(map(math.isfinite, (x0, y0, x1, y1))):
        raise ConnectorError("the area cannot be shown in the service's CRS")
    c0, r0 = math.floor(x0 / res), math.ceil(y1 / res)
    width, height = math.ceil(x1 / res) - c0, r0 - math.floor(y0 / res)
    _check_size(width, height, f"{area.gsd_m:g} m")
    return Affine(res, 0, c0 * res, 0, -res, r0 * res), max(width, 1), max(height, 1)


def _check_size(width: int, height: int, level: str) -> None:
    if width * height > MAX_PIXELS:
        raise ConnectorError(
            f"the area needs {width} x {height} pixels at {level}, more than the "
            f"{MAX_PIXELS / 1e9:g} billion one fetch may write; use a smaller area"
        )


def _map_pieces(
    transform: Affine, width: int, height: int, size: int
) -> Iterator[tuple[int, int, int, int, tuple[float, float, float, float]]]:
    """(col, row, width, height, (minx, miny, maxx, maxy)) of each piece of the grid."""
    for row in range(0, height, size):
        for col in range(0, width, size):
            w, h = min(size, width - col), min(size, height - row)
            minx, maxy = transform @ (col, row)
            maxx, miny = transform @ (col + w, row + h)
            yield col, row, w, h, (minx, miny, maxx, maxy)


@dataclass(frozen=True, slots=True)
class WmsProvider:
    url: str
    spec: WmsLayer

    def plan(self, area: Area) -> Plan:
        info = parse_crs(self.spec.crs)
        res = area.gsd_m / info.ground_m(1.0, area.mid_lat)
        transform, width, height = _snapped_grid(info, area, res)
        new = self.spec.version == "1.3.0"
        pieces = []
        for col, row, w, h, (x0, y0, x1, y1) in _map_pieces(
            transform, width, height, self.spec.max_piece_px
        ):
            box = (y0, x0, y1, x1) if new and info.north_first else (x0, y0, x1, y1)
            params = {
                "SERVICE": "WMS",
                "REQUEST": "GetMap",
                "VERSION": self.spec.version,
                "LAYERS": self.spec.layer,
                "STYLES": self.spec.style,
                "CRS" if new else "SRS": self.spec.crs,
                "BBOX": ",".join(repr(v) for v in box),
                "WIDTH": w,
                "HEIGHT": h,
                "FORMAT": self.spec.format,
                "TRANSPARENT": "TRUE",
            }
            pieces.append(Piece(self.url, params, col, row, w, h))
        return Plan(Grid(info, transform, width, height), pieces, f"{area.gsd_m:g} m")

    def identity(self) -> dict[str, str]:
        s = self.spec
        return {
            "protocol": f"WMS {s.version}",
            "source": redact(self.url),
            "layer": s.layer,
            "style": s.style,
            "format": s.format,
            "crs": s.crs,
        }


@dataclass(frozen=True, slots=True)
class ArcGisProvider:
    url: str
    spec: ArcGisLayer
    image_server: bool

    def plan(self, area: Area) -> Plan:
        info = parse_crs(self.spec.crs)
        epsg = info.crs.to_epsg()
        if epsg is None:
            raise ConnectorError(f"ArcGIS needs an EPSG code, not {self.spec.crs!r}")
        res = area.gsd_m / info.ground_m(1.0, area.mid_lat)
        transform, width, height = _snapped_grid(info, area, res)
        op = "exportImage" if self.image_server else "export"
        pieces = []
        for col, row, w, h, box in _map_pieces(transform, width, height, self.spec.max_piece_px):
            params: dict[str, str | int | float] = {
                "bbox": ",".join(repr(v) for v in box),
                "bboxSR": epsg,
                "imageSR": epsg,
                "size": f"{w},{h}",
                "format": self.spec.format,
                "transparent": "true",
                "f": "image",
            }
            if self.spec.layers and not self.image_server:
                params["layers"] = self.spec.layers
            pieces.append(Piece(f"{self.url.rstrip('/')}/{op}", params, col, row, w, h))
        return Plan(Grid(info, transform, width, height), pieces, f"{area.gsd_m:g} m")

    def identity(self) -> dict[str, str]:
        kind = "ImageServer" if self.image_server else "MapServer"
        return {
            "protocol": f"ArcGIS REST {kind}",
            "source": redact(self.url),
            "layer": self.spec.layers or "",
            "format": self.spec.format,
            "crs": self.spec.crs,
        }


TileUrl = Callable[[TileMatrix, int, int], tuple[str, dict[str, str]]]


def pick_matrix(
    tms: TileMatrixSet, area: Area, matrices: tuple[TileMatrix, ...] | None = None
) -> TileMatrix:
    """The coarsest matrix whose ground pixel is not coarser than ``area.gsd_m``, or the
    finest when all are coarser."""
    info = tms.crs
    sized = sorted(
        ((info.ground_m(tms.pixel_size(m), area.mid_lat), m) for m in matrices or tms.matrices),
        key=lambda t: t[0],
    )
    fine_enough = [m for g, m in sized if g <= area.gsd_m * (1 + 1e-9)]
    return fine_enough[-1] if fine_enough else sized[0][1]


@dataclass(frozen=True, slots=True)
class TileProvider:
    """A tile pyramid (WMTS or XYZ)."""

    tms: TileMatrixSet
    tile_url: TileUrl
    ident: dict[str, str]
    #: Matrices that may be used (XYZ's zoom range); None for all.
    usable: tuple[TileMatrix, ...] | None = None

    def plan(self, area: Area) -> Plan:
        m = pick_matrix(self.tms, area, self.usable)
        info = self.tms.crs
        px = self.tms.pixel_size(m)
        x0, y0, x1, y1 = transform_bounds(
            "EPSG:4326", info.crs, area.west, area.south, area.east, area.north, densify_pts=21
        )
        tlx, tly = m.top_left
        # The grid: whole pixels of the matrix around the area, clipped to the matrix.
        c0 = max(math.floor((x0 - tlx) / px), 0)
        c1 = min(math.ceil((x1 - tlx) / px), m.matrix_width * m.tile_width)
        r0 = max(math.floor((tly - y1) / px), 0)
        r1 = min(math.ceil((tly - y0) / px), m.matrix_height * m.tile_height)
        if c1 <= c0 or r1 <= r0:
            raise ConnectorError("the area lies outside the service's tile matrix")
        _check_size(c1 - c0, r1 - r0, m.identifier)
        grid = Grid(info, Affine(px, 0, tlx + c0 * px, 0, -px, tly - r0 * px), c1 - c0, r1 - r0)
        pieces = []
        for trow in range(r0 // m.tile_height, (r1 - 1) // m.tile_height + 1):
            for tcol in range(c0 // m.tile_width, (c1 - 1) // m.tile_width + 1):
                url, params = self.tile_url(m, trow, tcol)
                pieces.append(
                    Piece(
                        url,
                        params,
                        tcol * m.tile_width - c0,
                        trow * m.tile_height - r0,
                        m.tile_width,
                        m.tile_height,
                    )
                )
        return Plan(grid, pieces, f"{m.identifier} ({info.ground_m(px, area.mid_lat):.3g} m)")

    def identity(self) -> dict[str, str]:
        return self.ident


def _wmts_provider(client: ServiceClient, spec: WmtsLayer) -> TileProvider:
    caps = wmts_capabilities(client)
    layer = next((lyr for lyr in caps.layers if lyr.identifier == spec.layer), None)
    if layer is None:
        raise ConnectorError(f"the WMTS has no layer {spec.layer!r}")
    if spec.tile_matrix_set not in layer.tile_matrix_sets:
        raise ConnectorError(
            f"layer {spec.layer!r} has no tile matrix set {spec.tile_matrix_set!r}"
        )
    if (tms := caps.tile_matrix_sets.get(spec.tile_matrix_set)) is None:
        raise ConnectorError(
            f"tile matrix set {spec.tile_matrix_set!r} is missing or its CRS is not supported"
        )
    style = spec.style or layer.default_style
    base = str(client.connection.url)
    if (template := layer.templates.get(spec.format)) is not None:
        template = urljoin(base, template)

        def rest(m: TileMatrix, row: int, col: int) -> tuple[str, dict[str, str]]:
            url = (
                template.replace("{TileMatrixSet}", tms.identifier)
                .replace("{TileMatrix}", m.identifier)
                .replace("{TileRow}", str(row))
                .replace("{TileCol}", str(col))
                .replace("{Style}", style)
            )
            return url, {}

        tile_url: TileUrl = rest
    elif caps.kvp_url is not None or not layer.templates:
        kvp = urljoin(base, caps.kvp_url) if caps.kvp_url else base.split("?", maxsplit=1)[0]

        def get_tile(m: TileMatrix, row: int, col: int) -> tuple[str, dict[str, str]]:
            return kvp, {
                "SERVICE": "WMTS",
                "REQUEST": "GetTile",
                "VERSION": "1.0.0",
                "LAYER": spec.layer,
                "STYLE": style,
                "FORMAT": spec.format,
                "TILEMATRIXSET": tms.identifier,
                "TILEMATRIX": m.identifier,
                "TILEROW": str(row),
                "TILECOL": str(col),
            }

        tile_url = get_tile
    else:
        raise ConnectorError(f"layer {spec.layer!r} has no tiles in format {spec.format!r}")
    ident = {
        "protocol": "WMTS 1.0.0",
        "source": redact(base),
        "layer": spec.layer,
        "style": style,
        "format": spec.format,
        "crs": tms.crs_name,
        "tile_matrix_set": tms.identifier,
    }
    return TileProvider(tms, tile_url, ident)


def web_mercator_tms() -> TileMatrixSet:
    """The GoogleMapsCompatible tile matrix set: zooms 0 to 24 of 256-pixel tiles."""
    return TileMatrixSet(
        "GoogleMapsCompatible",
        "EPSG:3857",
        tuple(
            TileMatrix(
                str(z),
                _MERCATOR_Z0_SCALE / 2**z,
                (-_MERCATOR_HALF, _MERCATOR_HALF),
                256,
                256,
                2**z,
                2**z,
            )
            for z in range(25)
        ),
    )


def _xyz_provider(base: str, spec: XyzLayer) -> TileProvider:
    if spec.min_zoom > spec.max_zoom:
        raise ConnectorError("the lowest zoom is above the highest")
    tms = web_mercator_tms()

    def tile_url(m: TileMatrix, row: int, col: int) -> tuple[str, dict[str, str]]:
        z = int(m.identifier)
        path = (
            spec.template.replace("{z}", str(z))
            .replace("{x}", str(col))
            .replace("{-y}", str(2**z - 1 - row))
            .replace("{y}", str(row))
        )
        return urljoin(base, path), {}

    ident = {
        "protocol": "XYZ",
        "source": redact(base),
        "layer": redact(urljoin(base, spec.template)),
        # The template's query may select the content (a style) or hold a key: it names
        # the layer by hash, so the cache tells templates apart without storing a key.
        "template_sha256": hashlib.sha256(spec.template.encode()).hexdigest()[:16],
        "crs": "EPSG:3857",
    }
    return TileProvider(tms, tile_url, ident, tms.matrices[spec.min_zoom : spec.max_zoom + 1])


def open_provider(client: ServiceClient, layer: Layer) -> Provider:
    """The provider for ``layer`` on ``client``'s connection (WMTS reads its capabilities;
    ArcGIS reads its description to tell a MapServer from an ImageServer)."""
    url = str(client.connection.url)
    match layer:
        case WmsLayer():
            return WmsProvider(url.split("?", maxsplit=1)[0], layer)
        case WmtsLayer():
            return _wmts_provider(client, layer)
        case XyzLayer():
            return _xyz_provider(url, layer)
        case ArcGisLayer():
            info = arcgis_info(client)
            limit = min(v for v in (layer.max_piece_px, info.max_width, info.max_height) if v)
            spec = layer.model_copy(update={"max_piece_px": limit})
            return ArcGisProvider(url, spec, info.kind == "ImageServer")


# ---------------------------------------------------------------------- fetch


def _decode(r: httpx.Response, piece: Piece, client: ServiceClient) -> NDArray[np.uint8] | None:
    """The piece as (4, height, width) RGBA, or None for a tile the service does not have."""
    if r.status_code == 404:
        return None
    if (
        text := exception_text(r.content[:65536] if len(r.content) > 65536 else r.content)
    ) is not None:
        raise ConnectorError(f"{redact(piece.url)}: {client.scrub(text)}")
    try:
        with Image.open(io.BytesIO(r.content)) as img:
            if img.size != (piece.width, piece.height):
                raise ConnectorError(
                    f"{redact(piece.url)}: the service sent a {img.size[0]} x {img.size[1]} "
                    f"picture instead of {piece.width} x {piece.height}"
                )
            rgba = np.asarray(img.convert("RGBA"))
    except (OSError, Image.DecompressionBombError):
        raise ConnectorError(f"{redact(piece.url)}: the answer is not a picture") from None
    return np.ascontiguousarray(rgba.transpose(2, 0, 1))


def _fetch_one(client: ServiceClient, piece: Piece) -> NDArray[np.uint8] | None:
    return _decode(client.get(piece.url, piece.params), piece, client)


def _bounded(
    pool: ThreadPoolExecutor,
    fn: Callable[[Piece], NDArray[np.uint8] | None],
    pieces: list[Piece],
    depth: int,
) -> Iterator[tuple[Piece, NDArray[np.uint8] | None]]:
    """``fn`` of each piece, in order, with at most ``depth`` waiting at once."""
    waiting: deque[tuple[Piece, Future[NDArray[np.uint8] | None]]] = deque()
    it = iter(pieces)
    try:
        for p in it:
            waiting.append((p, pool.submit(fn, p)))
            if len(waiting) >= depth:
                q, f = waiting.popleft()
                yield q, f.result()
        while waiting:
            q, f = waiting.popleft()
            yield q, f.result()
    finally:
        for _, f in waiting:
            f.cancel()


def request_key(provider: Provider, plan: Plan, connection: Connection) -> str:
    """A hash naming the request: the source's identity, its add-ons (they may select the
    content, such as an instance ID) and the grid."""
    g = plan.grid
    doc = {
        "source": provider.identity(),
        "add_ons": sorted(connection.add_ons.items()),
        "crs": g.crs.crs.to_wkt(),
        "transform": list(g.transform)[:6],
        "size": [g.width, g.height],
    }
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:32]


def fetch_reference(
    source: ReferenceSource,
    area: Area,
    folder: Path,
    *,
    transport: httpx.BaseTransport | None = None,
) -> Reference:
    """The reference over ``area`` from ``source``, as a COG in ``folder`` (reused when an
    earlier fetch of the same request is there)."""
    with ServiceClient(source.connection, transport=transport) as client:
        provider = open_provider(client, source.layer)
        return fetch_with(client, provider, area, folder)


def fetch_with(client: ServiceClient, provider: Provider, area: Area, folder: Path) -> Reference:
    """:func:`fetch_reference` with an open client and provider."""
    plan = provider.plan(area)
    g = plan.grid
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"ref-{request_key(provider, plan, client.connection)}.tif"
    if out.exists():
        with rasterio.open(out) as ds:
            missing = int(ds.tags().get("GEOREG_MISSING_PIECES", "0"))
        return Reference(
            out, True, g, plan.level, len(plan.pieces), missing, client.quota_remaining
        )
    tmp = folder / f".{out.stem}.{uuid.uuid4().hex}.part.tif"
    cog = folder / f".{out.stem}.{uuid.uuid4().hex}.cog.tif"
    try:
        missing = _mosaic(client, plan, tmp)
        tags = provider.identity() | {
            "level": plan.level,
            "gsd_m": f"{area.gsd_m:g}",
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "request_polygon": area.polygon_wkt(),
            "missing_pieces": str(missing),
        }
        with rasterio.open(tmp, "r+") as ds:
            ds.update_tags(**{f"GEOREG_{k.upper()}": v for k, v in tags.items()})
        rasterio.shutil.copy(
            tmp,
            cog,
            driver="COG",
            # ZSTD level 1: lossless, and the copy takes 1.35 s against DEFLATE's 2.43 s on
            # a 7400-pixel square (connectors.xyz_fetch), for a slightly smaller file.
            compress="ZSTD",
            level=1,
            predictor=2,
            blocksize=512,
            bigtiff="IF_SAFER",
            overview_resampling="average",
            num_threads="ALL_CPUS",
        )
        os.replace(cog, out)
    finally:
        tmp.unlink(missing_ok=True)
        cog.unlink(missing_ok=True)
    return Reference(out, False, g, plan.level, len(plan.pieces), missing, client.quota_remaining)


def _mosaic(client: ServiceClient, plan: Plan, path: Path) -> int:
    """Fetch every piece into an uncompressed tiled RGBA GeoTIFF at ``path`` (a piece is
    written as soon as it arrives); returns the number of pieces the service lacked."""
    g = plan.grid
    profile = {
        "driver": "GTiff",
        "width": g.width,
        "height": g.height,
        "count": 4,
        "dtype": "uint8",
        "crs": g.crs.crs,
        "transform": g.transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "bigtiff": "IF_SAFER",
        "sparse_ok": True,
        "photometric": "RGB",
        "alpha": "YES",
    }
    missing = 0
    workers = client.connection.concurrency
    with (
        rasterio.open(path, "w", **profile) as ds,
        ThreadPoolExecutor(workers, thread_name_prefix="reference") as pool,
    ):
        ds.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)
        fetched = _bounded(
            pool, lambda p: _fetch_one(client, p), plan.pieces, workers * _QUEUE_PER_WORKER
        )
        for piece, rgba in fetched:
            if rgba is None:
                missing += 1
                continue
            c0, r0 = max(piece.col, 0), max(piece.row, 0)
            c1 = min(piece.col + piece.width, g.width)
            r1 = min(piece.row + piece.height, g.height)
            if c1 > c0 and r1 > r0:
                part = rgba[:, r0 - piece.row : r1 - piece.row, c0 - piece.col : c1 - piece.col]
                ds.write(part, window=Window(c0, r0, c1 - c0, r1 - r0))
    return missing
