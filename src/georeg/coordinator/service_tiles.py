"""Saved map services on the web app's map (SRS FR-CON-001, FR-AOI-001): the background an
area of interest is drawn on.

The browser never reaches a service itself: its user names, passwords and add-ons stay on
the coordinator, and the page's policy allows only this server. It asks the coordinator for
ordinary Web Mercator tiles, each fetched from the service in its own grid and projection
(:func:`draw`), for a connection whose terms an administrator acknowledged.

A slow service must not hold up the API, so tiles are fetched on threads of their own.
"""

from __future__ import annotations

import asyncio
import functools
import io
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Annotated, Final

import numpy as np
from fastapi import FastAPI, HTTPException, Path, Response, status
from numpy.typing import NDArray
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds

from georeg.connectors.http import Connection, ConnectorError, ServiceClient
from georeg.connectors.inside import Networks, transport
from georeg.connectors.ogc import parse_crs
from georeg.connectors.reference import Area, Plan, Provider, fetch_piece, open_provider
from georeg.coordinator.connections import ConnectionId
from georeg.coordinator.references import OrthoRefusedError, References
from georeg.coordinator.review import EMPTY_TILE, MAX_ZOOM, TILE, tile_bounds

#: The most of a service's tiles one map tile is made from: a service with no coarse level
#: shows nothing when zoomed far out, rather than have hundreds fetched.
MAX_PIECES: Final = 25
#: The most pixels a map tile's source may hold (the service's tiles may be large).
MAX_SOURCE_PX: Final = 4096 * 4096
#: Tiles are fetched in lanes, a service always in the same one, so that one that hangs does
#: not hold up the others; and the tiles a lane fetches at once, over every user.
LANES: Final = 16
WORKERS: Final = 4
#: A map waits no longer than this for a service's answer, whatever the connection allows a
#: job, and starts no further request for a tile after it.
TIMEOUT_S: Final = 20.0
#: Services kept open (a WMTS's capabilities are read when it is opened), and how long.
MAX_OPEN: Final = 16
OPEN_S: Final = 3600.0
#: After a service fails to open, or fails this many tiles in a row, how long until it is
#: asked again.
RETRY_S: Final = 30.0
MAX_FAILED: Final = 3

_MERCATOR: Final = parse_crs("EPSG:3857")
_log = logging.getLogger(__name__)


def _plan(provider: Provider, z: int, x: int, y: int) -> Plan | None:
    """The service's pieces under the map tile; None where the service has none, or no
    level coarse enough."""
    w, s, e, n = tile_bounds(z, x, y)
    inset = (e - w) * 1e-6  # so that a tile on the service's own grid touches no neighbour
    west, south, east, north = transform_bounds(
        "EPSG:3857", "EPSG:4326", w + inset, s + inset, e - inset, n - inset
    )
    # A little over the tile's pixel, so rounding never asks for the next finer level.
    px = _MERCATOR.ground_m((e - w) / TILE, (south + north) / 2) * 1.001
    try:
        plan = provider.plan(Area(west, south, east, north, px))
    except ConnectorError:
        return None
    g = plan.grid
    fits = len(plan.pieces) <= MAX_PIECES and g.width * g.height <= MAX_SOURCE_PX
    return plan if fits else None


def draw(client: ServiceClient, provider: Provider, z: int, x: int, y: int) -> bytes | None:
    """The Web Mercator tile as PNG, or None where the service has nothing.
    :class:`ConnectorError` when the service fails."""
    if (plan := _plan(provider, z, x, y)) is None:
        return None
    g = plan.grid
    source: NDArray[np.uint8] = np.zeros((4, g.height, g.width), np.uint8)
    late = time.monotonic() + TIMEOUT_S
    for piece in plan.pieces:
        if time.monotonic() > late:
            raise ConnectorError("the service is too slow for the map")
        if (rgba := fetch_piece(client, piece)) is None:
            continue
        c0, r0 = max(piece.col, 0), max(piece.row, 0)
        c1 = min(piece.col + piece.width, g.width)
        r1 = min(piece.row + piece.height, g.height)
        source[:, r0:r1, c0:c1] = rgba[
            :, r0 - piece.row : r1 - piece.row, c0 - piece.col : c1 - piece.col
        ]
    if not source[3].any():
        return None
    w, _, e, n = tile_bounds(z, x, y)
    px = (e - w) / TILE
    out: NDArray[np.uint8] = np.zeros((4, TILE, TILE), np.uint8)
    reproject(source, out, src_transform=g.transform, src_crs=g.crs.crs,
              dst_transform=from_origin(w, n, px, px), dst_crs=_MERCATOR.crs,
              src_alpha=4, dst_alpha=4, resampling=Resampling.bilinear)  # fmt: skip
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(out.transpose(1, 2, 0)), "RGBA").save(
        buf, "PNG", compress_level=1)  # fmt: skip
    return buf.getvalue()


@dataclass(slots=True)
class _Service:
    """An open service: the connection it was opened from, and its provider or why it
    did not open."""

    connection: Connection
    lock: threading.Lock = field(default_factory=threading.Lock)
    ready: tuple[ServiceClient, Provider] | None = None
    error: str = ""
    until: float = 0.0
    failed: int = 0  # tiles in a row


class ServiceTiles:
    """Map tiles from the saved connections of ``refs``, on the ``site`` networks only when
    given (restricted mode)."""

    def __init__(self, refs: References, site: Networks | None = None, *,
                 clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        self._refs, self._site, self._clock = refs, site, clock
        self._lock = threading.Lock()
        self._open: OrderedDict[tuple[str, float], _Service] = OrderedDict()

    def tile(self, cid: str, z: int, x: int, y: int) -> tuple[bytes | None, bool]:
        """The tile (None: nothing there), and whether the connection's terms let a browser
        keep it. :class:`OrthoRefusedError` when the connection may not be used,
        :class:`ConnectorError` when the service fails."""
        saved, changed_at = self._refs.usable(cid)  # each time: it may be changed or removed
        key = (cid, changed_at)
        with self._lock:
            service = self._open.pop(key, None) or _Service(saved.source.connection)
            self._open[key] = service
            while len(self._open) > MAX_OPEN:
                self._open.popitem(last=False)
        with service.lock:  # one thread opens it, the others wait for that
            if self._clock() >= service.until:
                self._start(service, saved.source.connection, functools.partial(
                    open_provider, layer=saved.source.layer))  # fmt: skip
            if service.ready is None:
                raise ConnectorError(service.error)
            client, provider = service.ready
        try:
            png = draw(client, provider, z, x, y)
        except ConnectorError as e:
            with service.lock:
                service.failed += 1
                if service.failed >= MAX_FAILED:
                    service.ready, service.error, service.failed = None, str(e), 0
                    service.until = self._clock() + RETRY_S
            raise
        service.failed = 0
        return png, saved.cache_allowed

    def _start(self, service: _Service, conn: Connection,
               provider: Callable[[ServiceClient], Provider]) -> None:  # fmt: skip
        quick = conn.model_copy(update={"timeout_s": min(conn.timeout_s, TIMEOUT_S)})
        client = ServiceClient(quick, retries=0, transport=transport(quick, self._site))
        try:
            service.ready, service.error = (client, provider(client)), ""
            service.until = self._clock() + OPEN_S
        except ConnectorError as e:
            client.close()
            service.ready, service.error = None, str(e)
            service.until = self._clock() + RETRY_S


def mount_service_tiles(app: FastAPI, tiles: ServiceTiles) -> None:
    """Add the tile route to ``app``, for every signed-in user."""
    lanes = [
        ThreadPoolExecutor(WORKERS, thread_name_prefix=f"service-tiles-{i}") for i in range(LANES)
    ]  # threads are made as tiles need them

    @app.get("/connections/{cid}/tiles/{z}/{x}/{y}.png")
    async def service_tile(
        cid: ConnectionId,
        z: Annotated[int, Path(ge=0, le=MAX_ZOOM)],
        x: Annotated[int, Path(ge=0)],
        y: Annotated[int, Path(ge=0)],
    ) -> Response:
        if max(x, y) >= 1 << z:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"no tile {z}/{x}/{y}")
        run = asyncio.get_running_loop().run_in_executor
        try:
            png, keep = await run(lanes[int(cid, 16) % LANES], tiles.tile, cid, z, x, y)
        except OrthoRefusedError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from None
        except ConnectorError as e:
            # Its words name the service's address, which only administrators see: they get
            # them from the connection test.
            _log.info("map service %s: %s", cid, e)
            raise HTTPException(status.HTTP_502_BAD_GATEWAY,
                                "the map service did not give this tile") from None  # fmt: skip
        # The app's tile URLs name the connection's last change (?v=), so a changed service
        # is not shown from what a browser kept.
        cache = "private, max-age=3600" if keep else "no-store"
        return Response(png or EMPTY_TILE, media_type="image/png",
                        headers={"cache-control": cache})  # fmt: skip
