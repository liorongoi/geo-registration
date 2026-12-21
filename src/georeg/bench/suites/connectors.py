"""Connector benchmarks: fetching a reference from a tile service into a COG, and drawing
a map tile from one.

The service is an in-process fake with PNG tiles encoded once, so the figure measures
this side of the network: requests, PNG decoding, writing the mosaic and the COG copy,
not a server or a link.
"""

from __future__ import annotations

import io
import shutil
import tempfile
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from georeg.bench.registry import BenchContext, Workload, register
from georeg.connectors.http import Connection, ServiceClient
from georeg.connectors.reference import (
    Area,
    ReferenceSource,
    XyzLayer,
    fetch_reference,
    open_provider,
)
from georeg.coordinator.service_tiles import draw

_SEED = 20261214


def _tiles(n: int) -> list[bytes]:
    """``n`` distinct 256-pixel RGB PNG tiles that compress like imagery."""
    rng = np.random.default_rng(_SEED)
    yy, xx = np.mgrid[0:256, 0:256]
    out = []
    for i in range(n):
        base = (yy + xx + 17 * i) % 256
        rgb = np.stack([base, (base + 40) % 256, (base + 80) % 256], axis=-1)
        rgb = (rgb + rng.integers(0, 24, rgb.shape)).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb, "RGB").save(buf, "PNG", compress_level=6)
        out.append(buf.getvalue())
    return out


@register(
    "connectors.xyz_fetch",
    "Fetch an area from an XYZ tile service (in-process) into a reference COG.",
)
def xyz_fetch(ctx: BenchContext) -> Workload:
    # About 0.5 m tiles at zoom 18: 0.01 degrees is ~7 x 9 tiles, 0.04 degrees ~30 x 35.
    span = 0.01 if ctx.quick else 0.04
    area = Area(34.78, 32.07, 34.78 + span, 32.07 + span, gsd_m=1.0)
    pngs = _tiles(16)

    def handler(req: httpx.Request) -> httpx.Response:
        x, y = (int(v) for v in req.url.path.removesuffix(".png").split("/")[-2:])
        return httpx.Response(200, content=pngs[(x + 3 * y) % len(pngs)])

    source = ReferenceSource(connection=Connection.model_validate({"url": "https://tiles.bench/"}),
                             layer=XyzLayer(template="{z}/{x}/{y}.png"))  # fmt: skip
    transport = httpx.MockTransport(handler)
    tmp = Path(tempfile.mkdtemp(prefix="georeg-bench-"))
    probe = fetch_reference(source, area, tmp / "probe", transport=transport)
    runs = iter(range(1_000_000))

    def run() -> object:
        # A fresh folder each time, so the cache never answers; removed after, so that
        # many runs do not fill the disk.
        folder = tmp / f"run{next(runs)}"
        ref = fetch_reference(source, area, folder, transport=transport)
        shutil.rmtree(folder)
        return ref

    return Workload(
        run,
        items=probe.pieces,
        unit="tiles",
        close=lambda: shutil.rmtree(tmp, ignore_errors=True),
        params={"pieces": probe.pieces, "size": [probe.grid.width, probe.grid.height]},
    )


@register(
    "connectors.map_tile",
    "Draw the map's tiles from an XYZ tile service (in-process), as the web app asks.",
)
def map_tile(ctx: BenchContext) -> Workload:
    pngs = _tiles(16)

    def handler(req: httpx.Request) -> httpx.Response:
        x, y = (int(v) for v in req.url.path.removesuffix(".png").split("/")[-2:])
        return httpx.Response(200, content=pngs[(x + 3 * y) % len(pngs)])

    client = ServiceClient(Connection.model_validate({"url": "https://tiles.bench/"}),
                           transport=httpx.MockTransport(handler))  # fmt: skip
    provider = open_provider(client, XyzLayer(template="{z}/{x}/{y}.png"))
    side = 2 if ctx.quick else 6

    def run() -> object:
        return [draw(client, provider, 14, 9774 + i % side, 6640 + i // side)
                for i in range(side * side)]  # fmt: skip

    return Workload(run, items=side * side, unit="tiles", close=client.close,
                    params={"tiles": side * side})  # fmt: skip
