"""Small views of an image and of the orthophoto around a point, for placing and checking
ground control points by hand (SRS FR-REV-002, FR-REV-003).

A chip is a PNG of ``size`` x ``size`` screen pixels centred on the point, each screen
pixel ``zoom`` file pixels (under 1 magnifies), stretched between the chip's 2nd and 98th
percentiles. Only the window is read, decimated by GDAL, never the whole file.

* A raw image's chip is centred on (line, sample) and drawn from its first band, the one
  the operator measures on; ``origin`` says which file pixel each screen pixel is, so a
  click becomes (line, sample) with no further call.
* An orthophoto's chip is centred on (lon, lat), in colour when it has three bands or
  more; ``corners`` are its four outer corners in WGS 84, clockwise from the top left, and
  a click becomes (lon, lat) by interpolating them: over a few hundred metres a map
  projection is affine to well under a centimetre.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import rasterio.warp
from PIL import Image
from rasterio.windows import Window

from georeg.parsers.rpc import open_image, read_rpc

#: Chip sizes, screen pixels, and zooms, file pixels per screen pixel, a request may ask.
MIN_SIZE: Final = 64
MAX_SIZE: Final = 768
MIN_ZOOM: Final = 0.125
MAX_ZOOM: Final = 16.0


@dataclass(frozen=True, slots=True)
class Chip:
    png: bytes
    #: Raw image: the file (line, sample) of the chip's top-left corner, and the file
    #: pixels per screen pixel (``zoom``): screen (x, y) is (line0 + y*zoom, sample0 + x*zoom).
    origin: tuple[float, float, float] | None = None
    #: Orthophoto: the chip's outer corners, (lon, lat), clockwise from the top left.
    corners: tuple[tuple[float, float], ...] | None = None


def _png(bands: np.ndarray, valid: np.ndarray) -> bytes:
    """``bands`` (k, h, w), k 1 or 3, stretched to 8 bits on the valid pixels."""
    out = np.zeros(bands.shape, dtype=np.uint8)
    for k, band in enumerate(bands.astype(np.float64)):
        good = band[valid]
        if good.size:
            lo, hi = np.percentile(good, (2, 98))
            span = hi - lo if hi > lo else 1.0
            out[k] = np.clip((band - lo) * (255 / span), 0, 255).astype(np.uint8)
    out[:, ~valid] = 0
    image = Image.fromarray(out[0] if len(out) == 1 else np.moveaxis(out, 0, -1))
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def _read(src: rasterio.DatasetReader, bands: list[int], row: float, col: float, *,
          size: int, zoom: float) -> tuple[np.ndarray, np.ndarray, Window]:  # fmt: skip
    """The window ``size*zoom`` file pixels wide centred on (row, col), read to size x size,
    and which pixels hold data."""
    span = size * zoom
    window = Window(col - span / 2, row - span / 2, span, span)
    data = src.read(bands, window=window, out_shape=(len(bands), size, size), boundless=True,
                    fill_value=0, resampling=rasterio.enums.Resampling.average)  # fmt: skip
    mask = src.read_masks(bands[0], window=window, out_shape=(size, size), boundless=True)
    return data, mask > 0, window


def image_chip(path: Path, line: float, sample: float, size: int, zoom: float) -> Chip:
    """The raw image around (line, sample), from its first band."""
    with open_image(path) as src:
        data, valid, window = _read(src, [1], line, sample, size=size, zoom=zoom)
    return Chip(_png(data, valid), origin=(window.row_off, window.col_off, zoom))


def ortho_chip(path: Path, lon: float, lat: float, size: int, zoom: float) -> Chip:
    """The orthophoto around (lon, lat). ValueError when it has no CRS."""
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{path.name} has no coordinate system")
        [x], [y] = rasterio.warp.transform("EPSG:4326", src.crs, [lon], [lat])
        col, row = ~src.transform @ (x, y)
        bands = [1, 2, 3] if src.count >= 3 else [1]
        data, valid, window = _read(src, bands, row, col, size=size, zoom=zoom)
        t = src.window_transform(window)
        span = size * zoom
        xs, ys = zip(*(t @ c for c in ((0, 0), (span, 0), (span, span), (0, span))), strict=True)
        lons, lats = rasterio.warp.transform(src.crs, "EPSG:4326", list(xs), list(ys))
    return Chip(_png(data, valid), corners=tuple(zip(lons, lats, strict=True)))


def locate(path: Path, lon: float, lat: float) -> tuple[float, float]:
    """Where the image's RPC puts (lon, lat) at the scene's mean height: (line, sample), a
    starting point for the operator to refine. ValueError without a usable RPC."""
    with open_image(path) as src:
        model = read_rpc(path, src)
    line, sample = model.ground_to_image(lon, lat, model.height_off)
    if not (np.isfinite(line) and np.isfinite(sample)):
        raise ValueError(f"{path.name}: the RPC does not reach that point")
    return float(line), float(sample)
