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
from rasterio.enums import MaskFlags
from rasterio.windows import Window

from georeg.geometry.ortho import WGS84
from georeg.parsers.raster import open_raster
from georeg.parsers.rpc import open_image, read_rpc

#: Chip sizes, screen pixels, and zooms, file pixels per screen pixel, a request may ask.
MIN_SIZE: Final = 64
MAX_SIZE: Final = 768
MIN_ZOOM: Final = 0.125
MAX_ZOOM: Final = 16.0


@dataclass(frozen=True, slots=True)
class Chip:
    png: bytes
    #: Raw image: the (line, sample) of the chip's top-left corner, counted as an RPC counts
    #: them (0 at the first pixel's centre), and the file pixels per screen pixel
    #: (``zoom``): screen (x, y) is (line0 + y*zoom, sample0 + x*zoom).
    origin: tuple[float, float, float] | None = None
    #: Orthophoto: the chip's outer corners, (lon, lat), clockwise from the top left.
    corners: tuple[tuple[float, float], ...] | None = None


def to_8bit(band: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """``band`` stretched to 8 bits between ``lo`` and ``hi``; through a lookup table for
    8- and 16-bit data, the usual case and 5x faster; NaN becomes 0."""
    scale = 255 / (hi - lo) if hi > lo else 255.0
    if band.dtype in (np.uint8, np.uint16):
        levels = np.arange(np.iinfo(band.dtype).max + 1, dtype=np.float32)
        lut = np.clip((levels - lo) * scale, 0, 255).astype(np.uint8)
        out: np.ndarray = lut[band]
        return out
    with np.errstate(invalid="ignore"):
        scaled = np.clip((band.astype(np.float32) - lo) * scale, 0, 255)
    done: np.ndarray = np.nan_to_num(scaled).astype(np.uint8)
    return done


def percentiles(band: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """The valid pixels' 2nd and 98th percentiles (0, 0 when none); from a histogram for
    8- and 16-bit data."""
    if band.dtype in (np.uint8, np.uint16):
        counts = np.cumsum(np.bincount(band[valid].ravel(), minlength=2))
        if not counts[-1]:
            return 0.0, 0.0
        lo, hi = np.searchsorted(counts, (0.02 * counts[-1], 0.98 * counts[-1]))
        return float(lo), float(hi)
    good = band[valid & np.isfinite(band)]
    if not good.size:
        return 0.0, 0.0
    lo, hi = np.percentile(good, (2, 98))
    return float(lo), float(hi)


def png(bands: np.ndarray, alpha: np.ndarray | None = None) -> bytes:
    """8-bit ``bands`` (k, h, w), k 1 or 3, as a PNG; with ``alpha`` (h, w), RGBA."""
    if alpha is not None:
        rgb = np.repeat(bands, 3, axis=0) if len(bands) == 1 else bands
        image = Image.fromarray(np.moveaxis(np.concatenate([rgb, alpha[None]]), 0, -1), "RGBA")
    else:
        image = Image.fromarray(bands[0] if len(bands) == 1 else np.moveaxis(bands, 0, -1))
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=False, compress_level=1)
    return buf.getvalue()


def _png(bands: np.ndarray, valid: np.ndarray) -> bytes:
    """``bands`` (k, h, w), k 1 or 3, stretched to 8 bits on the valid pixels."""
    out = np.stack([to_8bit(band, *percentiles(band, valid)) for band in bands])
    out[:, ~valid] = 0
    return png(out)


def _read(src: rasterio.DatasetReader, bands: list[int], row: float, col: float, *,
          size: int, zoom: float) -> tuple[np.ndarray, np.ndarray, Window]:  # fmt: skip
    """The window ``size*zoom`` file pixels wide centred on (row, col), pixel-edge
    coordinates, read to size x size, and which pixels hold data."""
    span = size * zoom
    window = Window(col - span / 2, row - span / 2, span, span)
    # GDAL reads past the raster's edge through a VRT, ten times slower: only when needed.
    outside = not (window.col_off >= 0 and window.row_off >= 0
                   and window.col_off + span <= src.width
                   and window.row_off + span <= src.height)  # fmt: skip
    data = src.read(bands, window=window, out_shape=(len(bands), size, size), boundless=outside,
                    fill_value=0, resampling=rasterio.enums.Resampling.average)  # fmt: skip
    if not outside and all(flag == [MaskFlags.all_valid] for flag in src.mask_flag_enums):
        return data, np.ones((size, size), dtype=bool), window
    mask = src.read_masks(bands[0], window=window, out_shape=(size, size), boundless=outside)
    return data, mask > 0, window


def image_chip(path: Path, line: float, sample: float, size: int, zoom: float) -> Chip:
    """The raw image around (line, sample), from its first band."""
    with open_image(path) as src:
        # An RPC counts 0 at the first pixel's centre, a window at its top-left edge.
        data, valid, window = _read(src, [1], line + 0.5, sample + 0.5, size=size, zoom=zoom)
    return Chip(_png(data, valid), origin=(window.row_off - 0.5, window.col_off - 0.5, zoom))


def ortho_chip(path: Path, lon: float, lat: float, size: int, zoom: float) -> Chip:
    """The orthophoto around (lon, lat). ValueError when it has no CRS."""
    with open_raster(path) as src:
        if src.crs is None:
            raise ValueError(f"{path.name} has no coordinate system")
        [x], [y] = rasterio.warp.transform(WGS84, src.crs, [lon], [lat])
        col, row = ~src.transform @ (x, y)
        bands = [1, 2, 3] if src.count >= 3 else [1]
        data, valid, window = _read(src, bands, row, col, size=size, zoom=zoom)
        t = src.window_transform(window)
        span = size * zoom
        xs, ys = zip(*(t @ c for c in ((0, 0), (span, 0), (span, span), (0, span))), strict=True)
        lons, lats = rasterio.warp.transform(src.crs, WGS84, list(xs), list(ys))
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
