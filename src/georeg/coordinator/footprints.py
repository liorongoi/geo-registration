"""Where a file lies on the ground, for the map (SRS FR-ING-005, FR-AOI-014): a raw image's
outline through its RPC, or a georeferenced file's (orthophoto, DEM tile) bounds.

An outline is four corners in WGS 84 (longitude, latitude), clockwise from the first
pixel's corner. A raw image's corners are projected at its RPC's height offset, the
scene's mean height: a coarse outline, as the supplier's metadata gives, not a measurement.
Only the file's header is read, never its pixels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import rasterio.warp
from rasterio._err import CPLE_BaseError
from rasterio.errors import RasterioError

from georeg.geometry.rpc import corners_to_ground
from georeg.parsers.rpc import open_image, read_rpc

#: Footprints one request may ask for.
MAX_FOOTPRINTS: Final = 200

Ring = list[tuple[float, float]]


def footprint(path: Path) -> Ring:
    """The outline of ``path`` in WGS 84. ValueError when it has neither a CRS nor a usable
    RPC; rasterio's errors when it cannot be read."""
    with open_image(path) as src:
        if src.crs is not None and not src.transform.is_identity:
            w, s, e, n = rasterio.warp.transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            if e < w:  # across the antimeridian: east past 180, so the ring stays whole
                e += 360.0
            return [(w, n), (e, n), (e, s), (w, s)]
        model, size = read_rpc(path, src), (src.height, src.width)
    lon, lat = corners_to_ground(model, size, [model.height_off], edges=True)
    # corners_to_ground: top-left, top-right, bottom-left, bottom-right, centre.
    return [(float(lon[i]), float(lat[i])) for i in (0, 1, 3, 2)]


def footprints(paths: dict[str, Path]) -> dict[str, Ring | str]:
    """Each stored path's outline, or why it has none (a message naming no folder)."""
    out: dict[str, Ring | str] = {}
    for stored, path in paths.items():
        try:
            out[stored] = footprint(path)
        except ValueError as exc:  # no CRS and no usable RPC, or corners off the ground
            out[stored] = str(exc).replace(str(path.parent), "").lstrip("/\\")
        except (RasterioError, CPLE_BaseError, OSError):  # messages carry this machine's
            out[stored] = "cannot be read"  # folders; GDAL's own (a CRS with no way to WGS 84)
    return out
