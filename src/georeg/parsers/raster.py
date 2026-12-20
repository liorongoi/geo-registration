"""Opening a raster that came from outside: an image, orthophoto, DEM or a service's answer."""

from __future__ import annotations

from pathlib import Path

import rasterio
from rasterio.errors import RasterioIOError
from rasterio.io import DatasetReader


def open_raster(path: str | Path, mode: str = "r", **options: str) -> DatasetReader:
    """``rasterio.open``, but a file GDAL cannot open raises RasterioIOError even when
    GDAL's message about it is not UTF-8 (rasterio then raises UnicodeDecodeError; found by
    fuzzing). ``options`` are GDAL open options."""
    try:
        return rasterio.open(path, mode, **options)
    except UnicodeDecodeError:
        raise RasterioIOError(f"{Path(path).name}: GDAL cannot open it") from None
