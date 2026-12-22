"""The map's satellite basemap as a mission's orthophoto (Lior, 22 Dec 2026).

It is a public map with terms of its own, and is less accurate than a survey orthophoto. So
it is offered only behind the app's warning: when an administrator accepts it,
:data:`SATELLITE` is saved as an ordinary connection with its terms acknowledged, and from
then on it is used, listed and removed like any map service.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Final

from georeg.connectors.http import ConnectorError
from georeg.connectors.library import SavedConnection
from georeg.connectors.reference import (
    Area,
    AreaTooLargeError,
    Reference,
    ReferenceSource,
    XyzLayer,
)
from georeg.coordinator.web import BASEMAPS

#: The deepest level fetched, about 0.5 m on the ground at 32 degrees north. One level deeper
#: is four times the tiles, and a full satellite scene would pass the largest reference one
#: fetch writes, for a map whose position is good to metres.
MAX_ZOOM: Final = 18
#: How many levels up are tried where the deepest does not suit the area.
COARSER: Final = 2
#: Requests at once: fewer than for a site's own service.
CONCURRENCY: Final = 4

_BASE, _TILE = next(b["url"] for b in BASEMAPS if b["reference"]).split("/tile/")

SATELLITE: Final = SavedConnection.model_validate({
    "name": "Satellite map (Esri World Imagery)",
    "source": {
        "connection": {"url": f"{_BASE}/", "concurrency": CONCURRENCY},
        # blankTile=false: a 404 where there is no picture, not a grey placeholder that
        # would be matched as if it were ground.
        "layer": {"kind": "xyz", "template": f"tile/{_TILE}?blankTile=false",
                  "max_zoom": MAX_ZOOM},
    },
    "cache_allowed": False,  # nothing says copies may be kept: each goes with its job
})  # fmt: skip


#: Its connection's id, on every server.
SATELLITE_ID: Final = uuid.uuid5(uuid.NAMESPACE_URL, _BASE).hex


def fetch_satellite(
    fetch: Callable[[ReferenceSource, Area, Path], Reference],
    source: ReferenceSource,
    area: Area,
    folder: Path,
) -> Reference:
    """``fetch`` from the map's deepest level that suits ``area``: up to :data:`COARSER`
    levels up where that one is too large to fetch, or lacks most of the area (the map is
    less deep away from towns). The fullest one when all lack most of it."""
    layer = source.layer
    if not isinstance(layer, XyzLayer):  # changed through the API: as any service
        return fetch(source, area, folder)
    best: Reference | None = None
    too_large: AreaTooLargeError | None = None
    for up in range(COARSER + 1):
        level = layer.model_copy(update={"max_zoom": max(layer.max_zoom - up, layer.min_zoom)})
        try:
            ref = fetch(source.model_copy(update={"layer": level}), area, folder)
        except AreaTooLargeError as e:
            too_large = e
            continue
        if best is not None and _lacking(best) <= _lacking(ref):
            continue
        if best is not None and best.path != ref.path:
            best.path.unlink(missing_ok=True)
        best = ref
        if _lacking(best) <= 0.5:
            break
    if best is None:
        raise too_large or ConnectorError("the map has no level for this area")
    return best


def _lacking(ref: Reference) -> float:
    return ref.missing / max(ref.pieces, 1)
