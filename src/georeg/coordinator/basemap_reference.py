"""The map's satellite basemap as a mission's orthophoto (Lior, 22 Dec 2026).

It is a public map with terms of its own, and is less accurate than a survey orthophoto. So
it is offered only behind the app's warning: when an administrator accepts it,
:data:`SATELLITE` is saved as an ordinary connection with its terms acknowledged, and from
then on it is used, listed and removed like any map service.
"""

from __future__ import annotations

from typing import Any, Final

from georeg.connectors.library import SavedConnection
from georeg.coordinator.web import BASEMAPS

#: The deepest level fetched, about 0.5 m on the ground at 32 degrees north. One level deeper
#: is four times the tiles, and a full satellite scene would pass the largest reference one
#: fetch writes, for a map whose position is good to metres.
MAX_ZOOM: Final = 18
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


def basemap_of(body: dict[str, Any]) -> bool:
    """Whether a saved connection's JSON is the satellite basemap's."""
    return bool(
        body["source"]["layer"]["kind"] == "xyz"
        and body["source"]["connection"]["url"] == str(SATELLITE.source.connection.url)
    )
