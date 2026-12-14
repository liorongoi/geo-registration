"""Airbus OneAtlas as an image catalogue (SRS FR-SRC-001 to 003): its archive searched,
and the products the account's orders delivered offered for download.

Built from Airbus's public developer documentation, without a live account (Lior, 14 Dec
2026: build from the docs, test against made-up answers; a real answer from the site's
account is the first true test). What it relies on, each one named where it is used:

- Sign-in: an API key exchanged for a one-hour bearer token
  (:class:`~georeg.connectors.http.ApiKeyGrantAuth`, ``client_id`` IDP), sent to the
  connection's own origin and the ``signed_origins`` an administrator lists (the search,
  data and download hosts are different hosts).
- Search: ``POST <connection URL>/<search_path>`` (``api/v2/opensearch``) with
  ``itemsPerPage``, ``startPage``, ``geometry`` (GeoJSON) and ``acquisitionDate`` as a
  range ``[start,end]``; a GeoJSON FeatureCollection back, each feature's
  ``properties`` with ``id``, ``acquisitionDate``, ``cloudCover``, ``incidenceAngle``,
  ``constellation`` or ``platform`` and ``resolution``, and its quicklook under
  ``_links``. Cloud, angle and sensor are matched here, as for STAC.
- Held products: the contract's deliveries (``deliveries_url``, such as
  ``https://data.api.oneatlas.airbus.com/api/v1/contracts/<id>/deliveries``), a HAL page
  of ``items`` (``_links.next`` to the next), each naming its product (``productId``,
  ``id`` or ``properties.id``) and its file under ``_links.download.href``. A search item
  whose ID a delivery names may be downloaded; nothing is ever ordered.

The off-nadir limit is matched against the incidence angle, which OneAtlas gives instead:
at the ground it is a little larger than the off-nadir angle, so the limit is, if
anything, stricter than asked. Every field is read leniently (a missing one is unknown,
never an error), since the exact shapes are the documentation's, not checked against the
service.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from typing import Any, Final
from urllib.parse import urljoin

from georeg.connectors.http import ConnectorError, ServiceClient, redact
from georeg.connectors.reference import OneAtlasLayer
from georeg.connectors.stac import StacItem

#: The pseudo-collection every OneAtlas item belongs to (the routes name items by
#: collection and ID, as STAC does).
COLLECTION: Final = "oneatlas"
PAGE: Final = 100
#: The most pages of deliveries read.
MAX_DELIVERY_PAGES: Final = 50
#: The most search pages read (the search route scans at most MAX_SCANNED items).
MAX_PAGES: Final = 2000 // PAGE + 1

log = logging.getLogger(__name__)


def _polygon(req: Any) -> dict[str, Any]:
    """The search area as a GeoJSON geometry."""
    if req.intersects is not None:
        return dict(req.intersects)
    w, s, e, n = req.bbox
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def _links(d: Mapping[str, Any]) -> dict[str, Any]:
    """The HAL ``_links`` of ``d``, on the object or in its properties."""
    for holder in (d, d.get("properties") or {}):
        links = holder.get("_links") if isinstance(holder, Mapping) else None
        if isinstance(links, dict):
            return links
    return {}


def _href(links: Mapping[str, Any], *names: str) -> str | None:
    for name in names:
        link = links.get(name)
        if isinstance(link, list):
            link = link[0] if link else None
        if isinstance(link, dict) and isinstance(link.get("href"), str):
            return str(link["href"])
    return None


def to_item(feature: Mapping[str, Any], base: str) -> StacItem | None:
    """A search answer's feature as a STAC item (None when it names no ID)."""
    p = feature.get("properties") or {}
    if not isinstance(p, Mapping):
        return None
    ident = p.get("id") or feature.get("id")
    if not ident:
        return None
    props: dict[str, Any] = {"datetime": p.get("acquisitionDate")}
    named = (("eo:cloud_cover", "cloudCover"), ("view:incidence_angle", "incidenceAngle"),
             ("gsd", "resolution"))  # fmt: skip
    for ours, theirs in named:
        if isinstance(v := p.get(theirs), int | float) and not isinstance(v, bool):
            props[ours] = float(v)
    if sensor := p.get("constellation") or p.get("platform"):
        props["platform"] = str(sensor)
    for key in ("license", "order:id"):  # none known; kept should a provider give them
        if key in p:
            props[key] = p[key]
    props["providers"] = [{"name": "Airbus", "roles": ["producer", "licensor"]}]
    assets: dict[str, dict[str, Any]] = {}
    if look := _href(_links(feature), "quicklook", "thumbnail"):
        assets["thumbnail"] = {"href": urljoin(base, look), "roles": ["thumbnail"]}
    geometry = feature.get("geometry")
    return StacItem.from_json({
        "type": "Feature", "id": str(ident), "collection": COLLECTION,
        "geometry": geometry if isinstance(geometry, dict) else None,
        "properties": props, "assets": assets,
    })  # fmt: skip


def deliveries(client: ServiceClient, layer: OneAtlasLayer) -> dict[str, str]:
    """The products the account's orders delivered: product ID to its download link.
    Empty when the catalogue is for search only."""
    if layer.deliveries_url is None:
        return {}
    url: str | None = str(layer.deliveries_url)
    found: dict[str, str] = {}
    seen: set[str] = set()
    for _ in range(MAX_DELIVERY_PAGES):
        if url is None or url in seen:
            break
        seen.add(url)
        page = client.get_json(url)
        if not isinstance(page, dict):
            raise ConnectorError(f"{redact(url)}: not a list of deliveries")
        items = page.get("items") or page.get("deliveries") or page.get("features") or []
        for d in items if isinstance(items, list) else []:
            if not isinstance(d, dict):
                continue
            href = _href(_links(d), "download")
            props = d.get("properties")
            ident = d.get("productId") or d.get("id") or (
                props.get("id") if isinstance(props, dict) else None)  # fmt: skip
            if href and ident:
                found[str(ident)] = urljoin(url, href)
        nxt = _href(_links(page), "next")
        url = urljoin(url, nxt) if nxt else None
    return found


def with_download(found: StacItem, href: str) -> StacItem:
    """``found`` with its delivered product as its one file to download."""
    assets = {k: {"href": a.href, "roles": list(a.roles)} for k, a in found.assets.items()}
    assets["product"] = {"href": href, "roles": ["data", "archive"]}
    return StacItem.from_json({
        "type": "Feature", "id": found.id, "collection": found.collection,
        "geometry": found.geometry, "properties": found.properties, "assets": assets,
    })  # fmt: skip


def _held(client: ServiceClient, layer: OneAtlasLayer) -> dict[str, str]:
    """:func:`deliveries`, or none when they cannot be read (the archive search still
    serves; the failure is logged)."""
    try:
        return deliveries(client, layer)
    except ConnectorError as e:
        log.warning("OneAtlas deliveries not read, none offered for download: %s", e)
        return {}


def search(client: ServiceClient, layer: OneAtlasLayer, req: Any) -> Iterator[StacItem]:
    """The archive's items over ``req``'s area and dates, page by page (not yet matched
    on cloud, angle or sensor); a delivered one carries its download link. At most
    :data:`MAX_PAGES` pages."""
    held = _held(client, layer)
    url = urljoin(client.base, layer.search_path)
    body: dict[str, Any] = {"itemsPerPage": PAGE, "geometry": _polygon(req)}
    if req.start or req.end:
        start = f"{req.start}T00:00:00.000Z" if req.start else ""
        end = f"{req.end}T23:59:59.999Z" if req.end else ""
        body["acquisitionDate"] = f"[{start},{end}]"
    for number in range(1, MAX_PAGES + 1):
        page = client.post_json(url, body | {"startPage": number})
        features = page.get("features") if isinstance(page, dict) else None
        if not isinstance(features, list):
            raise ConnectorError(f"{redact(url)}: not a OneAtlas search answer")
        for f in features:
            got = to_item(f, url) if isinstance(f, dict) else None
            if got is not None:
                yield with_download(got, held[got.id]) if got.id in held else got
        if not features or len(features) < PAGE:
            return


def item(client: ServiceClient, layer: OneAtlasLayer, item_id: str) -> StacItem:
    """A delivered product of the account, by its ID, with its download link."""
    href = deliveries(client, layer).get(item_id)
    if href is None:
        raise ConnectorError(f"{item_id} is not among the account's delivered products")
    bare = StacItem.from_json({"type": "Feature", "id": item_id, "collection": COLLECTION,
                               "properties": {"providers": [{"name": "Airbus",
                                                             "roles": ["producer"]}]},
                               "assets": {}})  # fmt: skip
    return with_download(bare, href)
