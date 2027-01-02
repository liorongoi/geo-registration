"""Image search on a STAC catalogue (SRS FR-SRC-001 to 004): find images to register by
area, dates, cloud cover, off-nadir angle and sensor; show their footprints and previews;
download a product the account already holds.

A catalogue is a saved connection whose layer is a :class:`~georeg.connectors.reference.
StacLayer`: Earth Search, a vendor's STAC API (Vantor, UP42) or a site's own. The search is
the STAC API's ``POST /search`` with the area, the dates and the collections; cloud, angle
and sensor are matched here, on each item's ``eo:cloud_cover``, ``view:off_nadir`` and
``platform`` or ``constellation``, so a catalogue without the filter extension serves too.
An item that does not state a value is kept, with the value shown as unknown.

Nothing is ever ordered (FR-SRC-003): a product is downloaded only from a catalogue the
administrator marked as listing held products (``held``), through the asset links the
catalogue gives, with the connection's credentials only on its own origin
(:class:`~georeg.connectors.http.ServiceClient`).
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import re
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Final, Literal
from urllib.parse import quote, urljoin

from pydantic import Field, model_validator

from georeg.connectors import oneatlas
from georeg.connectors.http import ConnectorError, ServiceClient, _Model, redact
from georeg.connectors.reference import Catalogue, OneAtlasLayer, StacLayer
from georeg.connectors.stac import StacError, StacItem, search_pages
from georeg.parsers.metadata import LICENCE_FILE

#: Items asked for per page, and the most a search reads before it stops looking.
PAGE: Final = 100
MAX_SCANNED: Final = 2000
#: The largest preview passed on.
MAX_PREVIEW_BYTES: Final = 5 * 2**20
PREVIEW_TYPES: Final = ("image/png", "image/jpeg", "image/webp")
#: Asset roles that are not the product: pictures of it.
_PICTURES: Final = frozenset({"thumbnail", "overview", "visual"})
_SAFE: Final = re.compile(r"[^A-Za-z0-9._-]+")

Degrees = Annotated[float, Field(allow_inf_nan=False)]
#: What a product was taken with: an optical camera or a radar.
DataKind = Literal["eo", "sar"]


class SearchRequest(_Model):
    """A search: an area (a bounding box or a GeoJSON polygon), dates, and limits."""

    connection: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    #: west, south, east, north in degrees.
    bbox: tuple[Degrees, Degrees, Degrees, Degrees] | None = None
    #: A GeoJSON Polygon or MultiPolygon (an AOI).
    intersects: dict[str, Any] | None = None
    start: date | None = None
    end: date | None = None
    max_cloud: Annotated[float, Field(ge=0, le=100)] | None = None
    max_off_nadir: Annotated[float, Field(ge=0, le=90)] | None = None
    #: Platforms or constellations, any case ("worldview-3", "pleiades-neo").
    sensors: tuple[Annotated[str, Field(min_length=1, max_length=100)], ...] = Field(
        default=(), max_length=20
    )
    #: Optical or radar products only; None takes both.
    data: DataKind | None = None
    #: Within the connection's own collections, when it names some.
    collections: tuple[Annotated[str, Field(min_length=1, max_length=200)], ...] = Field(
        default=(), max_length=50
    )
    limit: Annotated[int, Field(ge=1, le=500)] = 100

    @model_validator(mode="after")
    def _area(self) -> SearchRequest:
        if (self.bbox is None) == (self.intersects is None):
            raise ValueError("give the area as bbox or intersects (one of them)")
        if self.bbox is not None:
            w, s, e, n = self.bbox
            if not (-180 <= w <= 180 and -180 <= e <= 180 and -90 <= s < n <= 90):
                raise ValueError("bbox is west, south, east, north in degrees")
        if self.intersects is not None:
            if self.intersects.get("type") not in ("Polygon", "MultiPolygon"):
                raise ValueError("intersects must be a GeoJSON Polygon or MultiPolygon")
            if len(json.dumps(self.intersects)) > 1_000_000:
                raise ValueError("the area has too many points")
        if self.start and self.end and self.start > self.end:
            raise ValueError("start is after end")
        return self

    def within(self, layer: Catalogue) -> None:
        """ValueError for a collection the catalogue does not offer."""
        mine = set(layer.collections)
        if self.collections and mine and not set(self.collections) <= mine:
            raise ValueError("a collection asked for is not one of this catalogue's")

    def body(self, layer: StacLayer) -> dict[str, Any]:
        """The STAC search body (one page); ValueError for a collection the catalogue
        does not offer."""
        body: dict[str, Any] = {"limit": PAGE}
        self.within(layer)
        if wanted := self.collections or layer.collections:
            body["collections"] = list(wanted)
        if self.bbox is not None:
            body["bbox"] = list(self.bbox)
        else:
            body["intersects"] = self.intersects
        if self.start or self.end:
            start = f"{self.start}T00:00:00Z" if self.start else ".."
            end = f"{self.end}T23:59:59Z" if self.end else ".."
            body["datetime"] = f"{start}/{end}"
        return body


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _sensor(item: StacItem) -> str | None:
    p = item.properties
    value = p.get("platform") or p.get("constellation")
    return str(value) if value else None


def data_kind(item: StacItem) -> DataKind | None:
    """Whether ``item`` is a radar or an optical product, by its STAC fields (``sar:`` or
    ``eo:`` properties, or an instrument named for SAR); None when it does not say."""
    p = item.properties
    instruments = p.get("instruments")
    named = instruments if isinstance(instruments, list) else []
    if any(k.startswith("sar:") for k in p) or any("sar" in str(i).lower() for i in named):
        return "sar"
    return "eo" if any(k.startswith("eo:") for k in p) else None


def _angle(item: StacItem) -> float | None:
    """The off-nadir angle; OneAtlas gives the incidence angle instead (a little larger, so
    a limit on it is, if anything, stricter)."""
    angle = _number(item.properties.get("view:off_nadir"))
    return _number(item.properties.get("view:incidence_angle")) if angle is None else angle


def _matches(item: StacItem, req: SearchRequest, sensors: frozenset[str]) -> bool:
    cloud = _number(item.properties.get("eo:cloud_cover"))
    if req.max_cloud is not None and cloud is not None and cloud > req.max_cloud:
        return False
    angle = _angle(item)
    if req.max_off_nadir is not None and angle is not None and abs(angle) > req.max_off_nadir:
        return False
    if req.data is not None and data_kind(item) not in (None, req.data):
        return False
    if req.sensors:
        names = {str(item.properties.get(k, "")).lower() for k in ("platform", "constellation")}
        if not names & sensors:
            return False
    return True


def _preview(item: StacItem) -> str | None:
    """The key of ``item``'s small picture, if it has one."""
    for key, asset in item.assets.items():
        if "thumbnail" in asset.roles or key == "thumbnail":
            return key
    return None


def product_assets(item: StacItem) -> list[str]:
    """The keys of the assets that make up ``item``'s product (its image files, RPC and
    metadata), not its pictures; only those on http(s)."""
    return [k for k, a in item.assets.items()
            if not _PICTURES & set(a.roles) and k != "thumbnail"
            and a.href.startswith(("https://", "http://"))]  # fmt: skip


def licence_of(item: StacItem, catalogue: str) -> dict[str, str | None]:
    """``item``'s licence tag from its STAC fields (FR-SRC-004): the provider the item
    names (a ``producer`` or ``licensor`` first), else the catalogue's name; its
    ``license``; and an order ID only where the item states one."""
    providers = item.properties.get("providers")
    named = [p for p in providers if isinstance(p, dict) and p.get("name")] if isinstance(
        providers, list) else []  # fmt: skip
    first = next((p for p in named if {"producer", "licensor"} & set(p.get("roles") or ())),
                 named[0] if named else None)  # fmt: skip
    licence = item.properties.get("license")
    order = item.properties.get("order:id")
    return {
        "provider": str(first["name"])[:200] if first else catalogue[:200],
        "licence": str(licence)[:200] if licence else None,
        "order_id": str(order)[:200] if order else None,
    }


def summary(item: StacItem, *, held: bool) -> dict[str, Any]:
    """What a search shows of ``item``: its footprint and the values searched on."""
    return {
        "id": item.id,
        "collection": item.collection,
        "datetime": item.datetime,
        "footprint": item.geometry,
        "bbox": list(item.bbox) if item.bbox else None,
        "cloud_cover": _number(item.properties.get("eo:cloud_cover")),
        "off_nadir": _angle(item),
        "gsd": _number(item.properties.get("gsd")),
        "sensor": _sensor(item),
        "data": data_kind(item),
        "preview": _preview(item) is not None,
        "downloadable": held and bool(product_assets(item)),
    }


def search(client: ServiceClient, layer: Catalogue, req: SearchRequest) -> Iterator[StacItem]:
    """The items of ``layer``'s catalogue that match ``req``, at most ``req.limit``; at
    most :data:`MAX_SCANNED` items read. ValueError for a collection the catalogue does
    not offer; ConnectorError when the catalogue fails or answers something else."""
    return _matching(client, layer, req, itertools.count())


def search_whole(
    client: ServiceClient, layer: Catalogue, req: SearchRequest
) -> tuple[list[StacItem], bool]:
    """As :func:`search`, and whether it stopped at a limit, so there may be more; what may
    be downloaded is read for certain, or ConnectorError."""
    read = itertools.count()
    found = list(_matching(client, layer, req, read, whole=True))
    return found, len(found) >= req.limit or next(read) >= MAX_SCANNED


def _matching(
    client: ServiceClient,
    layer: Catalogue,
    req: SearchRequest,
    read: Iterator[int],
    *,
    whole: bool = False,
) -> Iterator[StacItem]:
    """:func:`search`, taking a number from ``read`` for each item read."""

    def send(method: str, url: str, body: dict[str, Any] | None) -> object:
        return client.post_json(url, body) if body is not None else client.get_json(url)

    sensors = frozenset(s.lower() for s in req.sensors)
    pages: Iterator[StacItem]
    if isinstance(layer, OneAtlasLayer):
        req.within(layer)
        pages = oneatlas.search(client, layer, req, max_items=MAX_SCANNED, whole=whole)
    else:
        pages = search_pages(send, client.base, req.body(layer), max_items=MAX_SCANNED)
    # pages first: zip takes no number for an item that is not there
    matching = (i for i, _ in zip(pages, read, strict=False) if _matches(i, req, sensors))
    try:
        yield from itertools.islice(matching, req.limit)
    except (StacError, KeyError, TypeError, ValueError, AttributeError) as e:
        raise ConnectorError(f"{redact(client.connection.url)}: not a STAC search answer "
                             f"({type(e).__name__})") from None  # fmt: skip


def item(client: ServiceClient, layer: Catalogue, collection: str, item_id: str) -> StacItem:
    """One item of the catalogue, read again from it (never from the caller); from
    OneAtlas, a product the account's orders delivered."""
    if {collection, item_id} & {".", ".."}:  # a path step, not an ID
        raise ConnectorError("not a STAC collection or item ID")
    if layer.collections and collection not in layer.collections:
        raise ConnectorError(f"{collection} is not one of this catalogue's collections")
    if isinstance(layer, OneAtlasLayer):
        return oneatlas.item(client, layer, item_id)
    path = f"collections/{quote(collection, safe='')}/items/{quote(item_id, safe='')}"
    url = urljoin(client.base, path)
    try:
        found = StacItem.from_json(_dict(client.get_json(url)), base_url=url)
    except (StacError, KeyError, TypeError, ValueError, AttributeError) as e:
        raise ConnectorError(f"{redact(url)}: not a STAC item ({type(e).__name__})") from None
    if found.id != item_id:
        raise ConnectorError(f"{redact(url)}: the catalogue answered another item")
    return found


def _dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("not an object")
    return value


@dataclass(frozen=True, slots=True)
class Preview:
    content: bytes
    media_type: str


def preview(client: ServiceClient, found: StacItem) -> Preview:
    """``found``'s small picture, as the catalogue serves it (PNG, JPEG or WebP)."""
    key = _preview(found)
    if key is None:
        raise ConnectorError(f"{found.id} has no preview")
    href = found.assets[key].href
    if not href.startswith(("https://", "http://")):
        raise ConnectorError(f"{found.id}: its preview is not on the web")
    buffer = io.BytesIO()
    media = client.stream(href, buffer, MAX_PREVIEW_BYTES, types=PREVIEW_TYPES)
    return Preview(buffer.getvalue(), media)


def safe_name(text: str) -> str:
    """``text`` as one file or folder name: letters, digits, ``.``, ``_`` and ``-``,
    never hidden, never empty."""
    name = _SAFE.sub("_", text).strip("._")[:120]
    return name or "_"


def folder_name(text: str) -> str:
    """``text`` (an item or collection ID) as one folder name, distinct for distinct IDs:
    :func:`safe_name`, with a short hash of ``text`` when that changed it."""
    name = safe_name(text)
    if name == text:
        return name
    return f"{name[:100]}-{hashlib.sha256(text.encode()).hexdigest()[:10]}"


def _file_name(key: str, href: str, taken: set[str]) -> str:
    base = safe_name(href.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1])
    if base.lower() in taken or base == LICENCE_FILE:
        base = safe_name(f"{key}-{base}")
    while base.lower() in taken:
        base = "_" + base
    taken.add(base.lower())
    return base


def unpack(archive: Path, folder: Path, max_bytes: int, taken: set[str]) -> tuple[list[str], int]:
    """Extract the zip ``archive`` into ``folder``, keeping its folders: the files written
    (stored-path style, ``a/b``) and their bytes. ConnectorError for a member that would
    land outside ``folder`` (``..``, a drive, an absolute path), a hidden or link member,
    one whose name is taken (lowercased, in ``taken``, which gains each name) or is the
    licence file, or more than ``max_bytes`` in all."""
    written, names = 0, []
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            parts = [p for p in member.filename.replace("\\", "/").split("/") if p]
            if member.filename.startswith(("/", "\\")) or any(
                p.startswith(".") or p[-1] in " ." or ":" in p for p in parts
            ):
                raise ConnectorError(f"{archive.name}: {member.filename!r} is hidden or outside")
            if member.is_dir() or not parts:
                continue
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ConnectorError(f"{archive.name}: {member.filename!r} is a link")
            name = "/".join(parts)
            if name.lower() in taken or name.lower() == LICENCE_FILE.lower():
                raise ConnectorError(f"{archive.name}: {member.filename!r} is there twice")
            taken.add(name.lower())
            out = folder.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, out.open("xb") as dst:
                while chunk := src.read(1 << 20):
                    written += len(chunk)
                    if written > max_bytes:
                        raise ConnectorError(f"{archive.name}: past the size limit unpacked")
                    dst.write(chunk)
            names.append(name)
    return names, written


def download(
    client: ServiceClient,
    found: StacItem,
    folder: Path,
    *,
    catalogue: str,
    max_bytes: int,
    progress: Callable[[int], None] | None = None,
) -> list[str]:
    """Download ``found``'s product files into ``folder`` (made, and empty), with its
    licence tag in :data:`LICENCE_FILE`; the file names written. At most ``max_bytes`` in
    all; ConnectorError otherwise, the files written so far left for the caller to
    remove. ``progress(bytes so far)`` as the files arrive."""
    keys = product_assets(found)
    if not keys:
        raise ConnectorError(f"{found.id} has no files to download")
    folder.mkdir(parents=True, exist_ok=False)
    taken: set[str] = set()
    written, names = 0, []
    for key in keys:
        href = found.assets[key].href
        name = _file_name(key, href, taken)
        before = written
        tick = None if progress is None else (lambda n, b=before: progress(b + n))
        got = client.download(href, folder / name, max_bytes - written, tick)
        archive = "archive" in found.assets[key].roles and zipfile.is_zipfile(folder / name)
        if archive:  # a product delivered as one archive: its files count, not the zip
            unpacked, size = unpack(folder / name, folder, max_bytes - before, taken)
            (folder / name).unlink()
            names.extend(unpacked)
            written = before + size
            if progress is not None:
                progress(written)
        else:
            names.append(name)
            written += got
    tag = licence_of(found, catalogue) | {"item": found.id, "collection": found.collection}
    (folder / LICENCE_FILE).write_text(json.dumps(tag, indent=2), encoding="utf-8")
    return names
