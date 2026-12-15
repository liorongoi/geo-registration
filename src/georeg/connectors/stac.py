"""Minimal STAC API client: item search with paging, built on httpx.

Covers what the benchmark tooling needs now and what the vendor connectors (Vantor
Discovery, UP42, Earth Search, Planetary Computer) share: ``POST /search`` with bbox or
geometry, datetime, collections, CQL2-JSON filters and ``next``-link paging. Credentials
go in headers supplied by the caller; they are sent only to the API's own origin and
are never logged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urljoin, urlparse

import httpx

from georeg import untrusted_json
from georeg.data.fetch import make_client
from georeg.data.manifest import Item as ManifestItem
from georeg.data.manifest import Role

MAX_PAGE = 1000
MAX_REDIRECTS = 5


#: The most pages one search follows. A next link that is relative to the page's own URL
#: and grows by a path segment each time never repeats, so the loop check alone would
#: page forever (found by fuzzing).
MAX_PAGES: Final = 1000


class StacError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Asset:
    key: str
    href: str
    media_type: str | None
    roles: tuple[str, ...]
    title: str | None = None


@dataclass(frozen=True, slots=True)
class StacItem:
    id: str
    collection: str | None
    bbox: tuple[float, ...] | None
    geometry: dict[str, Any] | None
    properties: dict[str, Any]
    assets: dict[str, Asset]

    @classmethod
    def from_json(cls, d: Mapping[str, Any], base_url: str = "") -> StacItem:
        """Parse a STAC item. Relative asset hrefs resolve against the item's ``self``
        link when it has one, otherwise against ``base_url``."""
        if not isinstance(d, Mapping) or d.get("type") != "Feature" or "id" not in d:
            raise StacError("not a STAC item (missing type=Feature or id)")
        try:
            return cls._from_json(d, base_url)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            # A service's answer: any shape it takes is an error in its answer, not ours.
            raise StacError(f"STAC item {str(d['id'])[:64]!r} is malformed ({exc!r})") from None

    @classmethod
    def _from_json(cls, d: Mapping[str, Any], base_url: str) -> StacItem:
        self_link = next(
            (ln.get("href") for ln in d.get("links") or [] if ln.get("rel") == "self"), None
        )
        if self_link:
            base_url = urljoin(base_url, str(self_link))
        assets = {
            k: Asset(
                key=k,
                href=urljoin(base_url, str(a["href"])),
                media_type=a.get("type"),
                roles=tuple(a.get("roles", ())),
                title=a.get("title"),
            )
            for k, a in (d.get("assets") or {}).items()
        }
        bbox = d.get("bbox")
        if bbox is not None and (not isinstance(bbox, list) or len(bbox) not in (4, 6)):
            raise ValueError("bbox is not 4 or 6 numbers")
        return cls(
            id=str(d["id"]),
            collection=d.get("collection"),
            bbox=tuple(float(v) for v in bbox) if bbox else None,
            geometry=d.get("geometry"),
            properties=dict(d.get("properties") or {}),
            assets=assets,
        )

    @property
    def datetime(self) -> str | None:
        value = self.properties.get("datetime")
        return str(value) if value is not None else None

    def to_manifest_item(
        self, asset_key: str, *, role: Role, licence: str, source: str, sensor: str = ""
    ) -> ManifestItem:
        """Turn one asset into an (unfrozen) manifest entry."""
        try:
            asset = self.assets[asset_key]
        except KeyError:
            raise StacError(f"item {self.id} has no asset {asset_key!r}") from None
        safe_id = f"{self.id}-{asset_key}".lower().replace("_", "-").replace(" ", "-")
        return ManifestItem(
            id=safe_id[:128],
            role=role,
            url=asset.href,
            licence=licence,
            source=source,
            sensor=sensor,
            group=self.id.lower(),
        )


@dataclass(frozen=True, slots=True)
class SearchQuery:
    collections: tuple[str, ...] = ()
    bbox: tuple[float, float, float, float] | None = None
    intersects: dict[str, Any] | None = None
    datetime: str | None = None
    #: CQL2-JSON filter, e.g. {"op": "<=", "args": [{"property": "eo:cloud_cover"}, 20]}
    filter: dict[str, Any] | None = None
    limit: int = 100

    def body(self) -> dict[str, Any]:
        if self.bbox is not None and self.intersects is not None:
            raise ValueError("give bbox or intersects, not both")
        if not 1 <= self.limit <= MAX_PAGE:
            raise ValueError(f"limit must be 1 to {MAX_PAGE}")
        body: dict[str, Any] = {"limit": self.limit}
        if self.collections:
            body["collections"] = list(self.collections)
        if self.bbox is not None:
            w, s, e, n = self.bbox
            if not (-180 <= w <= 180 and -180 <= e <= 180 and -90 <= s <= n <= 90):
                raise ValueError(f"bbox out of range: {self.bbox}")
            body["bbox"] = list(self.bbox)
        if self.intersects is not None:
            body["intersects"] = self.intersects
        if self.datetime:
            body["datetime"] = self.datetime
        if self.filter is not None:
            body["filter"] = self.filter
            body["filter-lang"] = "cql2-json"
        return body


def _origin(url: str) -> tuple[str, str]:
    p = urlparse(url)
    return p.scheme, p.netloc


class StacClient:
    """Search a STAC API. Use as a context manager, or pass your own httpx client."""

    def __init__(
        self,
        root_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        parsed = urlparse(root_url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("STAC root URL must be an absolute https URL")
        self.root_url = root_url.rstrip("/") + "/"
        self._own = client is None
        self._http = client or make_client(timeout)
        self._origin = _origin(self.root_url)
        self._headers = dict(headers or {})

    def __enter__(self) -> StacClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._own:
            self._http.close()

    def _request(self, method: str, url: str, body: dict[str, Any] | None) -> httpx.Response:
        """Send a request, adding the caller's headers only for the API's own origin.

        Redirects are followed here rather than by httpx, because httpx strips only
        ``Authorization`` on a cross-origin redirect, not custom headers such as
        ``x-api-key``. This one rule covers redirects and ``next`` links alike.
        """
        for _ in range(MAX_REDIRECTS + 1):
            headers = self._headers if _origin(url) == self._origin else {}
            resp = self._http.request(
                method, url, json=body, headers=headers, follow_redirects=False
            )
            if not resp.is_redirect:
                return resp
            url = urljoin(url, resp.headers["location"])
            if resp.status_code in (301, 302, 303):
                method, body = "GET", None
        raise StacError(f"too many redirects, last to {url}")

    def search(self, query: SearchQuery, *, max_items: int | None = None) -> Iterator[StacItem]:
        """Yield items page by page, following ``next`` links."""

        def send(method: str, url: str, body: dict[str, Any] | None) -> Any:
            resp = self._request(method, url, body)
            if resp.status_code >= 400:
                # Do not echo response bodies: they can reflect credentials or tokens.
                raise StacError(f"STAC search failed: HTTP {resp.status_code} from {url}")
            try:
                return untrusted_json.loads(resp.content)
            except ValueError:
                raise StacError(
                    f"STAC search answered with something not JSON from {url}"
                ) from None

        return search_pages(send, self.root_url, query.body(), max_items=max_items)


def search_pages(
    send: Callable[[str, str, dict[str, Any] | None], Any],
    root_url: str,
    body: dict[str, Any],
    *,
    max_items: int | None = None,
) -> Iterator[StacItem]:
    """The items of a STAC API search, page by page: ``POST {root_url}search`` with
    ``body``, then each ``next`` link. ``send(method, url, body)`` makes a request and
    returns its parsed JSON page (``body`` is None for a GET)."""
    url = urljoin(root_url, "search")
    method = "POST"
    yielded = 0
    seen_pages: set[str] = set()
    while True:
        page = send(method, url, body if method == "POST" else None)
        if not isinstance(page, dict):
            raise StacError("STAC search answered something that is not a page of items")
        features, links = page.get("features", []), page.get("links", [])
        if not isinstance(features, list) or not isinstance(links, list):
            raise StacError("a STAC search page's features and links must be lists")
        for feature in features:
            yield StacItem.from_json(feature, base_url=root_url)
            yielded += 1
            if max_items is not None and yielded >= max_items:
                return
        nxt = next((ln for ln in links if isinstance(ln, dict) and ln.get("rel") == "next"),
                   None)  # fmt: skip
        if nxt is None:
            return
        if not isinstance(nxt.get("href"), str):
            raise StacError("a STAC search page's next link has no href")
        url = urljoin(url, nxt["href"])
        key = f"{url}|{nxt.get('body')}"
        if key in seen_pages:
            raise StacError("STAC paging loop detected")
        if len(seen_pages) >= MAX_PAGES:
            raise StacError(f"the STAC search goes on past {MAX_PAGES} pages; narrow it")
        seen_pages.add(key)
        method = str(nxt.get("method", "GET")).upper()
        if method == "POST":
            given = nxt.get("body", body)
            if not isinstance(given, dict):
                raise StacError("a STAC search page's next link has a body that is not an object")
            body = {**body, **given} if nxt.get("merge") else given
