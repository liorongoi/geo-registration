from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from georeg.connectors.stac import SearchQuery, StacClient, StacError, StacItem
from georeg.data.manifest import Role

ROOT = "https://stac.test/v1"


def _feature(i: int) -> dict[str, Any]:
    return {
        "type": "Feature",
        "id": f"Item_{i}",
        "collection": "cop-dem-glo-30",
        "bbox": [0, 0, 1, 1],
        "geometry": None,
        "properties": {"datetime": "2021-04-22T00:00:00Z"},
        "assets": {
            "data": {"href": f"https://data.test/{i}.tif", "type": "image/tiff", "roles": ["data"]}
        },
    }


def _pager(pages: list[dict[str, Any]], seen: list[httpx.Request]) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=pages[len(seen) - 1])

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_search_follows_post_next_links_and_sends_headers() -> None:
    seen: list[httpx.Request] = []
    pages = [
        {
            "features": [_feature(1), _feature(2)],
            "links": [
                {
                    "rel": "next",
                    "href": f"{ROOT}/search",
                    "method": "POST",
                    "body": {"token": "p2"},
                    "merge": True,
                }
            ],
        },
        {"features": [_feature(3)], "links": []},
    ]
    q = SearchQuery(
        collections=("cop-dem-glo-30",),
        bbox=(-58.6, -34.7, -58.4, -34.5),
        datetime="2021/2022",
        limit=2,
        filter={"op": "<=", "args": [{"property": "eo:cloud_cover"}, 20]},
    )
    with StacClient(ROOT, headers={"Authorization": "Bearer t"}, client=_pager(pages, seen)) as c:
        items = list(c.search(q))
    assert [i.id for i in items] == ["Item_1", "Item_2", "Item_3"]
    first = json.loads(seen[0].content)
    assert first["collections"] == ["cop-dem-glo-30"]
    assert first["filter-lang"] == "cql2-json"
    second = json.loads(seen[1].content)
    assert second["token"] == "p2"
    assert second["limit"] == 2  # merged with the original body
    assert all(r.headers["authorization"] == "Bearer t" for r in seen)
    assert items[0].datetime == "2021-04-22T00:00:00Z"


def test_search_get_next_and_max_items() -> None:
    seen: list[httpx.Request] = []
    pages = [
        {"features": [_feature(1)], "links": [{"rel": "next", "href": "search?page=2"}]},
        {"features": [_feature(2), _feature(3)], "links": []},
    ]
    with StacClient(ROOT, client=_pager(pages, seen)) as c:
        items = list(c.search(SearchQuery(), max_items=2))
    assert [i.id for i in items] == ["Item_1", "Item_2"]
    assert seen[1].method == "GET"
    assert str(seen[1].url) == f"{ROOT}/search?page=2"


def test_cross_host_next_link_gets_no_credentials() -> None:
    seen: list[httpx.Request] = []
    pages = [
        {"features": [], "links": [{"rel": "next", "href": "https://other.test/x"}]},
        {"features": [], "links": []},
    ]
    with StacClient(ROOT, headers={"x-api-key": "k"}, client=_pager(pages, seen)) as c:
        list(c.search(SearchQuery()))
    assert seen[0].headers["x-api-key"] == "k"
    assert "x-api-key" not in seen[1].headers


@pytest.mark.parametrize(
    ("page", "match"),
    [  # found by fuzzing (tools/fuzz.py): every shape a page takes is the service's error
        ({"features": {}}, "must be lists"),
        ({"features": [], "links": [{"rel": "next"}]}, "no href"),
        ({"features": [], "links": [{"rel": "next", "href": "?p=2", "method": "POST",
                                     "body": 3}]}, "not an object"),
        ({"features": [{"type": "Feature", "id": "a", "links": [3]}]}, "is malformed"),
        ({"features": [{"type": "Feature", "id": "a", "assets": {"x": {}}}]}, "is malformed"),
        ({"features": [7]}, "not a STAC item"),
    ],
)  # fmt: skip
def test_malformed_pages_are_stac_errors(page: dict[str, Any], match: str) -> None:
    with (
        StacClient(ROOT, client=_pager([page], [])) as c,
        pytest.raises(StacError, match=match),
    ):
        list(c.search(SearchQuery()))


def test_next_links_that_never_repeat_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative next link grows the URL by a segment each page (found by fuzzing)."""
    monkeypatch.setattr("georeg.connectors.stac.MAX_PAGES", 5)
    page = {"features": [], "links": [{"rel": "next", "href": "x//page=3"}]}
    with (
        StacClient(ROOT, client=_pager([page] * 10, [])) as c,
        pytest.raises(StacError, match="past 5 pages"),
    ):
        list(c.search(SearchQuery()))


def test_detects_paging_loop() -> None:
    page = {"features": [], "links": [{"rel": "next", "href": f"{ROOT}/search?p=1"}]}
    with (
        StacClient(ROOT, client=_pager([page, page, page], [])) as c,
        pytest.raises(StacError, match="loop"),
    ):
        list(c.search(SearchQuery()))


def test_http_error_does_not_leak_body() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(401, text="secret-token-echo"))
    )
    with StacClient(ROOT, client=client) as c, pytest.raises(StacError) as exc:
        list(c.search(SearchQuery()))
    assert "401" in str(exc.value)
    assert "secret" not in str(exc.value)


def test_query_validation() -> None:
    with pytest.raises(ValueError, match="not both"):
        SearchQuery(bbox=(0, 0, 1, 1), intersects={"type": "Point"}).body()
    with pytest.raises(ValueError, match="limit"):
        SearchQuery(limit=0).body()
    with pytest.raises(ValueError, match="bbox"):
        SearchQuery(bbox=(0, 10, 1, 5)).body()
    assert SearchQuery(intersects={"type": "Point"}).body()["intersects"] == {"type": "Point"}


def test_root_url_must_be_https() -> None:
    with pytest.raises(ValueError, match="https"):
        StacClient("http://stac.test")
    StacClient(ROOT).close()


def test_item_parsing_and_manifest_conversion() -> None:
    with pytest.raises(StacError, match="not a STAC item"):
        StacItem.from_json({"type": "Collection"})
    item = StacItem.from_json(
        {**_feature(7), "assets": {"rel": {"href": "x/7.tif"}}},
        base_url="https://data.test/dir/search",
    )
    assert item.assets["rel"].href == "https://data.test/dir/x/7.tif"
    m = item.to_manifest_item("rel", role=Role.DSM, licence="CC-BY-4.0", source="test")
    assert m.id == "item-7-rel"
    assert m.group == "item_7"
    assert m.role is Role.DSM
    with pytest.raises(StacError, match="no asset"):
        item.to_manifest_item("nope", role=Role.DSM, licence="x", source="y")
    bare = StacItem.from_json({"type": "Feature", "id": "b"})
    assert bare.bbox is None
    assert bare.datetime is None


def _redirecting(location: str, status: int = 307) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if len(seen) == 1:
            return httpx.Response(status, headers={"Location": location})
        return httpx.Response(200, json={"features": [_feature(1)], "links": []})

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_cross_origin_redirect_does_not_leak_keys() -> None:
    client, seen = _redirecting("https://evil.test/search")
    with StacClient(ROOT, headers={"x-api-key": "k"}, client=client) as c:
        list(c.search(SearchQuery()))
    assert seen[0].headers["x-api-key"] == "k"
    assert str(seen[1].url) == "https://evil.test/search"
    assert "x-api-key" not in seen[1].headers


def test_same_origin_redirect_keeps_keys() -> None:
    client, seen = _redirecting("/v2/search", status=308)
    with StacClient(ROOT, headers={"x-api-key": "k"}, client=client) as c:
        assert [i.id for i in c.search(SearchQuery())] == ["Item_1"]
    assert str(seen[1].url) == "https://stac.test/v2/search"
    assert seen[1].headers["x-api-key"] == "k"


def test_redirect_loop_is_bounded() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(307, headers={"Location": "/v1/search"})
        )
    )
    with StacClient(ROOT, client=client) as c, pytest.raises(StacError, match="too many"):
        list(c.search(SearchQuery()))


def test_see_other_redirect_switches_to_get() -> None:
    client, seen = _redirecting("/v2/search", status=303)
    with StacClient(ROOT, client=client) as c:
        list(c.search(SearchQuery()))
    assert seen[1].method == "GET"


def test_relative_asset_resolves_against_self_link() -> None:
    feat = {
        **_feature(1),
        "links": [{"rel": "self", "href": "https://stac.test/v1/collections/c/items/x"}],
        "assets": {"b4": {"href": "./x_B04.tif"}},
    }
    item = StacItem.from_json(feat, base_url=ROOT + "/")
    assert item.assets["b4"].href == "https://stac.test/v1/collections/c/items/x_B04.tif"
