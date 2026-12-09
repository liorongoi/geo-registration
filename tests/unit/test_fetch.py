from __future__ import annotations

import hashlib
import os
from pathlib import Path

import httpx
import pytest

from georeg.data import fetch as fx
from georeg.data import manifest as mf

PAYLOAD = os.urandom(3 * 2**20 + 123)
SHA = hashlib.sha256(PAYLOAD).hexdigest()


def _partial(tmp_path: Path, m: mf.Manifest, data: bytes, etag: str | None = '"v1"') -> Path:
    dest = fx.item_path(tmp_path, m, m.items[0])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.with_name("IMG.NTF.part").write_bytes(data)
    if etag:
        dest.with_name("IMG.NTF.part.validator").write_text(etag)
    return dest


def _manifest(sha: str | None = SHA, size: int | None = len(PAYLOAD)) -> mf.Manifest:
    item = mf.Item(
        id="img",
        role=mf.Role.IMAGE,
        url="https://h.test/a/IMG.NTF",
        licence="pd",
        source="test",
        sha256=sha,
        size=size,
    )
    return mf.Manifest("ds", "1.0.0", "", False, (item,))


class Server:
    """Mock HTTP server with Range support and switchable misbehaviour."""

    def __init__(self, body: bytes = PAYLOAD) -> None:
        self.body = body
        self.requests: list[httpx.Request] = []
        self.ignore_range = False
        self.status = 200
        self.etag = '"v1"'
        self.send_etag = True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status)
        headers = {"ETag": self.etag} if self.send_etag else {}
        rng = request.headers.get("range")
        unchanged = request.headers.get("if-range") == self.etag
        if rng and unchanged and not self.ignore_range:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
            if start >= len(self.body):
                return httpx.Response(416, headers={"Content-Range": f"bytes */{len(self.body)}"})
            return httpx.Response(206, content=self.body[start:], headers=headers)
        return httpx.Response(200, content=self.body, headers=headers)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def test_download_then_cached(tmp_path: Path) -> None:
    srv = Server()
    m = _manifest()
    [res] = fx.fetch_manifest(m, tmp_path, client=srv.client())
    assert res.status is fx.Status.DOWNLOADED
    assert res.path == tmp_path / "ds" / "img" / "IMG.NTF"
    assert res.path.read_bytes() == PAYLOAD
    assert res.sha256 == SHA
    assert not res.path.with_name("IMG.NTF.part").exists()

    [again] = fx.fetch_manifest(m, tmp_path, client=srv.client())
    assert again.status is fx.Status.CACHED
    assert len(srv.requests) == 1  # no network on the second run


def test_cached_file_without_stamp_is_rehashed(tmp_path: Path) -> None:
    m = _manifest()
    dest = fx.item_path(tmp_path, m, m.items[0])
    dest.parent.mkdir(parents=True)
    dest.write_bytes(PAYLOAD)
    res = fx.fetch_item(Server().client(), m.items[0], dest)
    assert res.status is fx.Status.CACHED
    assert dest.with_name("IMG.NTF.verified").exists()


def test_tampered_cached_file_fails(tmp_path: Path) -> None:
    m = _manifest()
    [res] = fx.fetch_manifest(m, tmp_path, client=Server().client())
    res.path.write_bytes(b"x" + PAYLOAD[1:])  # same size, new mtime
    with pytest.raises(fx.FetchError, match="delete it to re-download"):
        fx.fetch_manifest(m, tmp_path, client=Server().client())


def test_resume_from_partial(tmp_path: Path) -> None:
    srv = Server()
    m = _manifest()
    dest = _partial(tmp_path, m, PAYLOAD[:1000])
    res = fx.fetch_item(srv.client(), m.items[0], dest)
    assert res.status is fx.Status.RESUMED
    assert srv.requests[0].headers["range"] == "bytes=1000-"
    assert srv.requests[0].headers["if-range"] == '"v1"'
    assert not dest.with_name("IMG.NTF.part.validator").exists()
    assert dest.read_bytes() == PAYLOAD


def test_resume_when_server_ignores_range(tmp_path: Path) -> None:
    srv = Server()
    srv.ignore_range = True
    m = _manifest()
    dest = _partial(tmp_path, m, PAYLOAD[:1000])
    res = fx.fetch_item(srv.client(), m.items[0], dest)
    assert res.status is fx.Status.DOWNLOADED
    assert dest.read_bytes() == PAYLOAD


def test_complete_part_file_finishes_on_416(tmp_path: Path) -> None:
    m = _manifest()
    dest = _partial(tmp_path, m, PAYLOAD)
    res = fx.fetch_item(Server().client(), m.items[0], dest)
    assert res.status is fx.Status.RESUMED
    assert dest.read_bytes() == PAYLOAD


def test_oversized_part_is_discarded(tmp_path: Path) -> None:
    m = _manifest()
    dest = _partial(tmp_path, m, PAYLOAD + b"junk")
    res = fx.fetch_item(Server().client(), m.items[0], dest)
    assert res.status is fx.Status.DOWNLOADED


def test_bad_checksum_removes_part(tmp_path: Path) -> None:
    m = _manifest(sha="0" * 64)
    with pytest.raises(fx.FetchError, match="sha256"):
        fx.fetch_manifest(m, tmp_path, client=Server().client())
    dest = fx.item_path(tmp_path, m, m.items[0])
    assert not dest.exists()
    assert not dest.with_name("IMG.NTF.part").exists()


def test_wrong_size_and_overflow(tmp_path: Path) -> None:
    with pytest.raises(fx.FetchError, match="more than"):
        fx.fetch_manifest(_manifest(sha=None, size=10), tmp_path, client=Server().client())
    with pytest.raises(fx.FetchError, match="size"):
        fx.fetch_manifest(
            _manifest(sha=None, size=len(PAYLOAD) + 1), tmp_path / "b", client=Server().client()
        )


def test_http_error_is_reported(tmp_path: Path) -> None:
    srv = Server()
    srv.status = 404
    with pytest.raises(fx.FetchError, match="404"):
        fx.fetch_manifest(_manifest(), tmp_path, client=srv.client())


def test_only_filter(tmp_path: Path) -> None:
    with pytest.raises(fx.FetchError, match="unknown item"):
        fx.fetch_manifest(_manifest(), tmp_path, only={"nope"}, client=Server().client())
    res = fx.fetch_manifest(_manifest(), tmp_path, only={"img"}, client=Server().client())
    assert len(res) == 1


def test_unverified_download_computes_hash(tmp_path: Path) -> None:
    [res] = fx.fetch_manifest(_manifest(sha=None, size=None), tmp_path, client=Server().client())
    assert (res.sha256, res.size) == (SHA, len(PAYLOAD))
    assert fx.hash_file(res.path) == (SHA, len(PAYLOAD))


def test_progress_callback(tmp_path: Path) -> None:
    seen: list[int] = []
    fx.fetch_manifest(
        _manifest(), tmp_path, client=Server().client(), progress=lambda _id, n: seen.append(n)
    )
    assert sum(seen) == len(PAYLOAD)


def test_make_client_sets_user_agent() -> None:
    with fx.make_client() as c:
        assert c.headers["user-agent"] == fx.USER_AGENT


def test_complete_part_without_size_uses_content_range(tmp_path: Path) -> None:
    m = _manifest(sha=None, size=None)
    dest = _partial(tmp_path, m, PAYLOAD)
    res = fx.fetch_item(Server().client(), m.items[0], dest)
    assert res.status is fx.Status.RESUMED
    assert res.size == len(PAYLOAD)


def test_416_on_bad_part_deletes_it(tmp_path: Path) -> None:
    srv = Server(body=PAYLOAD[:10])  # remote shrank, ETag unchanged
    m = _manifest(sha=None, size=None)
    dest = _partial(tmp_path, m, PAYLOAD[:100])
    with pytest.raises(httpx.HTTPStatusError):
        fx.fetch_item(srv.client(), m.items[0], dest)
    assert not dest.with_name("IMG.NTF.part").exists()


def test_changed_remote_file_restarts_instead_of_splicing(tmp_path: Path) -> None:
    srv = Server()
    srv.etag = '"v2"'  # remote replaced since the partial download
    m = _manifest(sha=None, size=None)
    dest = _partial(tmp_path, m, b"OLD" * 100)
    res = fx.fetch_item(srv.client(), m.items[0], dest)
    assert res.status is fx.Status.DOWNLOADED
    assert dest.read_bytes() == PAYLOAD


def test_part_without_validator_is_not_resumed(tmp_path: Path) -> None:
    srv = Server()
    m = _manifest()
    dest = _partial(tmp_path, m, PAYLOAD[:1000], etag=None)
    res = fx.fetch_item(srv.client(), m.items[0], dest)
    assert res.status is fx.Status.DOWNLOADED
    assert "range" not in srv.requests[0].headers


def test_weak_etag_is_not_stored(tmp_path: Path) -> None:
    srv = Server()
    srv.etag = 'W/"weak"'
    srv.status = 200
    m = _manifest(sha="0" * 64)  # fail after download so the validator would remain
    with pytest.raises(fx.FetchError):
        fx.fetch_item(srv.client(), m.items[0], fx.item_path(tmp_path, m, m.items[0]))
    assert not fx.item_path(tmp_path, m, m.items[0]).with_name("IMG.NTF.part.validator").exists()


def test_no_etag_download_works(tmp_path: Path) -> None:
    srv = Server()
    srv.send_etag = False
    [res] = fx.fetch_manifest(_manifest(), tmp_path, client=srv.client())
    assert res.status is fx.Status.DOWNLOADED
