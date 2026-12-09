from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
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


class _Stream(httpx.SyncByteStream):
    def __init__(self, it: Iterator[bytes]) -> None:
        self.it = it

    def __iter__(self) -> Iterator[bytes]:
        return self.it


class Server:
    """Mock HTTP server with Range support and switchable misbehaviour."""

    def __init__(self, body: bytes = PAYLOAD) -> None:
        self.body = body
        self.requests: list[httpx.Request] = []
        self.ignore_range = False
        self.status = 200
        self.etag = '"v1"'
        self.send_etag = True
        #: Per request, in order: drop the connection after this many body bytes.
        self.drops: list[int] = []
        #: Per request, in order: answer with this status instead.
        self.errors: list[int] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.errors:
            return httpx.Response(self.errors.pop(0))
        if self.status != 200:
            return httpx.Response(self.status)
        headers = {"ETag": self.etag} if self.send_etag else {}
        rng = request.headers.get("range")
        unchanged = request.headers.get("if-range") == self.etag
        if rng and unchanged and not self.ignore_range:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
            if start >= len(self.body):
                return httpx.Response(416, headers={"Content-Range": f"bytes */{len(self.body)}"})
            return self._send(206, self.body[start:], headers)
        return self._send(200, self.body, headers)

    def _send(self, status: int, body: bytes, headers: dict[str, str]) -> httpx.Response:
        if not self.drops:
            return httpx.Response(status, content=body, headers=headers)
        cut = self.drops.pop(0)

        def dropping() -> Iterator[bytes]:
            yield body[:cut]
            raise httpx.RemoteProtocolError("peer closed connection")

        return httpx.Response(status, stream=_Stream(dropping()), headers=headers)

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


def test_stale_cached_file_is_downloaded_again(tmp_path: Path) -> None:
    m = _manifest()
    [res] = fx.fetch_manifest(m, tmp_path, client=Server().client())
    res.path.write_bytes(b"x" + PAYLOAD[1:])  # same size, new mtime
    [again] = fx.fetch_manifest(m, tmp_path, client=Server().client())
    assert again.status is fx.Status.DOWNLOADED
    assert again.path.read_bytes() == PAYLOAD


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


def test_complete_part_file_needs_no_request(tmp_path: Path) -> None:
    m = _manifest()
    dest = _partial(tmp_path, m, PAYLOAD)
    srv = Server()
    res = fx.fetch_item(srv.client(), m.items[0], dest)
    assert res.status is fx.Status.RESUMED
    assert srv.requests == []  # nothing left to download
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


def test_416_restarts_from_scratch(tmp_path: Path) -> None:
    srv = Server(body=PAYLOAD[:10])  # remote shrank, ETag unchanged
    m = _manifest(sha=None, size=None)
    dest = _partial(tmp_path, m, PAYLOAD[:100])
    res = fx.fetch_item(srv.client(), m.items[0], dest)
    assert res.status is fx.Status.DOWNLOADED
    assert dest.read_bytes() == PAYLOAD[:10]
    assert "range" not in srv.requests[1].headers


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


# ---------------------------------------------------------------- retries


def _fetch(srv: Server, tmp_path: Path, retries: int = 3) -> tuple[fx.FetchResult, list[float]]:
    waits: list[float] = []
    m = _manifest()
    res = fx.fetch_item(srv.client(), m.items[0], fx.item_path(tmp_path, m, m.items[0]),
                        retries=retries, sleep=waits.append)  # fmt: skip
    return res, waits


def test_dropped_connection_resumes_where_it_stopped(tmp_path: Path) -> None:
    srv = Server()
    srv.drops = [2**20, 2**20 + 5]
    res, waits = _fetch(srv, tmp_path)
    assert res.status is fx.Status.RESUMED
    assert res.path.read_bytes() == PAYLOAD
    assert waits == [2.0, 4.0]
    assert [r.headers.get("range") for r in srv.requests] == [
        None, f"bytes={2**20}-", f"bytes={2 * 2**20 + 5}-",
    ]  # fmt: skip


def test_server_errors_are_retried(tmp_path: Path) -> None:
    srv = Server()
    srv.errors = [503, 429]
    res, waits = _fetch(srv, tmp_path)
    assert res.status is fx.Status.DOWNLOADED
    assert len(waits) == 2


def test_client_errors_are_not_retried(tmp_path: Path) -> None:
    srv = Server()
    srv.errors = [404]
    with pytest.raises(httpx.HTTPStatusError):
        _fetch(srv, tmp_path)
    assert len(srv.requests) == 1


def test_retries_run_out(tmp_path: Path) -> None:
    srv = Server()
    srv.drops = [10, 10, 10]
    with pytest.raises(httpx.RemoteProtocolError):
        _fetch(srv, tmp_path, retries=2)
    assert len(srv.requests) == 3


def test_drop_without_validator_restarts(tmp_path: Path) -> None:
    srv = Server()
    srv.send_etag = False
    srv.drops = [2**20]
    res, _ = _fetch(srv, tmp_path)
    assert res.status is fx.Status.DOWNLOADED
    assert res.path.read_bytes() == PAYLOAD
    assert all("range" not in r.headers for r in srv.requests)


def test_backoff_is_capped(tmp_path: Path) -> None:
    srv = Server()
    srv.errors = [500] * 7
    _, waits = _fetch(srv, tmp_path, retries=7)
    assert waits == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]


def test_negative_retries_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="retries"):
        _fetch(Server(), tmp_path, retries=-1)


def test_permanent_transport_errors_are_not_retried(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.UnsupportedProtocol("bad scheme", request=request)

    m = _manifest()
    waits: list[float] = []
    with pytest.raises(httpx.UnsupportedProtocol):
        fx.fetch_item(httpx.Client(transport=httpx.MockTransport(handler)), m.items[0],
                      fx.item_path(tmp_path, m, m.items[0]), sleep=waits.append)  # fmt: skip
    assert waits == []


def test_drop_after_last_byte_needs_no_new_request(tmp_path: Path) -> None:
    srv = Server()
    srv.drops = [len(PAYLOAD)]
    res, waits = _fetch(srv, tmp_path)
    assert res.path.read_bytes() == PAYLOAD
    assert len(srv.requests) == 1
    assert waits == []


def test_restart_after_drop_reports_downloaded(tmp_path: Path) -> None:
    srv = Server()
    srv.drops = [2**20]
    srv.etag = '"v1"'
    calls = {"n": 0}
    inner = srv.__call__

    def changing(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 2:
            srv.etag = '"v2"'  # file changed between attempts: If-Range fails, 200 sent
            request.headers.pop("range")
        return inner(request)

    m = _manifest()
    res = fx.fetch_item(httpx.Client(transport=httpx.MockTransport(changing)), m.items[0],
                        fx.item_path(tmp_path, m, m.items[0]), sleep=lambda _: None)  # fmt: skip
    assert res.status is fx.Status.DOWNLOADED
    assert res.path.read_bytes() == PAYLOAD


def test_retry_after_is_honoured(tmp_path: Path) -> None:
    srv = Server()
    srv.errors = [429]
    inner = srv.__call__

    def with_header(request: httpx.Request) -> httpx.Response:
        resp = inner(request)
        if resp.status_code == 429:
            resp.headers["Retry-After"] = "30"
        return resp

    m = _manifest()
    waits: list[float] = []
    fx.fetch_item(httpx.Client(transport=httpx.MockTransport(with_header)), m.items[0],
                  fx.item_path(tmp_path, m, m.items[0]), sleep=waits.append)  # fmt: skip
    assert waits == [30.0]


def test_downloads_ask_for_identity_encoding(tmp_path: Path) -> None:
    srv = Server()
    _fetch(srv, tmp_path)
    assert srv.requests[0].headers["accept-encoding"] == "identity"
