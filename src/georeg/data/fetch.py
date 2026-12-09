"""Parallel, resumable, verified downloads of manifest items.

Each file streams to ``<name>.part`` while it is hashed, so a finished download needs no
second pass over the data. An interrupted download resumes with an HTTP Range request.
Dropped connections, read timeouts and server errors (5xx, 429) are retried with
exponential backoff, resuming from the bytes already on disk, so a slow or flaky mirror
needs no manual re-runs. A file is moved into place only after its size and SHA-256
match the manifest. A small ``.verified`` stamp (size, mtime, hash) lets later runs skip
re-hashing large files.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from georeg.data.manifest import Item, Manifest

CHUNK = 4 * 2**20  # 4 MiB: large enough to keep syscalls cheap, small enough to stream
DEFAULT_WORKERS = 4
USER_AGENT = "georeg-data/0.1"
#: Seconds without a byte before a read gives up. Some academic mirrors stall for over a
#: minute mid-file; a stalled read is then resumed (see DEFAULT_RETRIES).
DEFAULT_READ_TIMEOUT = 180.0
DEFAULT_RETRIES = 8
#: Backoff before retry n is min(BACKOFF_BASE * 2**n, BACKOFF_MAX) seconds.
BACKOFF_BASE = 2.0
BACKOFF_MAX = 60.0


class FetchError(RuntimeError):
    pass


class Status(StrEnum):
    CACHED = "cached"
    DOWNLOADED = "downloaded"
    RESUMED = "resumed"


@dataclass(frozen=True, slots=True)
class FetchResult:
    item_id: str
    path: Path
    sha256: str
    size: int
    status: Status


def item_path(root: Path, manifest: Manifest, item: Item) -> Path:
    """Local path of an item: ``root/<dataset>/<item id>/<file name>``.

    The version is not in the path, so freezing a draft (which bumps the version) reuses
    the files already downloaded. The checksum, not the path, ties a file to a version.
    """
    return root / manifest.name / item.id / item.filename


def _stamp_path(path: Path) -> Path:
    return path.with_name(path.name + ".verified")


def _read_stamp(path: Path) -> str | None:
    """Return the stored hash if the file has not changed since it was verified."""
    try:
        stamp = json.loads(_stamp_path(path).read_text())
        st = path.stat()
    except (OSError, ValueError):
        return None
    if stamp.get("size") == st.st_size and stamp.get("mtime_ns") == st.st_mtime_ns:
        sha = stamp.get("sha256")
        return sha if isinstance(sha, str) else None
    return None


def _write_stamp(path: Path, sha: str) -> None:
    st = path.stat()
    body = {"sha256": sha, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    _stamp_path(path).write_text(json.dumps(body))


def hash_file(path: Path) -> tuple[str, int]:
    """SHA-256 hex digest and size in bytes, read in 4 MiB chunks."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _check(item: Item, sha: str, size: int) -> None:
    if item.size is not None and size != item.size:
        raise FetchError(f"{item.id}: size {size} != expected {item.size}")
    if item.sha256 is not None and sha != item.sha256:
        raise FetchError(f"{item.id}: sha256 {sha} != expected {item.sha256}")


@dataclass(slots=True)
class _Partial:
    """A download in progress: ``<name>.part`` plus the validator that guards resuming."""

    part: Path
    validator_file: Path
    hasher: Any
    offset: int = 0

    @classmethod
    def open(cls, dest: Path, item: Item) -> _Partial:
        p = cls(
            dest.with_name(dest.name + ".part"),
            dest.with_name(dest.name + ".part.validator"),
            hashlib.sha256(),
        )
        if p.part.exists() and p.validator_file.exists():
            # Re-hash what we already have so the final hash covers the whole file.
            with p.part.open("rb") as f:
                while chunk := f.read(CHUNK):
                    p.hasher.update(chunk)
                    p.offset += len(chunk)
        too_long = item.size is not None and p.offset > item.size
        if too_long or not p.validator_file.exists():
            p.discard()  # too long, or nothing proves the remote file is unchanged
        return p

    @property
    def validator(self) -> str:
        return self.validator_file.read_text().strip()

    def discard(self) -> None:
        self.part.unlink(missing_ok=True)
        self.validator_file.unlink(missing_ok=True)
        self.hasher, self.offset = hashlib.sha256(), 0


def _verify_cached(item: Item, dest: Path) -> FetchResult | None:
    """Return the cached file if it matches the manifest; delete it if it is stale."""
    stamped = _read_stamp(dest)
    sha, size = (stamped, dest.stat().st_size) if stamped else hash_file(dest)
    try:
        _check(item, sha, size)
    except FetchError:
        # The checksum is the identity: a mismatching file is stale, not precious.
        dest.unlink()
        _stamp_path(dest).unlink(missing_ok=True)
        return None
    if not stamped:
        _write_stamp(dest, sha)
    return FetchResult(item.id, dest, sha, size, Status.CACHED)


def _stream_into(
    client: httpx.Client,
    item: Item,
    p: _Partial,
    progress: Callable[[str, int], None] | None,
) -> Status:
    """Download the rest of the file into ``p``; returns how it was obtained."""
    # If-Range: the server sends only the rest when the file is unchanged, otherwise the
    # whole new file with 200, so bytes from two versions can never be spliced together.
    resuming = p.offset > 0
    # identity: offsets count the bytes on disk, so Range must address the same bytes, not
    # those of a compressed transfer encoding.
    headers = {"Accept-Encoding": "identity"}
    if resuming:
        headers |= {"Range": f"bytes={p.offset}-", "If-Range": p.validator}
    with client.stream("GET", item.url, headers=headers) as resp:
        if resuming and resp.status_code == 416:
            p.discard()  # the server will not resume this file: start over
            return _stream_into(client, item, p, progress)
        resp.raise_for_status()
        appending = resuming and resp.status_code == 206
        if not appending:
            p.discard()
            validator = resp.headers.get("etag") or resp.headers.get("last-modified")
            if validator and not validator.startswith("W/"):  # weak ETags are not exact
                p.validator_file.write_text(validator)
        # Chunks as they arrive (not re-buffered to CHUNK), so a dropped connection loses
        # nothing already received; the file object buffers the writes.
        with p.part.open("ab" if appending else "wb", buffering=CHUNK) as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
                p.hasher.update(chunk)
                p.offset += len(chunk)
                if progress:
                    progress(item.id, len(chunk))
                if item.size is not None and p.offset > item.size:
                    raise FetchError(f"{item.id}: server sent more than {item.size} bytes")
            f.flush()
            os.fsync(f.fileno())
    return Status.RESUMED if appending else Status.DOWNLOADED


def _transient(exc: Exception) -> bool:
    """Errors worth retrying: the connection, not the request, went wrong."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code >= 500 or code == 429
    # A bad URL scheme, a malformed request or a proxy refusal fails the same way again.
    permanent = (httpx.UnsupportedProtocol, httpx.LocalProtocolError, httpx.ProxyError)
    return isinstance(exc, httpx.TransportError) and not isinstance(exc, permanent)


def _backoff(exc: Exception, attempt: int) -> float:
    """Seconds to wait before retry ``attempt``, honouring a numeric ``Retry-After``."""
    wait = min(BACKOFF_BASE * 2.0 ** min(attempt, 32), BACKOFF_MAX)  # capped: no overflow
    if isinstance(exc, httpx.HTTPStatusError):
        after = exc.response.headers.get("retry-after", "")
        if after.isdigit():
            wait = max(wait, min(float(after), BACKOFF_MAX))
    return wait


def _stream_with_retries(  # noqa: PLR0917 (private helper)
    client: httpx.Client,
    item: Item,
    p: _Partial,
    progress: Callable[[str, int], None] | None,
    retries: int,
    sleep: Callable[[float], None],
) -> Status:
    for attempt in range(retries + 1):
        try:
            # The last attempt's status: RESUMED only if it appended to bytes kept from
            # before; a 200 after a drop replaced them, so the file was downloaded anew.
            return _stream_into(client, item, p, progress)
        except (httpx.HTTPStatusError, httpx.TransportError) as exc:
            if attempt == retries or not _transient(exc):
                raise
            if not p.validator_file.exists():
                p.discard()  # no ETag or Last-Modified: resuming could splice two versions
            elif item.size is not None and p.offset == item.size:
                return Status.RESUMED  # dropped after the last byte: a Range would get 416
            sleep(_backoff(exc, attempt))
    raise AssertionError("unreachable")  # pragma: no cover


def fetch_item(
    client: httpx.Client,
    item: Item,
    dest: Path,
    progress: Callable[[str, int], None] | None = None,
    *,
    retries: int = DEFAULT_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> FetchResult:
    """Download one item to ``dest`` (resuming, retrying and verifying); idempotent.

    ``retries`` is the number of extra attempts after a transient error (0: try once).
    """
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    if dest.exists() and (cached := _verify_cached(item, dest)):
        return cached
    dest.parent.mkdir(parents=True, exist_ok=True)
    p = _Partial.open(dest, item)
    if item.size is not None and p.offset == item.size:
        status = Status.RESUMED  # interrupted after the last byte, before the rename
    else:
        status = _stream_with_retries(client, item, p, progress, retries, sleep)
    sha = p.hasher.hexdigest()
    try:
        _check(item, sha, p.offset)
    except FetchError:
        p.discard()  # corrupt: do not resume from it next time
        raise
    p.part.replace(dest)
    p.validator_file.unlink(missing_ok=True)
    _write_stamp(dest, sha)
    return FetchResult(item.id, dest, sha, p.offset, status)


def make_client(timeout: float = DEFAULT_READ_TIMEOUT) -> httpx.Client:
    """HTTP client tuned for many parallel large downloads."""
    return httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(timeout, connect=30.0),
        headers={"User-Agent": USER_AGENT},
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
    )


def fetch_manifest(
    manifest: Manifest,
    root: Path,
    *,
    only: set[str] | None = None,
    workers: int = DEFAULT_WORKERS,
    client: httpx.Client | None = None,
    progress: Callable[[str, int], None] | None = None,
    retries: int = DEFAULT_RETRIES,
) -> list[FetchResult]:
    """Fetch every item (or those in ``only``) concurrently. Raises if any fails."""
    items = [it for it in manifest.items if only is None or it.id in only]
    if only:
        unknown = only - {it.id for it in manifest.items}
        if unknown:
            raise FetchError(f"unknown item ids: {sorted(unknown)}")
    own = client is None
    http = client or make_client()
    results: list[FetchResult] = []
    errors: list[str] = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                pool.submit(
                    fetch_item, http, it, item_path(root, manifest, it), progress, retries=retries
                ): it
                for it in items
            }
            for fut in as_completed(futures):
                it = futures[fut]
                try:
                    results.append(fut.result())
                except (FetchError, httpx.HTTPError, OSError) as exc:
                    errors.append(f"{it.id}: {exc}")
    finally:
        if own:
            http.close()
    if errors:
        raise FetchError("some downloads failed:\n  " + "\n  ".join(sorted(errors)))
    return sorted(results, key=lambda r: r.item_id)
