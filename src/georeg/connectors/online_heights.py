"""Heights fetched online: Copernicus DEM GLO-30 and its geoid (FR-DTM-001).

For a server with internet access and no height tiles of its own. The 1 x 1 degree tiles
under a mission's images come from the public AWS copy of GLO-30, which needs no account,
and the EGM2008 grid their heights are above comes from PROJ's data site, checked against
its SHA-256. Each file is fetched once, into a folder every worker reads, and kept.

GLO-30 has no tile where a square is all sea: there the height is 0 above the geoid, as its
publisher says, and a small tile of zeros stands in. A few countries' tiles are not public
at 30 m. Those squares look the same (no tile), but GLO-90 has them, so it is asked before
a square is taken for sea; a square that is held back is refused, never filled with zeros.
"""

from __future__ import annotations

import math
import os
import shutil
import threading
import uuid
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import numpy as np
import rasterio
from rasterio.errors import RasterioError
from rasterio.transform import from_origin

from georeg.data.fetch import USER_AGENT, FetchError, fetch_item
from georeg.data.manifest import Item, Role
from georeg.geometry.height import Bounds, check_geographic
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.parsers.raster import open_raster

#: The folder the files are kept in, under the folder for files fetched for missions.
SUBFOLDER: Final = "heights"
GLO30: Final = "https://copernicus-dem-30m.s3.amazonaws.com"
GLO90: Final = "https://copernicus-dem-90m.s3.amazonaws.com"
LICENCE: Final = (
    "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and "
    "Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA"
)
#: The same file as egm2008-25 in benchmarks/datasets/heights.toml.
GEOID: Final = Item(
    id="egm2008-25", role=Role.GEOID, url="https://cdn.proj.org/us_nga_egm08_25.tif",
    licence="public domain", source="PROJ-data CDN",
    sha256="4191d471eefebf24091b56dbc604353cb3b8cf8cc70e448bb9ae56a272bef17a", size=80_585_622,
)  # fmt: skip
#: The most tiles one mission fetches or uses (each is up to about 40 MB).
MAX_TILES: Final = 100
WORKERS: Final = 4
#: Someone is waiting for the answer: a few seconds of retries, not minutes.
RETRIES: Final = 2
#: How long a mission waits for another one's downloads.
WAIT_S: Final = 10.0
TIMEOUT: Final = httpx.Timeout(30.0, connect=10.0)
#: Added around each area, degrees: GLO-30's tiles start half a post off the whole degree.
_PAD_DEG: Final = 0.001
_SEA_POSTS_PER_DEG: Final = 120
_NOT_FOUND: Final = 404

Cell = tuple[int, int]  # the south and west edges, whole degrees
Tell = Callable[[float], None]


class HeightsError(ValueError):
    """The heights cannot be fetched: why, in words a user can act on."""


class HeightsUnreachableError(HeightsError):
    """Their site was not reached, or failed for now: it may answer later."""


def cell_name(cell: Cell) -> str:
    """``cell`` as GLO-30 names it (N32_00_E034_00)."""
    lat, lon = cell
    return (f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
            f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00")  # fmt: skip


def tile_url(cell: Cell, base: str = GLO30) -> str:
    stem = f"Copernicus_DSM_COG_{'10' if base == GLO30 else '30'}_{cell_name(cell)}_DEM"
    return f"{base}/{stem}/{stem}.tif"


def cells(areas: Iterable[Bounds]) -> list[Cell]:
    """The one-degree squares under ``areas`` (W, S, E, N degrees), sorted."""
    out: set[Cell] = set()
    for w, s, e, n in areas:
        lats = range(max(math.floor(s - _PAD_DEG), -90), min(math.floor(n + _PAD_DEG), 89) + 1)
        lons = range(max(math.floor(w - _PAD_DEG), -180), min(math.floor(e + _PAD_DEG), 179) + 1)
        if len(out) + len(lats) * len(lons) > MAX_TILES * 4:  # refused whatever overlaps
            raise _too_many()
        out |= {(lat, lon) for lat in lats for lon in lons}
    if len(out) > MAX_TILES:
        raise _too_many()
    return sorted(out)


def _too_many() -> HeightsError:
    return HeightsError(f"the images need more than {MAX_TILES} online height tiles: submit "
                        "fewer images at a time, or choose DEM tiles")  # fmt: skip


@dataclass(frozen=True, slots=True)
class Heights:
    """A mission's heights: stored paths, and how many files were downloaded for it."""

    tiles: tuple[str, ...]
    geoid: str
    downloaded: int


def client() -> httpx.Client:
    return httpx.Client(follow_redirects=True, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT})


class OnlineHeights:
    """Fetches GLO-30 tiles into ``folder()`` (a stored path every worker reads)."""

    def __init__(
        self,
        roots: StorageRoots,
        folder: Callable[[], str | None],
        *,
        connect: Callable[[], httpx.Client] = client,
        geoid: Item = GEOID,
    ) -> None:
        self._roots, self._folder, self._connect, self._geoid = roots, folder, connect, geoid
        self._lock = threading.Lock()  # one mission downloads; the next finds its files

    def plan(self, areas: Sequence[Bounds]) -> tuple[str, list[Cell]]:
        """The stored folder the tiles go to and the squares under ``areas``; HeightsError
        when they are not to be asked for. Nothing is downloaded."""
        if (stored := self._folder()) is None:
            raise HeightsError("online heights have nowhere to go yet: an administrator chooses "
                               "the folder for fetched files, under Map services")  # fmt: skip
        return stored, cells(areas)

    def mission_dem(self, areas: Sequence[Bounds], tell: Tell | None = None) -> Heights:
        """The tiles over ``areas`` (one per image) and their geoid, fetched when they are
        not here yet; HeightsError when they cannot be had. ``tell``: told the share of
        the files here (0 to 1) as they come, and what it raises ends the fetch; with it,
        another download is waited for as long as it takes, rather than :data:`WAIT_S`."""
        stored, wanted = self.plan(areas)
        try:
            base = self._roots.resolve(stored) / SUBFOLDER
            have = self._here(base, wanted)
            geoid = base / self._geoid.filename
            downloaded = 0
            if len(have) < len(wanted) or not geoid.exists():
                if not self._turn(tell):  # not all the server's threads
                    raise HeightsError("heights are being downloaded for another mission: "
                                       "try again in a minute")  # fmt: skip
                try:
                    downloaded = self._fetch(base, geoid, wanted, tell or (lambda _: None))
                finally:
                    self._lock.release()
                have = self._here(base, wanted)
            # The first tile gives the grid the others are read on: land before sea, and
            # nearest the equator first, where GLO-30's posts are closest in longitude.
            wanted.sort(key=lambda c: min(abs(c[0]), abs(c[0] + 1)))
            land = [have[c] for c in wanted if not _is_sea(have[c])]
            if not land:
                raise HeightsError("the online heights have only sea under the images: choose "
                                   "DEM tiles")  # fmt: skip
            sea = [have[c] for c in wanted if _is_sea(have[c])]
            return Heights(tuple(self._roots.store(p) for p in land + sea),
                           self._roots.store(geoid), downloaded)  # fmt: skip
        except StorageError as exc:
            raise HeightsError(str(exc)) from None
        except OSError as exc:
            why = exc.strerror or type(exc).__name__
            raise HeightsError(
                f"the online heights could not be written to {stored} ({why})"
            ) from None

    def check(self) -> str | None:
        """None when both sites answer; else what is wrong."""
        try:
            with self._connect() as http:
                for url in (f"{GLO30}/tileList.txt", self._geoid.url):
                    http.head(url).raise_for_status()
        except httpx.HTTPError as exc:
            return _plain(exc)
        return None

    def _turn(self, tell: Tell | None) -> bool:
        """Wait for the running download, if any, to end; whether it did."""
        if tell is None:
            return self._lock.acquire(timeout=WAIT_S)
        while not self._lock.acquire(timeout=1.0):
            tell(0.0)
        return True

    @staticmethod
    def _here(base: Path, wanted: Iterable[Cell]) -> dict[Cell, Path]:
        """The file kept for each of ``wanted``, where there is one."""
        found = {}
        for c in wanted:
            for path in (_tile_path(base, c), _sea_path(base, c)):
                if path.exists():
                    found[c] = path
                    break
        return found

    def _fetch(self, base: Path, geoid: Path, wanted: Sequence[Cell], tell: Tell) -> int:
        """Download what ``base`` still lacks; the number of files downloaded."""
        base.mkdir(parents=True, exist_ok=True)
        have = self._here(base, wanted)  # again: the mission waited for may have fetched some
        # Whole files are moved into place, so no worker reads half of one and a second
        # coordinator on the same folder does no harm.
        part = base / f".part-{uuid.uuid4().hex}"
        part.mkdir()
        try:
            with self._connect() as http, ThreadPoolExecutor(WORKERS) as pool:
                jobs = [pool.submit(self._get_tile, http, part, base, c)
                        for c in wanted if c not in have]  # fmt: skip
                try:
                    count = 0
                    for n, j in enumerate(as_completed(jobs), start=1):
                        count += j.result()
                        tell(n / (len(jobs) + 1))  # the geoid after them
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                # Last: a mission refused for its tiles does not wait for its 80 MB.
                if not geoid.exists():
                    _place(fetch_item(http, self._geoid, part / geoid.name, retries=RETRIES).path,
                           geoid)  # fmt: skip
                    count += 1
                return count
        except (httpx.HTTPError, FetchError) as exc:
            failed = HeightsUnreachableError if _passing(exc) else HeightsError
            raise failed(f"{_plain(exc)}: try again, or choose DEM tiles") from None
        finally:
            shutil.rmtree(part, ignore_errors=True)

    @staticmethod
    def _get_tile(http: httpx.Client, part: Path, base: Path, cell: Cell) -> bool:
        """Fetch ``cell``'s tile, or write its zeros; whether anything was downloaded."""
        dest, sea = _tile_path(base, cell), _sea_path(base, cell)
        item = Item(id=cell_name(cell), role=Role.DSM, url=tile_url(cell), licence=LICENCE,
                    source="Copernicus DEM on AWS Open Data")  # fmt: skip
        try:
            got = fetch_item(http, item, part / dest.name, retries=RETRIES)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != _NOT_FOUND:
                raise
            coarse = http.head(tile_url(cell, GLO90))
            if coarse.status_code != _NOT_FOUND:
                coarse.raise_for_status()
                raise HeightsError(f"Copernicus does not publish its 30 m heights for the square "
                                   f"{cell_name(cell)}: choose DEM tiles") from None  # fmt: skip
            _write_sea(part / sea.name, cell)
            _check_tile(part / sea.name, cell, 1 / _SEA_POSTS_PER_DEG)  # a full disk, say
            _place(part / sea.name, sea)
            return False
        _check_tile(got.path, cell)
        _place(got.path, dest)
        return True


def _tile_path(base: Path, cell: Cell) -> Path:
    return base / tile_url(cell).rsplit("/", 1)[1]


def _sea_path(base: Path, cell: Cell) -> Path:
    return base / f"sea_{cell_name(cell)}.tif"


def _is_sea(path: Path) -> bool:
    return path.name.startswith("sea_")


def _place(src: Path, dest: Path) -> None:
    try:
        os.replace(src, dest)
    except PermissionError:  # Windows: another coordinator's copy, open in a worker
        if not dest.exists():
            raise


def _write_sea(path: Path, cell: Cell) -> None:
    """Zeros over ``cell`` and one post around it, which covers the half post its
    neighbours are off by."""
    lat, lon = cell
    d = 1 / _SEA_POSTS_PER_DEG
    n = _SEA_POSTS_PER_DEG + 2
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32",
                       crs="EPSG:4326", compress="deflate",
                       transform=from_origin(lon - d, lat + 1 + d, d, d)) as dst:  # fmt: skip
        dst.write(np.zeros((1, n, n), np.float32))


def _check_tile(path: Path, cell: Cell, border: float = 0.0) -> None:
    """HeightsError unless ``path`` is a height tile over ``cell`` (a hotel's or a
    company's sign-in page also answers with success), and ``border`` degrees around it."""
    lat, lon = cell
    try:
        with open_raster(path, driver="GTiff") as src:
            check_geographic(src.crs, path.name)
            box = (lon - border, lat - border, lon + 1 + border, lat + 1 + border)
            good = np.allclose(src.bounds, box, rtol=0, atol=_PAD_DEG)
            src.read(1, window=((src.height - 1, src.height), (0, src.width)))  # its last row
    except (RasterioError, ValueError):
        good = False
    if not good:
        raise HeightsError(
            f"what was fetched for {cell_name(cell)} is not a height tile: check this server's "
            "internet access and free disk space"
        )


def _passing(exc: Exception) -> bool:
    """Whether trying later may do: the site was not reached, or failed for now."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return isinstance(exc, httpx.RequestError)


def _plain(exc: Exception) -> str:
    """What went wrong, and at which site."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{exc.request.url.host} answered {exc.response.status_code}"
    if isinstance(exc, httpx.RequestError):
        return f"{exc.request.url.host} cannot be reached from this server"
    return f"the download failed ({exc})"
