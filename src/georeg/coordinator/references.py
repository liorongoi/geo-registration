"""A mission's orthophoto from a saved map-service connection (SRS FR-CON-001, 008).

A mission may name a saved connection (``ortho_connection``) instead of an orthophoto file.
The coordinator fetches the images' area from it as the job's first stage
(:mod:`georeg.coordinator.fetching`; Lior, 14 Dec: the service's passwords stay on the
coordinator, and workers need no route to the service), as a COG in the reference folder
(``serve --reference-cache``), and queues the mission with that file as its orthophoto.
Without ``--reference-cache``, an administrator chooses the folder in the app
(:attr:`georeg.settings.Settings.reference_folder`).

The area is the images' outlines with a margin, at the finest image's ground pixel size:
a WMTS or XYZ service gives the level closest to it that is not coarser (Lior, 14 Dec), a
WMS or ArcGIS service that size. A connection whose terms allow caching (FR-CON-008) keeps
the file under a name made from the request, so the same area is fetched once. One that
does not gets a file of its own under ``once/``, removed once its job is deleted (a job
that ended can be re-run, and needs it).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import re
import shutil
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from rasterio._err import CPLE_BaseError
from rasterio.errors import RasterioError

from georeg.connectors.http import ConnectorError, Progress, UnreachableError
from georeg.connectors.inside import Networks
from georeg.connectors.library import ConnectionStore, SavedConnection, unseal
from georeg.connectors.online_heights import SUBFOLDER as HEIGHTS
from georeg.connectors.reference import Area, Reference, fetch_reference
from georeg.connectors.vault import Vault, VaultError
from georeg.coordinator.basemap_reference import SATELLITE_ID
from georeg.coordinator.footprints import footprints
from georeg.geometry.rpc import gsd_m
from georeg.jobs.mission import MissionImage
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.parsers.rpc import open_image, read_rpc
from georeg.parsers.rpc_write import read_rpc_file

#: Degrees around the images' outlines: their edges, with room for their errors (about 1 km;
#: Lior, 14 Dec).
MARGIN_DEG: Final = 0.01
#: Where a connection that may not be cached puts its files, under the reference folder.
ONCE: Final = "once"
#: An uncached file no job claimed (its submission failed) is removed after this long.
UNCLAIMED_S: Final = 3600.0
#: A half-made download untouched for this long is no running one's.
PART_S: Final = 86400.0
#: With a queue in memory, a job another server of this account may still run is unknown
#: here: its file is taken for left over only after this long.
ELSEWHERE_S: Final = 7 * 86400.0

_ONCE_NAME: Final = re.compile(r"[0-9a-f]{32}")
_log = logging.getLogger(__name__)

Bounds = tuple[float, float, float, float]


class OrthoRefusedError(ValueError):
    """The orthophoto cannot be fetched: why, in words a user can act on. ``passing``: its
    service was not reached, or failed for now, and may answer later."""

    passing = False


def images_bounds(images: Sequence[MissionImage], roots: StorageRoots) -> Bounds:
    """The box around the images' outlines, with :data:`MARGIN_DEG`, kept on the globe."""
    rings = footprints({i.path: roots.resolve(i.path) for i in images})
    if bad := [f"{p}: {r}" for p, r in rings.items() if isinstance(r, str)]:
        raise OrthoRefusedError("no outline for " + "; ".join(bad[:50]))
    pts = [pt for r in rings.values() if not isinstance(r, str) for pt in r]
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    if max(lons) - min(lons) > 180.0 or max(lons) > 180.0:
        raise OrthoRefusedError("the images cross the antimeridian: name the files")
    m = MARGIN_DEG
    return (max(min(lons) - m, -180.0), max(min(lats) - m, -90.0),
            min(max(lons) + m, 180.0), min(max(lats) + m, 90.0))  # fmt: skip


def finest_gsd(images: Sequence[MissionImage], roots: StorageRoots) -> float:
    """The smallest ground pixel, in metres, of the images (from their RPCs)."""
    sizes = []
    for i in images:
        try:
            if i.rpc is not None:
                model = read_rpc_file(roots.resolve(i.rpc))
            else:
                with open_image(roots.resolve(i.path)) as src:
                    model = read_rpc(roots.resolve(i.path), src)
            sizes.append(gsd_m(model, model.height_off))
        except (ValueError, OSError, RasterioError, CPLE_BaseError):
            raise OrthoRefusedError(f"{i.path}: no ground pixel size from its RPC") from None
    gsd = min(sizes)
    if not math.isfinite(gsd) or gsd <= 0:
        raise OrthoRefusedError("the images' ground pixel size cannot be worked out")
    return gsd


@dataclass(frozen=True, slots=True)
class Fetched:
    """A fetched orthophoto: its stored path, and what the audit log keeps."""

    stored: str
    reference: Reference
    #: Removed when the job ends (the connection's terms forbid keeping it).
    once: bool


class References:
    """Fetches missions' orthophotos from saved connections into ``folder`` (a stored
    path every worker reads), or refuses when no folder is set up; services only on the
    ``site`` networks, when given (restricted mode). ``chosen`` gives the folder chosen in
    the app, used when ``folder`` is None, and ``past`` those chosen before it.
    ``basemaps``: the site uses the online basemaps, the satellite one as an orthophoto too.
    ``own_jobs_only``: the queue knows only this process's jobs (it is in memory)."""

    def __init__(
        self,
        store: ConnectionStore,
        vault: Vault,
        roots: StorageRoots,
        folder: str | None,
        *,
        chosen: Callable[[], str | None] = lambda: None,
        past: Callable[[], Iterable[str]] = tuple,
        site: Networks | None = None,
        basemaps: bool = True,
        own_jobs_only: bool = False,
        fetch: Callable[..., Reference] | None = None,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.store, self.vault, self.roots = store, vault, roots
        self.fixed, self._chosen, self._past = folder, chosen, past
        self._fetch = fetch or functools.partial(fetch_reference, site=site)
        self.wall, self.basemaps = wall, basemaps
        self._claimed: set[str] | None = set() if own_jobs_only else None

    @property
    def folder(self) -> str | None:
        """The stored folder orthophotos are fetched into now, if one is set up."""
        return self._chosen() if self.fixed is None else self.fixed

    def check_folder(self, stored: str) -> None:
        """:class:`OrthoRefusedError` when the coordinator cannot write in ``stored``."""
        try:
            probe = self.roots.resolve(stored) / f".georeg-{uuid.uuid4().hex}"
            try:
                probe.touch(exist_ok=False)
            finally:
                with contextlib.suppress(OSError):
                    probe.unlink(missing_ok=True)
        except StorageError as exc:
            raise OrthoRefusedError(str(exc)) from None
        except OSError:
            raise OrthoRefusedError(f"the coordinator cannot write to {stored}") from None

    def connection(self, cid: str) -> SavedConnection:
        """Saved connection ``cid``, when a mission may use it."""
        return self.usable(cid)[0]

    def usable(self, cid: str) -> tuple[SavedConnection, float]:
        """:meth:`connection`, and when it was last changed."""
        kept = self.store.get(cid)
        if cid == SATELLITE_ID and not self.basemaps:
            raise OrthoRefusedError("this server's online basemaps are off")
        if kept is None:
            raise OrthoRefusedError(f"no saved connection {cid}")
        if kept.terms_acknowledged_by is None:
            raise OrthoRefusedError(f"an administrator has not yet acknowledged the terms of "
                                   f"{kept.body['name']}")  # fmt: skip
        try:
            return unseal(kept.body, self.vault, kept.id), kept.changed_at
        except VaultError as exc:
            raise OrthoRefusedError(str(exc)) from None

    def plan(
        self, cid: str, images: Sequence[MissionImage], bounds: Callable[[], Bounds]
    ) -> tuple[str, SavedConnection, Area]:
        """The stored folder, the connection and the area a fetch over ``bounds()`` (around
        ``images``) from connection ``cid`` takes; :class:`OrthoRefusedError` when it is not
        to be made. Nothing is downloaded."""
        if (stored := self.folder) is None:
            raise OrthoRefusedError("map services cannot give a mission's orthophoto yet: an "
                                    "administrator chooses the folder it is fetched to, "
                                    "under Map services (or serve --reference-cache)")  # fmt: skip
        saved = self.connection(cid)
        return stored, saved, Area(*bounds(), finest_gsd(images, self.roots))

    def fetch(self, cid: str, images: Sequence[MissionImage], bounds: Bounds,
              progress: Progress = lambda _: None) -> Fetched:  # fmt: skip
        """The orthophoto over ``bounds`` (around ``images``) from connection ``cid``;
        ``progress`` as :func:`~georeg.connectors.reference.fetch_reference`'s."""
        stored, saved, area = self.plan(cid, images, lambda: bounds)
        base = self.roots.resolve(stored)
        once = not saved.cache_allowed
        folder = base / ONCE / uuid.uuid4().hex if once else base / "services" / cid
        try:
            ref = self._fetch(saved.source, area, folder, progress=progress)
        except (ConnectorError, ValueError) as exc:
            failed = OrthoRefusedError(f"{saved.name}: {exc}")
            failed.passing = isinstance(exc, UnreachableError)
            raise failed from None
        except (OSError, RasterioError, CPLE_BaseError) as exc:  # the folder: full, say
            _log.exception("orthophoto from %s not written", cid)
            raise OrthoRefusedError(
                f"{saved.name}: the orthophoto could not be written ({type(exc).__name__})"
            ) from None
        return Fetched(self.roots.store(ref.path), ref, once)

    def drop(self, fetched: Fetched) -> None:
        """Remove an uncached file whose job went away while it was fetched."""
        if fetched.once:
            shutil.rmtree(self.roots.resolve(fetched.stored).parent, ignore_errors=True)

    def _folders(self) -> set[str]:
        """The stored folders orthophotos are, or were, fetched into."""
        return {f for f in (self.folder, *self._past()) if f is not None}

    def sweep_parts(self) -> None:
        """Remove what downloads cut off with their process left half made, once it is
        :data:`PART_S` old: they can be gigabytes. (Those under ``once/``: :meth:`sweep`.)"""
        old = self.wall() - PART_S
        for stored in self._folders():
            with contextlib.suppress(OSError, StorageError):
                base = self.roots.resolve(stored)
                for part in (*base.glob("services/*/.ref-*.part.tif"),
                             *base.glob(f"{HEIGHTS}/.part-*")):  # fmt: skip
                    if part.is_symlink() or part.stat().st_mtime > old:
                        continue
                    if part.is_dir():
                        shutil.rmtree(part, ignore_errors=True)
                    else:
                        part.unlink(missing_ok=True)

    def claim(self, fetched: Fetched, job_id: str) -> None:
        """Mark an uncached file as ``job_id``'s, so :meth:`sweep` removes it once that
        job has ended."""
        if fetched.once:
            if self._claimed is not None:
                self._claimed.add(job_id)
            path = self.roots.resolve(fetched.stored)
            try:
                (path.parent / "job").write_text(job_id, encoding="ascii")
            except OSError:  # the job is queued: the file stays until removed by hand
                _log.exception("orthophoto %s: not marked as job %s's", fetched.stored, job_id)

    def sweep(self, gone: Callable[[str], bool]) -> int:
        """Remove the uncached files whose job is deleted (``gone(job_id)``: a job that
        ended can still be re-run), and those no job claimed within :data:`UNCLAIMED_S`;
        the number removed."""
        removed = 0
        folders: list[Path] = []
        # Also in the folders used before: their files stay there.
        for stored in self._folders():
            with contextlib.suppress(OSError, StorageError):  # none yet, or its root is gone
                folders.extend((self.roots.resolve(stored) / ONCE).iterdir())
        for d in folders:
            # Only folders the fetch made (named by :meth:`fetch`), never a link followed: the
            # folder may be one that holds other files.
            if d.is_symlink() or not _ONCE_NAME.fullmatch(d.name):
                continue
            try:
                job = (d / "job").read_text(encoding="ascii").strip()
            except OSError:
                job = None
            try:
                age = self.wall() - d.stat().st_mtime
                if job is None or not job:
                    stale = age > UNCLAIMED_S
                elif self._claimed is not None and job not in self._claimed:
                    stale = age > ELSEWHERE_S
                else:
                    stale = gone(job)
                if stale:
                    for f in d.iterdir():
                        f.unlink(missing_ok=True)
                    d.rmdir()
                    removed += 1
            except OSError:
                continue  # in use or gone: the next sweep tries again
        return removed
