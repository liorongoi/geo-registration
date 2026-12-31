"""The routes that choose where missions' heights come from when a mission names no DEM
tiles: nowhere (the user picks tiles), or online (:mod:`georeg.connectors.online_heights`).
Every signed-in user sees the choice; administrators make it, under Map services."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Final

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict
from rasterio._err import CPLE_BaseError
from rasterio.errors import RasterioError

from georeg.audit import AuditLog
from georeg.connectors.http import Progress
from georeg.connectors.online_heights import Heights, HeightsError, OnlineHeights
from georeg.gcp_proposals import footprint_box
from georeg.geometry.height import Bounds
from georeg.jobs.storage import StorageRoots
from georeg.parsers.rpc import open_image, read_rpc
from georeg.parsers.rpc_write import read_rpc_file
from georeg.settings import HeightSourceName, SettingsStore

#: Around an image's outline, as a share of its size: more than the worker's own margin.
_MARGIN: Final = 0.06


def image_area(image: str, rpc: str | None, roots: StorageRoots) -> Bounds:
    """The box (W, S, E, N degrees) ``image`` (a stored path, as ``rpc``, when its RPC is
    not its own) can see over its RPC's height range, with
    room to spare: what its worker reads the heights over
    (:func:`georeg.pipeline.footprint_bounds`) lies inside it."""
    path = roots.resolve(image)
    try:
        with open_image(path) as src:
            size = (src.height, src.width)
            model = read_rpc(path, src) if rpc is None else read_rpc_file(
                roots.resolve(rpc))  # fmt: skip
        w, s, e, n = footprint_box(model, size)
    except ValueError as exc:  # its messages name files, not folders
        raise HeightsError(f"{image}: {exc}: choose DEM tiles") from None
    except (OSError, RasterioError, CPLE_BaseError):
        raise HeightsError(f"{image}: cannot be read, so its heights cannot be fetched") from None
    x, y = _MARGIN * (e - w), _MARGIN * (n - s)
    return w - x, s - y, e + x, n + y


def fetch_heights(
    online: OnlineHeights,
    roots: StorageRoots,
    log: AuditLog,
    owner: str,
    images: Iterable[tuple[str, str | None]],
    *,
    job_id: str | None = None,
    tell: Progress | None = None,
) -> Heights:
    """The online heights over ``images`` (each its stored path and its RPC's, if apart),
    downloaded for ``owner`` (for ``job_id``) and logged; HeightsError when they cannot be
    had. ``tell`` as :meth:`OnlineHeights.mission_dem`'s."""
    got = online.mission_dem([image_area(i, rpc, roots) for i, rpc in images], tell)
    log.record(owner, "heights.fetch", subject=None if job_id is None else {"job_id": job_id},
               detail={"tiles": len(got.tiles), "downloaded": got.downloaded})  # fmt: skip
    return got


class HeightSourceIn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: HeightSourceName | None


def mount_height_source(
    app: FastAPI,
    online: OnlineHeights,
    log: AuditLog,
    *,
    settings: SettingsStore,
    offered: bool,
    admin_only: Callable[[Request], None],
    actor: Callable[[Request], str],
) -> None:
    """Add the routes. ``offered``: whether this server may reach the internet at all (not
    in restricted mode)."""

    @app.get("/height-source")
    def height_source() -> dict[str, Any]:
        return {"source": settings.get().height_source if offered else None, "offered": offered}

    @app.put("/height-source")
    def height_source_change(body: HeightSourceIn, request: Request) -> dict[str, Any]:
        """Change it; ``problem`` says why the online source does not answer now, if so
        (the choice is kept: the server may be offline for the moment)."""
        admin_only(request)
        if body.source is not None and not offered:
            raise HTTPException(status.HTTP_409_CONFLICT,
                                "restricted mode makes no outbound connections: online "
                                "heights are off")  # fmt: skip
        now, by = settings.get(), actor(request)
        if body.source != now.height_source:
            settings.put(now.model_copy(update={"height_source": body.source}), by)
            log.record(by, "settings.change", detail={
                "height_source": {"from": now.height_source, "to": body.source}})  # fmt: skip
        return {**height_source(), "problem": online.check() if body.source else None}
