"""The routes that choose where missions' heights come from when a mission names no DEM
tiles: nowhere (the user picks tiles), or online (:mod:`georeg.connectors.online_heights`).
Every signed-in user sees the choice; administrators make it, under Map services."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict
from rasterio._err import CPLE_BaseError
from rasterio.errors import RasterioError

from georeg.audit import AuditLog
from georeg.connectors.online_heights import HeightsError, OnlineHeights
from georeg.geometry.height import Bounds
from georeg.geometry.rpc import corners_to_ground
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
        h, dh = model.height_off, model.height_scale
        lon, lat = corners_to_ground(model, size, [h - dh, h + dh], edges=True)
    except (ValueError, OSError, RasterioError, CPLE_BaseError):
        raise HeightsError(f"{image}: no outline from its RPC, so its heights cannot be "
                           "fetched") from None  # fmt: skip
    x, y = (_MARGIN * float(np.ptp(v)) for v in (lon, lat))
    return (float(lon.min()) - x, float(lat.min()) - y,
            float(lon.max()) + x, float(lat.max()) + y)  # fmt: skip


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
