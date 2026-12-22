"""The routes that choose where missions' heights come from when a mission names no DEM
tiles: nowhere (the user picks tiles), or online (:mod:`georeg.connectors.online_heights`).
Every signed-in user sees the choice; administrators make it, under Map services."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from georeg.audit import AuditLog
from georeg.connectors.online_heights import OnlineHeights
from georeg.settings import HeightSourceName, SettingsStore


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
