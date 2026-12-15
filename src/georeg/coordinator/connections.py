"""The connection routes (SRS FR-CON-002 to 007): administrators save, change, test and
remove map-service connections; every signed-in user sees their names.

Secrets never leave in a response: a connection is shown by
:func:`~georeg.connectors.library.public_view`, and the audit log names a connection by
its name, kind and URL without its query.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Path, Request, status

from georeg.audit import AuditLog
from georeg.connectors.http import Connection, ConnectorError, ServiceClient, redact
from georeg.connectors.inside import Networks, transport
from georeg.connectors.library import (
    ConnectionStore,
    Kept,
    SavedConnection,
    has_hidden,
    merge_hidden,
    new_id,
    public_view,
    same_service,
    seal,
    unseal,
)
from georeg.connectors.reference import describe_service, probe
from georeg.connectors.vault import Vault, VaultError

ConnectionId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


def check_result(saved: SavedConnection, site: Networks | None = None) -> dict[str, Any]:
    """The connection test as JSON: timings and the first tile, or the reason it failed
    in plain words (FR-CON-005); the service only on ``site``, when given."""
    try:
        p = probe(saved.source, saved.test_point, site=site)
    except ConnectorError as e:
        return {"ok": False, "error": str(e)}
    return {
        "ok": True,
        "open_ms": round(p.open_ms, 1),
        "tile_ms": round(p.tile_ms, 1),
        "level": p.level,
        "point": p.point,
        "first_tile_png": base64.b64encode(p.png).decode("ascii") if p.png else None,
        "quota_remaining": p.quota_remaining,
    }


def _describe(saved: SavedConnection) -> dict[str, object]:
    """What the audit log keeps about a connection: nothing secret."""
    return {"name": saved.name, "kind": saved.source.layer.kind,
            "url": redact(saved.source.connection.url)}  # fmt: skip


def user_view(kept: Kept) -> dict[str, Any]:
    """A saved connection as a user who is not an administrator sees it: no address, no
    sign-in."""
    return {"id": kept.id, "name": kept.body["name"],
            "kind": kept.body["source"]["layer"]["kind"],
            "terms_acknowledged": kept.terms_acknowledged_by is not None}  # fmt: skip


def mount_connections(  # noqa: PLR0915 (the routes, a few statements each)
    app: FastAPI,
    store: ConnectionStore,
    vault: Vault,
    log: AuditLog,
    *,
    admin_only: Callable[[Request], None],
    is_admin: Callable[[Request], bool],
    actor: Callable[[Request], str],
    site: Networks | None = None,
) -> None:
    """Add the connection routes to ``app``; services reached only on ``site``, when
    given (restricted mode)."""

    def kept(cid: str) -> Kept:
        if (k := store.get(cid)) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no connection {cid}")
        return k

    def opened(k: Kept) -> SavedConnection:
        try:
            return unseal(k.body, vault, k.id)
        except VaultError as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e

    def stored(fn: Callable[[], object]) -> None:
        try:
            fn()
        except ValueError as e:  # a name taken, or the store full
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e

    @app.get("/connections")
    def connection_list(request: Request) -> list[dict[str, Any]]:
        if is_admin(request):
            return [public_view(k) for k in store.all()]
        return [user_view(k) for k in store.all()]

    @app.post("/connections", status_code=status.HTTP_201_CREATED)
    def connection_add(body: SavedConnection, request: Request) -> dict[str, Any]:
        admin_only(request)
        if has_hidden(body.source.connection):  # a new connection has nothing stored
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                "enter the password, token and add-on values")  # fmt: skip
        cid, by = new_id(), actor(request)
        stored(lambda: store.add(seal(body, vault, cid), by, cid))
        log.record(by, "connection.add", subject={"connection_id": cid}, detail=_describe(body))
        return {**public_view(kept(cid)), "test": check_result(body, site)}

    @app.get("/connections/{cid}")
    def connection_get(cid: ConnectionId, request: Request) -> dict[str, Any]:
        admin_only(request)
        return public_view(kept(cid))

    @app.put("/connections/{cid}")
    def connection_change(cid: ConnectionId, body: SavedConnection,
                          request: Request) -> dict[str, Any]:  # fmt: skip
        admin_only(request)
        k = kept(cid)
        try:
            old: SavedConnection | None = unseal(k.body, vault, k.id)
        except VaultError as e:  # the stored secrets are lost: they must all be entered
            if has_hidden(body.source.connection):
                raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
            old = None
        try:
            new = body if old is None else merge_hidden(body, old)
        except ValueError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
        by = actor(request)
        stored_conn = k.body["source"]["connection"]
        signed = stored_conn.get("signed_origins", ())
        before = Connection.model_validate({"url": stored_conn["url"], "signed_origins": signed})
        other = not same_service(new.source.connection, before)
        stored(lambda: store.change(cid, seal(new, vault, cid), by, reset_terms=other))
        log.record(by, "connection.change", subject={"connection_id": cid},
                   detail=_describe(new) | {"terms_reset": other})  # fmt: skip
        # Tested again only when the service or layer changed (not for a new name).
        tested = old is None or new.source != old.source
        return {**public_view(kept(cid)), "test": check_result(new, site) if tested else None}

    @app.delete("/connections/{cid}", status_code=status.HTTP_204_NO_CONTENT)
    def connection_remove(cid: ConnectionId, request: Request) -> None:
        admin_only(request)
        name = kept(cid).body["name"]
        if not store.remove(cid):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no connection {cid}")
        log.record(actor(request), "connection.remove", subject={"connection_id": cid},
                   detail={"name": name})  # fmt: skip

    @app.post("/connections/{cid}/acknowledge-terms")
    def connection_acknowledge(cid: ConnectionId, request: Request) -> dict[str, Any]:
        admin_only(request)
        by = actor(request)
        if not store.acknowledge(cid, by):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no connection {cid}")
        log.record(by, "connection.acknowledge_terms", subject={"connection_id": cid})
        return public_view(kept(cid))

    @app.post("/connections/{cid}/test")
    def connection_test(cid: ConnectionId, request: Request) -> dict[str, Any]:
        admin_only(request)
        saved = opened(kept(cid))
        result = check_result(saved, site)
        log.record(actor(request), "connection.test", "ok" if result["ok"] else "failed",
                   subject={"connection_id": cid})  # fmt: skip
        return result

    @app.get("/connections/{cid}/layers")
    def connection_layers(cid: ConnectionId, request: Request) -> dict[str, Any]:
        """What the service offers, to pick the layer, style and tile matrix set."""
        admin_only(request)
        saved = opened(kept(cid))
        try:
            conn = saved.source.connection
            with ServiceClient(conn, retries=0, transport=transport(conn, site)) as client:
                return describe_service(client, saved.source.layer)
        except ConnectorError as e:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from e
