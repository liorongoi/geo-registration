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
from georeg.connectors.http import ConnectorError, ServiceClient, redact
from georeg.connectors.library import (
    HIDDEN,
    ConnectionStore,
    Kept,
    SavedConnection,
    merge_hidden,
    new_id,
    public_view,
    seal,
    unseal,
)
from georeg.connectors.reference import describe_service, probe
from georeg.connectors.vault import Vault, VaultError

ConnectionId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


def check_result(saved: SavedConnection) -> dict[str, Any]:
    """The connection test as JSON: timings and the first tile, or the reason it failed
    in plain words (FR-CON-005)."""
    try:
        p = probe(saved.source, saved.test_point)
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


def _has_hidden(saved: SavedConnection) -> bool:
    """Whether any secret is sent as the :data:`HIDDEN` placeholder."""
    conn = saved.source.connection
    secrets = [getattr(conn.auth, k).get_secret_value() for k in
               ("password", "token", "client_secret") if hasattr(conn.auth, k)]  # fmt: skip
    return HIDDEN in secrets or HIDDEN in conn.add_ons.values()


def _no_hidden(saved: SavedConnection) -> None:
    """A new connection has no stored secrets to keep: refuse a hidden placeholder."""
    if _has_hidden(saved):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            "enter the password, token and add-on values")  # fmt: skip


def mount_connections(  # noqa: PLR0915 (the routes, a few statements each)
    app: FastAPI,
    store: ConnectionStore,
    vault: Vault,
    log: AuditLog,
    *,
    admin_only: Callable[[Request], None],
    is_admin: Callable[[Request], bool],
    actor: Callable[[Request], str],
) -> None:
    """Add the connection routes to ``app``."""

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
        return [{"id": k.id, "name": k.body["name"], "kind": k.body["source"]["layer"]["kind"],
                 "terms_acknowledged": k.terms_acknowledged_by is not None}
                for k in store.all()]  # fmt: skip

    @app.post("/connections", status_code=status.HTTP_201_CREATED)
    def connection_add(body: SavedConnection, request: Request) -> dict[str, Any]:
        admin_only(request)
        _no_hidden(body)
        cid, by = new_id(), actor(request)
        stored(lambda: store.add(seal(body, vault, cid), by, cid))
        log.record(by, "connection.add", subject={"connection_id": cid}, detail=_describe(body))
        return {**public_view(kept(cid)), "test": check_result(body)}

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
            new = merge_hidden(body, unseal(k.body, vault, k.id))
        except VaultError as e:
            if _has_hidden(body):  # the stored secrets are lost: they must all be entered
                raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
            new = body
        except ValueError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
        by = actor(request)
        other = str(new.source.connection.url) != k.body["source"]["connection"]["url"]
        stored(lambda: store.change(cid, seal(new, vault, cid), by, reset_terms=other))
        log.record(by, "connection.change", subject={"connection_id": cid},
                   detail=_describe(new) | {"terms_reset": other})  # fmt: skip
        return {**public_view(kept(cid)), "test": check_result(new)}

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
        result = check_result(saved)
        log.record(actor(request), "connection.test", "ok" if result["ok"] else "failed",
                   subject={"connection_id": cid})  # fmt: skip
        return result

    @app.get("/connections/{cid}/layers")
    def connection_layers(cid: ConnectionId, request: Request) -> dict[str, Any]:
        """What the service offers, to pick the layer, style and tile matrix set."""
        admin_only(request)
        saved = opened(kept(cid))
        try:
            with ServiceClient(saved.source.connection, retries=0) as client:
                return describe_service(client, saved.source.layer)
        except ConnectorError as e:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from e
