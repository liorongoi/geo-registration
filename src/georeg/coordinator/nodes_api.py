"""``/admin/nodes``: the worker machines and their health, for administrators (SRS
NFR-REL-002, NFR-EFF-009; plan, Phase 5)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi import Path as PathParam

from georeg.audit import AuditLog
from georeg.coordinator.worker_tokens import MACHINE
from georeg.jobs.nodes import NodeStore


def mount_nodes(
    app: FastAPI,
    nodes: NodeStore,
    log: AuditLog,
    *,
    admin: Callable[[Request], str],
    clock: Callable[[], float] = time.time,
) -> None:
    """List the machines (each with ``online``: heard from lately) and forget one taken out
    of the fleet. ``admin`` returns the request's administrator, or raises 403."""

    @app.get("/admin/nodes")
    def node_list(request: Request) -> list[dict[str, Any]]:
        admin(request)
        now = clock()
        return [n.view(now) for n in nodes.nodes()]

    @app.delete("/admin/nodes/{machine}", status_code=status.HTTP_204_NO_CONTENT)
    def node_forget(machine: Annotated[str, PathParam(pattern=MACHINE)],
                    request: Request) -> None:  # fmt: skip
        by = admin(request)
        if not nodes.forget(machine):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no machine {machine}")
        log.record(by, "node.forgotten", subject={"machine": machine})


__all__ = ["mount_nodes"]
