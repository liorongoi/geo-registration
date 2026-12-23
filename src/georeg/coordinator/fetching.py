"""The ``fetch`` stage: what a mission needs from the internet or a map service, downloaded
by the coordinator once the mission is queued.

A mission may leave its heights to the online source (:mod:`georeg.connectors.online_heights`)
or its orthophoto to a saved map service (:mod:`georeg.coordinator.references`). A whole
satellite scene is thousands of map tiles, minutes of downloading: too long to hold the
page that submitted it. So the mission is queued at once, and its job's first stage
downloads them here, in the coordinator, which holds the services' passwords and the way out
to them (workers need neither). As any task it shows its progress, can be stopped, and is
taken up again after a restart.

Every image of the job has the stage, as every image waits for it. The first to run it
downloads for them all and puts the paths in the job's mission; the others then find them
there. One mission downloads at a time, on the coordinator that leads.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Callable
from typing import Final

from pydantic import ValidationError

from georeg.audit import AuditLog
from georeg.connectors.online_heights import HeightsError, OnlineHeights
from georeg.coordinator.height_source import image_area
from georeg.coordinator.references import OrthoRefusedError, References, images_bounds
from georeg.jobs.mission import FETCH, Mission
from georeg.jobs.model import Resource
from georeg.jobs.orchestrator import LeaseLostError, Orchestrator
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.jobs.worker import PermanentTaskError, TaskCancelledError, TaskContext, Worker

#: How often a download tells the queue how far it is (and hears that it was stopped).
TELL_S: Final = 2.0


class MissionFetcher:
    """Runs the queue's ``fetch`` tasks, one at a time, between :meth:`start` and
    :meth:`stop`."""

    def __init__(self, orchestrator: Orchestrator, roots: StorageRoots, refs: References,
                 online: OnlineHeights, log: AuditLog) -> None:  # fmt: skip
        self.orchestrator, self.roots, self.refs = orchestrator, roots, refs
        self.online, self.log = online, log
        #: The last job refused: why, and its images still to be told. They fail with it,
        #: rather than each try the same download again; a re-run starts from the first image,
        #: which is not among them.
        self._refused: tuple[str, str, set[str]] = ("", "", set())
        self._stop: threading.Event | None = None

    def worker(self) -> Worker:
        name = f"{socket.gethostname()}/coordinator-{os.getpid()}"
        return Worker(self.orchestrator, name, Resource.COORDINATOR, {FETCH: self.fetch},
                      audit=self.log)  # fmt: skip

    def start(self) -> None:
        if self._stop is None:
            self._stop = threading.Event()
            threading.Thread(target=self.worker().run, args=(self._stop,), name="georeg-fetch",
                             daemon=True).start()  # fmt: skip

    def stop(self) -> None:
        """Take no more tasks. A running download goes on to its end, or ends with the
        process: its lease then runs out, and the leading coordinator takes it up."""
        if self._stop is not None:
            self._stop.set()
            self._stop = None

    def fetch(self, ctx: TaskContext) -> None:
        """Download what the job's mission lacks and put it in the job's payload."""
        job_id, image = ctx.lease.job_id, ctx.lease.image
        refused, why, untold = self._refused
        if refused == job_id and image in untold:
            untold.discard(image)
            raise PermanentTaskError(why)
        try:
            mission = Mission.model_validate_json(self.orchestrator.payload(job_id))
        except ValidationError:
            raise PermanentTaskError("the job carries no mission") from None
        if mission.dem and not mission.lacks_ortho:
            return  # another image's task fetched them
        try:
            if not mission.dem:
                mission = self._with_heights(mission, ctx)
            if mission.lacks_ortho:
                mission = self._with_ortho(mission, ctx)
        except (HeightsError, OrthoRefusedError, StorageError) as exc:
            self._refused = job_id, str(exc), {u.name for u in mission.units()} - {image}
            raise PermanentTaskError(str(exc)) from None
        ctx.check()
        self.orchestrator.set_payload(ctx.lease, mission.payload())

    def _teller(self, ctx: TaskContext, what: str) -> Callable[[float], None]:
        """Tells the queue ``what`` is under way now, and how far it is at most every
        :data:`TELL_S`; ends the task once it was stopped."""
        told = -TELL_S

        def tell(share: float) -> None:
            nonlocal told
            ctx.check()
            if time.monotonic() - told < TELL_S:
                return
            told = time.monotonic()
            message = f"{what} ({share:.0%})" if share else what
            ctx.report(share, message)
            try:
                self.orchestrator.renew(ctx.lease, share, message)
            except LeaseLostError:
                ctx.cancelled.set()
                raise TaskCancelledError(ctx.lease.task_id) from None

        return tell

    def _with_heights(self, mission: Mission, ctx: TaskContext) -> Mission:
        self._teller(ctx, "fetching the heights")(0.0)
        areas = [image_area(i.path, i.rpc, self.roots) for i in mission.images]
        got = self.online.mission_dem(areas, patient=True)
        self.log.record(mission.owner, "heights.fetch", subject={"job_id": ctx.lease.job_id},
                        detail={"tiles": len(got.tiles), "downloaded": got.downloaded})  # fmt: skip
        return mission.model_copy(update={"dem": got.tiles, "geoid": got.geoid})

    def _with_ortho(self, mission: Mission, ctx: TaskContext) -> Mission:
        cid, job_id = mission.ortho_connection, ctx.lease.job_id
        assert cid is not None  # noqa: S101 (it lacks its orthophoto)
        tell = self._teller(ctx, f"fetching the orthophoto from {self.refs.connection(cid).name}")
        tell(0.0)
        bounds = images_bounds(mission.images, self.roots)
        got = self.refs.fetch(cid, mission.images, bounds, tell)
        self.refs.claim(got, job_id)
        r = got.reference
        self.log.record(mission.owner, "reference.fetch",
                        subject={"connection": cid, "job_id": job_id},
                        detail={"path": got.stored, "cached": r.cached, "level": r.level,
                                "pieces": r.pieces, "missing": r.missing,
                                "kept": not got.once})  # fmt: skip
        return mission.model_copy(update={"ortho": got.stored})
