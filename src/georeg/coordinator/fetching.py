"""The ``fetch`` stage: what a mission needs from the internet or a map service, downloaded
by the coordinator once the mission is queued.

A mission may leave its heights to the online source (:mod:`georeg.connectors.online_heights`)
or its orthophoto to a saved map service (:mod:`georeg.coordinator.references`). A whole
satellite scene is thousands of map tiles, minutes of downloading: too long to hold the
page that submitted it. So the mission is queued at once, and its job's first stage
downloads them here, in the coordinator, which holds the services' passwords and the way out
to them (workers need neither). As any task it shows its progress, can be stopped, and is
taken up again after a restart.

A job downloads while it is queued, and takes a place among the running ones only once its
files are here, so missions that wait for downloads do not hold up one that is ready.

Every image of the job has the stage, as every image waits for it. The first to run it
downloads for them all and puts the paths in the job's mission; the others then find them
there. One mission downloads at a time, on the coordinator that leads.
"""

from __future__ import annotations

import os
import socket
import threading
from collections.abc import Callable
from typing import Final

from pydantic import ValidationError

from georeg.audit import AuditLog
from georeg.connectors.http import Progress
from georeg.connectors.online_heights import HeightsError, OnlineHeights
from georeg.coordinator.height_source import fetch_heights
from georeg.coordinator.references import (
    Fetched,
    OrthoRefusedError,
    References,
    images_bounds,
)
from georeg.jobs.memory import MAX_ATTEMPTS
from georeg.jobs.mission import FETCH, Ground, Mission
from georeg.jobs.model import Resource
from georeg.jobs.orchestrator import LeaseLostError, Orchestrator
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.jobs.worker import PermanentTaskError, TaskCancelledError, TaskContext, Worker

#: How often a download tells the queue how far it is (and hears that it was stopped).
TELL_S: Final = 2.0


#: How long a try waits, once a site was not reached, before the queue tries again.
RETRY_S: Final = 20.0
#: How long :meth:`MissionFetcher.stop` waits for a running download to end.
STOP_S: Final = 10.0


def _fetched(now: str, mission: Mission) -> str:
    """The job's payload ``now`` with what was downloaded for ``mission``: in a job that
    grows, its one image's own ground, as others may have joined the job meanwhile."""
    if not mission.grows:
        return mission.payload()
    image, whole = mission.images[0], Mission.model_validate_json(now)
    ground = Ground(dem=() if whole.dem else mission.dem,
                    geoid=None if whole.dem else mission.geoid,
                    ortho=None if whole.ortho else mission.ortho)  # fmt: skip
    return whole.with_ground(image.name, ground).payload()


class MissionFetcher:
    """Runs the queue's ``fetch`` tasks, one at a time, between :meth:`start` and
    :meth:`stop`. ``heights_on``: whether the online heights may be asked now (they may
    have been turned off since the mission was queued)."""

    def __init__(self, orchestrator: Orchestrator, roots: StorageRoots, refs: References,
                 online: OnlineHeights, log: AuditLog, *,
                 heights_on: Callable[[], bool]) -> None:  # fmt: skip
        self.orchestrator, self.roots, self.refs = orchestrator, roots, refs
        self.online, self.log, self.heights_on = online, log, heights_on
        #: The last job whose downloads are all there: its other images need not read a
        #: mission of thousands of images each to find so.
        self._fetched = ""
        #: The last job refused: why, and its images still to be told. They fail with it,
        #: rather than each try the same download again.
        self._refused: tuple[str, str, set[str]] = ("", "", set())
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None

    def worker(self) -> Worker:
        name = f"{socket.gethostname()}/coordinator-{os.getpid()}"
        return Worker(self.orchestrator, name, Resource.COORDINATOR, {FETCH: self.fetch},
                      audit=self.log, beat_s=TELL_S)  # fmt: skip

    def start(self) -> None:
        if self._thread is None:
            self._closing = closing = threading.Event()

            def run() -> None:
                self.refs.sweep_parts()
                self.worker().run(closing)

            self._thread = threading.Thread(target=run, name="georeg-fetch", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Take no more tasks, and end the running download: it goes back to the queue."""
        self._closing.set()
        if self._thread is not None:
            self._thread.join(timeout=STOP_S)
            self._thread = None

    def fetch(self, ctx: TaskContext) -> None:
        """Download what the job's mission lacks and put it in the job's payload."""
        job_id, image = ctx.lease.job_id, ctx.lease.image
        if job_id == self._fetched:
            return
        refused, why, untold = self._refused
        if refused == job_id and image in untold:
            untold.discard(image)
            raise PermanentTaskError(why)
        try:
            mission = Mission.model_validate_json(self.orchestrator.payload(job_id))
        except ValidationError:
            raise PermanentTaskError("the job carries no mission") from None
        if mission.grows:  # each image has its own ground
            mission = mission.alone(image)
        if mission.to_fetch:
            try:
                self._download(mission, ctx)
            except (HeightsError, OrthoRefusedError, StorageError) as exc:
                if getattr(exc, "passing", False) and ctx.lease.attempt < MAX_ATTEMPTS:
                    self._closing.wait(RETRY_S)
                    raise
                if not mission.grows:
                    untold = {u.name for u in mission.units()} - {image}
                    self._refused = job_id, str(exc), untold
                raise PermanentTaskError(str(exc)) from None
        if mission.grows:
            return
        # A re-run after a refusal not all its images were told of starts clean.
        self._fetched, self._refused = job_id, ("", "", set())

    def _download(self, mission: Mission, ctx: TaskContext) -> None:
        got: Fetched | None = None
        if not mission.dem:
            mission = self._with_heights(mission, ctx)
        if mission.lacks_ortho:
            mission, got = self._with_ortho(mission, ctx)
        try:
            self.orchestrator.change_payload(ctx.lease, lambda now: _fetched(now, mission))
        except LeaseLostError:
            if got is not None:  # no one else knows of the file
                self.refs.drop(got)
            ctx.cancelled.set()
            raise TaskCancelledError(ctx.lease.task_id) from None

    def _teller(self, ctx: TaskContext, what: str) -> Progress:
        """Reports ``what`` is under way and how far it is, for the worker's heartbeat to
        send; ends the task once it was stopped, or this fetcher was."""

        def tell(share: float) -> None:
            ctx.check()
            if self._closing.is_set():
                raise TaskCancelledError(ctx.lease.task_id)
            ctx.report(share, f"{what} ({share:.0%})" if share else what)

        return tell

    def _with_heights(self, mission: Mission, ctx: TaskContext) -> Mission:
        if not self.heights_on():
            raise HeightsError("the online heights were turned off: choose DEM tiles")
        tell = self._teller(ctx, "fetching the heights")
        tell(0.0)
        got = fetch_heights(self.online, self.roots, self.log, mission.owner,
                            [(i.path, i.rpc) for i in mission.images],
                            job_id=ctx.lease.job_id, tell=tell)  # fmt: skip
        return mission.model_copy(update={"dem": got.tiles, "geoid": got.geoid})

    def _with_ortho(self, mission: Mission, ctx: TaskContext) -> tuple[Mission, Fetched]:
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
        return mission.model_copy(update={"ortho": got.stored}), got
