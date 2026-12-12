"""The coordinator's job API (FR-JOB-001, FR-JOB-006, FR-PRG-001 to 004; plan, Phase 2).

An HTTP front to one :class:`~georeg.jobs.orchestrator.Orchestrator`: submit a job, list
jobs and read one, pause, resume or stop a job or one of its images, re-run and delete. The
API holds no state of its own; everything lives in the queue, so several coordinators can
serve one PostgreSQL queue.

Protection (decided by Lior, 12 Dec 2026): until AD sign-in arrives in Phase 3 the API has
no authentication and listens only on the machine itself (:func:`serve` refuses any other
address). The job's owner is therefore taken from the request as given.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import json
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from georeg.jobs.model import ImageSpec, JobSpec, JobStatus, Resource, StageSpec
from georeg.jobs.orchestrator import JobStateError, Orchestrator, UnknownJobError

#: Upper bounds on one submission, so a single request cannot flood the queue.
MAX_IMAGES = 10_000
MAX_STAGES = 32
MAX_TASKS = 100_000
_NAME = r"^[\w][\w .:@+-]{0,199}$"  # a name, shown in logs and screens: no control characters


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StageIn(_Model):
    kind: Annotated[str, Field(pattern=_NAME)]
    resource: Resource
    tasks: Annotated[int, Field(ge=1, le=MAX_TASKS)] = 1


class ImageIn(_Model):
    name: Annotated[str, Field(pattern=_NAME)]
    stages: Annotated[list[StageIn], Field(min_length=1, max_length=MAX_STAGES)]


class JobIn(_Model):
    owner: Annotated[str, Field(pattern=_NAME)]
    images: Annotated[list[ImageIn], Field(min_length=1, max_length=MAX_IMAGES)]

    def spec(self) -> JobSpec:
        return JobSpec(self.owner, tuple(
            ImageSpec(i.name, tuple(StageSpec(s.kind, s.resource, s.tasks) for s in i.stages))
            for i in self.images))  # fmt: skip


def _status(s: JobStatus) -> dict[str, Any]:
    return {**dataclasses.asdict(s), "progress": s.progress}


def _json(value: object) -> Response:
    # Serialized here rather than by FastAPI's encoder, which walks every value again
    # (coordinator.list_jobs: 57 to 64 requests/s on a full queue of 500 images).
    return Response(json.dumps(value, separators=(",", ":")), media_type="application/json")


def create_app(orchestrator: Orchestrator) -> FastAPI:
    """The API over ``orchestrator``."""
    app = FastAPI(title="georeg coordinator", version="1", docs_url=None, redoc_url=None)

    @app.exception_handler(UnknownJobError)
    def _unknown(_: Request, exc: UnknownJobError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status.HTTP_404_NOT_FOUND)

    @app.exception_handler(JobStateError)
    def _conflict(_: Request, exc: JobStateError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status.HTTP_409_CONFLICT)

    # Routes are plain functions: FastAPI runs them in its thread pool, so a queue call
    # that waits on the database does not hold up the others.

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/jobs", status_code=status.HTTP_201_CREATED)
    def submit(job: JobIn) -> dict[str, str]:
        try:
            spec = job.spec()
        except ValueError as exc:  # rules the model checks itself (unique image names)
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        if sum(s.tasks for i in spec.images for s in i.stages) > MAX_TASKS:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"a job may hold at most {MAX_TASKS} tasks")  # fmt: skip
        return {"job_id": orchestrator.submit(spec)}

    @app.get("/jobs")
    def jobs() -> Response:
        return _json([_status(s) for s in orchestrator.jobs()])

    @app.get("/jobs/{job_id}")
    def job(job_id: str) -> Response:
        return _json(_status(orchestrator.status(job_id)))

    @app.post("/jobs/{job_id}/{action}", status_code=status.HTTP_204_NO_CONTENT)
    def control(
        job_id: str,
        action: Literal["pause", "resume", "stop", "rerun"],
        image: Annotated[str | None, Query()] = None,
    ) -> Response:
        if action == "rerun":
            if image is not None:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                    "a re-run applies to the whole job")  # fmt: skip
            orchestrator.rerun(job_id)
        else:
            getattr(orchestrator, action)(job_id, image)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete(job_id: str) -> Response:
        orchestrator.delete(job_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


def check_local(host: str) -> None:
    """Refuse any address but the machine's own (the API has no sign-in until Phase 3)."""
    if host == "localhost":
        return
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    if not local:
        raise ValueError(
            f"the job API has no sign-in until Phase 3, so it listens only on this machine "
            f"(127.0.0.1, ::1 or localhost), not on {host!r}"
        )


def serve(orchestrator: Orchestrator, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the API until interrupted."""
    check_local(host)
    import uvicorn  # noqa: PLC0415 (only the server needs it)

    uvicorn.run(create_app(orchestrator), host=host, port=port, log_level="info")
