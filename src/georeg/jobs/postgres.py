"""The persistent job queue: :class:`georeg.jobs.orchestrator.Orchestrator` on PostgreSQL.

The queue and job state live in the database, so they survive a restart of the
coordinator or of any node (FR-JOB-007): a new orchestrator on the same schema carries on
where the last one stopped, and leases held by workers on lost nodes run out and are
queued again. It keeps the same rules as the in-memory reference implementation and
passes the same contract tests.

Every change runs in one transaction under one advisory lock, so the rules (strict order,
admission, stage order) hold with several coordinators or worker processes on one
database. A claim is a few indexed statements (about a millisecond), far below a task's
time. Lease times are on the database's clock, shared by every coordinator, unless a
``clock`` is given (tests).

The driver is pg8000 (BSD licence, pure Python), connected through ``connect``, one
connection per thread.
"""

from __future__ import annotations

import dataclasses
import math
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Final

import pg8000.native

from georeg.jobs.memory import LEASE_S, MAX_ADMITTED, MAX_ATTEMPTS
from georeg.jobs.model import (
    IMAGE_ENDED,
    JOB_ACTIVE,
    SPARE_AFTER,
    SPARE_MIN_DONE,
    SPARE_MIN_S,
    WAITING_FOR_JOB,
    Ask,
    ImageSpec,
    ImageState,
    ImageStatus,
    JobSpec,
    JobState,
    JobStatus,
    Lease,
    Question,
    QuestionState,
    QueueStats,
    Resource,
    TaskState,
    added,
    check_payload,
    check_size,
    check_worker_resource,
    machine_of,
)
from georeg.jobs.orchestrator import JobStateError, LeaseLostError, UnknownJobError
from georeg.textfile import first_line

#: Lower-case SQL names; PostgreSQL keeps names starting pg_ for itself.
_SCHEMA_NAME: Final = re.compile(r"(?!pg_)[a-z_][a-z0-9_]{0,62}")
_ACTIVE: Final = tuple(s.value for s in JOB_ACTIVE)
_LOCK_AND_NOW: Final = (
    "SELECT pg_advisory_xact_lock(hashtext(:k)), extract(epoch FROM clock_timestamp())"
)
_READ: Final = "START TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
_NOW: Final = "SELECT CAST(:k AS text), extract(epoch FROM clock_timestamp())"
_ENDED: Final = tuple(s.value for s in IMAGE_ENDED)
#: Ready order is ready_seq: a stage's tasks get nextval * 10^6 plus their index, so they go
#: in index order, and a task queued again gets a later nextval * 10^6, at the back.

_DDL: Final = """
CREATE SCHEMA IF NOT EXISTS {s};
CREATE SEQUENCE IF NOT EXISTS {s}.job_seq;
CREATE SEQUENCE IF NOT EXISTS {s}.ready_seq;
CREATE TABLE IF NOT EXISTS {s}.jobs (
    id text PRIMARY KEY,
    owner text NOT NULL,
    seq bigint NOT NULL,
    submitted_at double precision NOT NULL,
    state text NOT NULL,
    paused boolean NOT NULL DEFAULT false,
    payload text NOT NULL DEFAULT ''
);
ALTER TABLE {s}.jobs ADD COLUMN IF NOT EXISTS payload text NOT NULL DEFAULT '';
-- When an ended job was queued again, if it was, and whether images were added to it.
ALTER TABLE {s}.jobs ADD COLUMN IF NOT EXISTS queued_at double precision;
ALTER TABLE {s}.jobs ADD COLUMN IF NOT EXISTS grown boolean NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS jobs_active ON {s}.jobs (seq) WHERE state IN ('queued', 'running',
    'paused');
CREATE TABLE IF NOT EXISTS {s}.job_events (
    job_id text NOT NULL REFERENCES {s}.jobs ON DELETE CASCADE,
    n bigserial,
    event text NOT NULL,
    PRIMARY KEY (job_id, n)
);
CREATE TABLE IF NOT EXISTS {s}.images (
    job_id text NOT NULL REFERENCES {s}.jobs ON DELETE CASCADE,
    idx integer NOT NULL,
    name text NOT NULL,
    n_stages integer NOT NULL,
    state text NOT NULL,
    stage integer NOT NULL DEFAULT 0,
    left_tasks integer NOT NULL DEFAULT 0,
    message text NOT NULL DEFAULT '',
    PRIMARY KEY (job_id, idx)
);
-- Each image's task counts, kept as its tasks move, so that a job's status reads its images
-- and not its thousands of tasks.
ALTER TABLE {s}.images ADD COLUMN IF NOT EXISTS total_tasks integer NOT NULL DEFAULT 0;
ALTER TABLE {s}.images ADD COLUMN IF NOT EXISTS done_tasks integer NOT NULL DEFAULT 0;
ALTER TABLE {s}.images ADD COLUMN IF NOT EXISTS stage_tasks integer NOT NULL DEFAULT 0;
ALTER TABLE {s}.images ADD COLUMN IF NOT EXISTS stage_kind text NOT NULL DEFAULT '';
ALTER TABLE {s}.images ADD COLUMN IF NOT EXISTS node text;
CREATE TABLE IF NOT EXISTS {s}.tasks (
    id text PRIMARY KEY,
    job_id text NOT NULL REFERENCES {s}.jobs ON DELETE CASCADE,
    image_idx integer NOT NULL,
    stage integer NOT NULL,
    idx integer NOT NULL,
    kind text NOT NULL,
    resource text NOT NULL,
    state text NOT NULL,
    attempts integer NOT NULL DEFAULT 0,
    worker text NOT NULL DEFAULT '',
    expires_at double precision NOT NULL DEFAULT 0,
    progress double precision NOT NULL DEFAULT 0,
    ready_seq bigint NOT NULL DEFAULT 0
);
ALTER TABLE {s}.tasks ADD COLUMN IF NOT EXISTS whole_job boolean NOT NULL DEFAULT false;
ALTER TABLE {s}.tasks ADD COLUMN IF NOT EXISTS spares boolean NOT NULL DEFAULT false;
ALTER TABLE {s}.tasks ADD COLUMN IF NOT EXISTS started_at double precision NOT NULL DEFAULT 0;
ALTER TABLE {s}.tasks ADD COLUMN IF NOT EXISTS took_s double precision;
ALTER TABLE {s}.tasks ADD COLUMN IF NOT EXISTS spare text NOT NULL DEFAULT '';
ALTER TABLE {s}.tasks ADD COLUMN IF NOT EXISTS spare_started double precision NOT NULL DEFAULT 0;
ALTER TABLE {s}.tasks ADD COLUMN IF NOT EXISTS spare_until double precision NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS tasks_by_image ON {s}.tasks (job_id, image_idx, stage);
CREATE INDEX IF NOT EXISTS tasks_ready ON {s}.tasks (job_id, image_idx, ready_seq)
    WHERE state = 'ready';
CREATE INDEX IF NOT EXISTS tasks_leased ON {s}.tasks (expires_at) WHERE state = 'leased';
-- The coordinator's tasks left to run: a queued job with some is not admitted.
CREATE INDEX IF NOT EXISTS tasks_coordinator ON {s}.tasks (job_id, image_idx)
    WHERE resource = 'coordinator' AND state IN ('ready', 'leased');
-- The tasks a straggler's copy may be taken from: an idle worker's claim looks here.
CREATE INDEX IF NOT EXISTS tasks_spares ON {s}.tasks (job_id, image_idx)
    WHERE state = 'leased' AND spares;
-- Images queued before the counts were kept get theirs once.
UPDATE {s}.images i SET total_tasks = c.total, done_tasks = c.done, stage_tasks = c.at,
    stage_kind = COALESCE(c.kind, '')
FROM (SELECT tk.job_id, tk.image_idx, count(*) AS total,
        count(*) FILTER (WHERE tk.state = 'done') AS done,
        count(*) FILTER (WHERE tk.stage = im.stage) AS at,
        min(tk.kind) FILTER (WHERE tk.stage = im.stage) AS kind
      FROM {s}.tasks tk JOIN {s}.images im ON im.job_id = tk.job_id AND im.idx = tk.image_idx
      WHERE im.total_tasks = 0 GROUP BY tk.job_id, tk.image_idx) c
WHERE i.job_id = c.job_id AND i.idx = c.image_idx AND i.total_tasks = 0;
CREATE TABLE IF NOT EXISTS {s}.questions (
    id text PRIMARY KEY,
    seq bigserial,
    job_id text NOT NULL REFERENCES {s}.jobs ON DELETE CASCADE,
    image_idx integer NOT NULL,
    key text NOT NULL,
    text text NOT NULL,
    options text[] NOT NULL,
    suggestion text NOT NULL,
    evidence text NOT NULL,
    free boolean NOT NULL DEFAULT false,
    asked_at double precision NOT NULL,
    state text NOT NULL,
    answer text NOT NULL DEFAULT '',
    answered_by text NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS questions_by_image ON {s}.questions (job_id, image_idx, seq);
CREATE INDEX IF NOT EXISTS questions_open ON {s}.questions (asked_at) WHERE state = 'open';
CREATE TABLE IF NOT EXISTS {s}.workers (
    name text PRIMARY KEY,
    resource text NOT NULL,
    last_seen double precision NOT NULL
);
"""
#: A GPU worker's row is written at most this many times per lease (the worker's own queue
#: object keeps count), so its polls stay plain reads; it counts as on line for 3/4 to 1 lease.
_SEEN_EVERY = 4

#: A claim: pick the first ready task this worker takes, lease it and mark its image
#: running. ``{seen}``, ``{takes}``, ``{admitted}`` and ``{first}`` are filled per worker
#: resource below. Within a job, an image the worker's machine started comes first, then
#: one no machine has started, then the rest: an image's tasks keep to one machine while
#: it has workers free (``node``, set by the image's first claim).
_CLAIM = (
    # The image first (a job has far fewer images than ready tasks), then its next task.
    "WITH {seen}im AS (SELECT i.job_id, i.idx, i.stage FROM {{s}}.images i "
    "JOIN {{s}}.jobs j ON j.id = i.job_id "
    "WHERE {admitted} AND i.state IN ('waiting', 'running') AND EXISTS "
    "(SELECT 1 FROM {{s}}.tasks tk WHERE tk.job_id = i.job_id AND tk.image_idx = i.idx "
    "AND tk.state = 'ready' AND tk.stage = i.stage AND {takes}) "
    "ORDER BY {first}j.seq, CASE WHEN i.node = :m THEN 0 WHEN i.node IS NULL THEN 1 ELSE 2 END, "
    "i.idx LIMIT 1), "
    "picked AS (SELECT tk.id FROM im JOIN {{s}}.tasks tk ON tk.job_id = im.job_id "
    "AND tk.image_idx = im.idx WHERE tk.state = 'ready' AND tk.stage = im.stage AND {takes} "
    "ORDER BY tk.ready_seq LIMIT 1), "
    "leased AS (UPDATE {{s}}.tasks tk SET state = 'leased', worker = :w, "
    "attempts = attempts + 1, progress = 0, expires_at = :until, started_at = :now, "
    "spare = '' FROM picked "
    "WHERE tk.id = picked.id RETURNING tk.*), "
    "image AS (UPDATE {{s}}.images i SET state = 'running', node = COALESCE(i.node, :m) "
    "FROM leased "
    "WHERE i.job_id = leased.job_id AND i.idx = leased.image_idx RETURNING i.name) "
    "SELECT leased.id, leased.job_id, image.name, leased.stage, leased.kind, "
    "leased.idx, leased.resource, leased.worker, leased.expires_at, "
    "leased.attempts FROM leased, image"
)
#: A GPU worker takes GPU and GPU-preferred tasks; at most _SEEN_EVERY times a lease, its
#: claim also notes it on line (the rest of the time the claim writes nothing more).
_GPU_TAKES = "tk.resource IN ('gpu', 'gpu-preferred')"
_ADMITTED = "j.state = 'running'"
_CLAIM_GPU = _CLAIM.format(seen="", takes=_GPU_TAKES, admitted=_ADMITTED, first="")
_CLAIM_GPU_SEEN = _CLAIM.format(
    seen="seen AS (INSERT INTO {s}.workers (name, resource, last_seen) "
    "VALUES (:w, 'gpu', :now) ON CONFLICT (name) DO UPDATE "
    "SET resource = 'gpu', last_seen = EXCLUDED.last_seen), ",
    takes=_GPU_TAKES,
    admitted=_ADMITTED,
    first="",
)
#: A CPU worker takes CPU tasks, and GPU-preferred ones while no GPU worker is on line.
_CPU_TAKES = (
    "(tk.resource = 'cpu' OR (tk.resource = 'gpu-preferred' AND NOT EXISTS "
    "(SELECT 1 FROM {s}.workers WHERE resource = 'gpu' AND last_seen >= :since)))"
)
_CLAIM_CPU = _CLAIM.format(seen="", takes=_CPU_TAKES, admitted=_ADMITTED, first="")
#: The coordinator's own tasks settle no machine (its ``:m`` is null): a worker's first does.
#: They need no admission, and a job that has one behind it goes before the others: its
#: files are here, so the rest of its tasks take no time (not so once images were added).
_CLAIM_COORDINATOR = _CLAIM.format(
    seen="",
    takes="tk.resource = 'coordinator'",
    admitted="(j.state = 'running' OR (j.state = 'queued' AND NOT j.paused))",
    first="(j.grown OR NOT EXISTS (SELECT 1 FROM {s}.images d WHERE d.job_id = i.job_id "
    "AND d.stage > i.stage)), ",
)

#: With nothing ready for it, a worker takes a second copy of a task of a spare stage that
#: has run SPARE_AFTER times the median of its stage's finished tasks (at least
#: :min_s), on another machine, in job order: its task, image name, the time it has run and
#: the median. ``{takes}`` as for a claim.
_SPARE = (
    # The tasks long enough under way first (few, through tasks_spares), then one median
    # for each of their images' stages: not a median for every leased task.
    "WITH late AS MATERIALIZED (SELECT tk.id, tk.job_id, tk.image_idx, tk.stage, tk.idx, "
    "tk.started_at FROM {{s}}.tasks tk WHERE tk.state = 'leased' AND tk.spares AND {takes} "
    "AND :now - tk.started_at > :min_s AND split_part(tk.worker, '/', 1) <> :m "
    "AND (tk.spare = '' OR tk.spare_until < :now)), "
    "med AS (SELECT d.job_id, d.image_idx, d.stage, "
    "percentile_cont(0.5) WITHIN GROUP (ORDER BY d.took_s) AS median FROM {{s}}.tasks d "
    "WHERE (d.job_id, d.image_idx, d.stage) IN (SELECT job_id, image_idx, stage FROM late) "
    "AND d.state = 'done' GROUP BY d.job_id, d.image_idx, d.stage "
    "HAVING count(*) >= :min_done) "
    "SELECT late.id, i.name, :now - late.started_at, med.median FROM late "
    "JOIN med ON med.job_id = late.job_id AND med.image_idx = late.image_idx "
    "AND med.stage = late.stage "
    "JOIN {{s}}.jobs j ON j.id = late.job_id "
    "JOIN {{s}}.images i ON i.job_id = late.job_id AND i.idx = late.image_idx "
    "WHERE late.stage = i.stage AND j.state = 'running' AND i.state IN ('waiting', 'running') "
    "AND :now - late.started_at > :after * med.median "
    "ORDER BY j.seq, i.idx, late.idx LIMIT 1"
)
_SPARE_GPU = _SPARE.format(takes=_GPU_TAKES)
_SPARE_CPU = _SPARE.format(takes=_CPU_TAKES)

#: A renewal: progress only forward, whichever copy reports it (a copy that goes on
#: after the first is lost starts from the first's progress, not from its own).
_RENEW = (
    "UPDATE {s}.tasks SET expires_at = :until, "
    "progress = GREATEST(progress, COALESCE(CAST(:p AS double precision), 0)) WHERE id = :id"
)
#: A second copy's renewal: its own lease.
_RENEW_SPARE = (
    "UPDATE {s}.tasks SET spare_until = :until, "
    "progress = GREATEST(progress, COALESCE(CAST(:p AS double precision), 0)) WHERE id = :id"
)
#: A GPU worker's renewal also notes it on line, at most _SEEN_EVERY times a lease.
_RENEW_SEEN = "WITH seen AS (UPDATE {s}.workers SET last_seen = :now WHERE name = :w) "

#: Whether queued job ``q`` waits for the coordinator's tasks (its downloads): some are left
#: to run, or only paused ones are and no other image could use a place. One that images
#: were added to waits for none of theirs once any image is past its own.
_DOWNLOADS = (
    "(NOT (q.grown AND EXISTS (SELECT 1 FROM {s}.images r JOIN {s}.tasks rt "
    "ON rt.job_id = r.job_id AND rt.image_idx = r.idx AND rt.stage = r.stage "
    "WHERE r.job_id = q.id AND r.state IN ('waiting', 'running') "
    "AND rt.state = 'ready' AND rt.resource <> 'coordinator')) AND EXISTS (SELECT 1 "
    "FROM {s}.tasks tk JOIN {s}.images i ON i.job_id = tk.job_id AND i.idx = tk.image_idx "
    "WHERE tk.job_id = q.id AND tk.resource = 'coordinator' AND tk.state IN ('ready', 'leased') "
    "AND (i.state IN ('waiting', 'running') OR (i.state = 'paused' AND NOT EXISTS (SELECT 1 "
    "FROM {s}.images d WHERE d.job_id = q.id "
    "AND d.state IN ('waiting', 'running', 'needs-input'))))))"
)

#: The queued jobs to admit, in order, into the slots that admitted jobs leave free; a job
#: whose every image not ended asks the user (needs-input) holds none, and one the
#: coordinator still has tasks of to run (its downloads) waits for them.
_ADMIT = (
    "SELECT id, paused FROM {s}.jobs q WHERE state = 'queued' AND NOT "  # noqa: S608 (constant)
    + _DOWNLOADS
    + " ORDER BY seq "
    "LIMIT GREATEST(:n - (SELECT count(*) FROM {s}.jobs j WHERE j.state IN ('running', "
    "'paused') AND NOT (EXISTS (SELECT 1 FROM {s}.images w WHERE w.job_id = j.id "
    "AND w.state = 'needs-input') AND NOT EXISTS (SELECT 1 FROM {s}.images w "
    "WHERE w.job_id = j.id AND w.state IN ('waiting', 'running', 'paused')))), 0)"
)

_POSITION = (
    "SELECT count(*) FROM {s}.jobs WHERE state IN ('queued', 'running', 'paused') AND seq < :seq"
)


class PostgresOrchestrator:
    """See :class:`georeg.jobs.orchestrator.Orchestrator` and the module notes.

    ``connect`` opens a pg8000 connection (for example
    ``lambda: pg8000.native.Connection(user, host=..., database=...)``); ``schema`` holds
    the queue's tables, created if missing.
    """

    def __init__(
        self,
        connect: Callable[[], pg8000.native.Connection],
        *,
        schema: str = "georeg_jobs",
        max_admitted: int = MAX_ADMITTED,
        lease_s: float = LEASE_S,
        max_attempts: int = MAX_ATTEMPTS,
        clock: Callable[[], float] | None = None,
        wall: Callable[[], float] = time.time,
        spare_min_s: float = SPARE_MIN_S,
    ) -> None:
        if max_admitted < 1 or lease_s <= 0 or max_attempts < 1:
            raise ValueError("max_admitted, lease_s and max_attempts must be positive")
        self.spare_min_s = spare_min_s
        self._quoted = quoted_schema(schema)
        self.max_admitted, self.lease_s, self.max_attempts = max_admitted, lease_s, max_attempts
        self._connect, self._s, self._clock, self._wall = connect, schema, clock, wall
        self._local = threading.local()
        #: Each connection with the thread it belongs to.
        self._opened: list[tuple[threading.Thread, pg8000.native.Connection]] = []
        self._opened_lock = threading.Lock()
        #: This process's GPU workers and when each last noted itself on line.
        self._noted: dict[str, float] = {}
        conn = self._conn()
        # Owners, image names and payloads (paths) may be in any language.
        encoding = str(conn.run("SHOW server_encoding")[0][0])
        if encoding.upper() not in {"UTF8", "UTF-8"}:
            raise ValueError(
                f"the queue's database must use UTF8 encoding, not {encoding} "
                "(CREATE DATABASE ... ENCODING 'UTF8' TEMPLATE template0)"
            )
        conn.run("SELECT pg_advisory_lock(hashtext('georeg.jobs.schema'))")
        try:
            for statement in _DDL.format(s=self._quoted).split(";"):
                if statement.strip():
                    conn.run(statement)
        finally:
            conn.run("SELECT pg_advisory_unlock(hashtext('georeg.jobs.schema'))")

    # --------------------------------------------------------------------- the database

    def _conn(self) -> pg8000.native.Connection:
        conn: pg8000.native.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._local.conn = conn
            with self._opened_lock:
                # Close the connections of threads that have ended, so that short-lived
                # threads do not use up the database's connections.
                kept = []
                for owner, other in self._opened:
                    if owner.is_alive():
                        kept.append((owner, other))
                    else:
                        close_quietly(other)
                self._opened = [*kept, (threading.current_thread(), conn)]
        return conn

    def _discard(self, conn: pg8000.native.Connection) -> None:
        """Drop this thread's connection (broken), so that its next call opens a new one."""
        self._local.conn = None
        with self._opened_lock:
            self._opened = [(o, c) for o, c in self._opened if c is not conn]
        close_quietly(conn)

    def close(self) -> None:
        """Close every connection this orchestrator opened (one per thread that used it).
        Call it once no thread uses the orchestrator any more."""
        with self._opened_lock:
            opened, self._opened = self._opened, []
        for _, conn in opened:
            conn.close()
        self._local = threading.local()

    @contextmanager
    def _txn(self, *, write: bool = True) -> Iterator[_Txn]:
        conn = self._conn()
        # Reads see one snapshot, so a status never mixes states from before and after
        # another coordinator's change; changes are serialised by the lock instead.
        try:
            conn.run("START TRANSACTION" if write else _READ)
        except Exception:
            self._discard(conn)  # a broken connection (the database restarted, say)
            raise
        try:
            # The lock and the database's time in one round trip.
            sql = _LOCK_AND_NOW if write else _NOW
            ((_, db_now),) = conn.run(sql, k=f"georeg.jobs.{self._s}")
            now = self._clock() if self._clock is not None else float(db_now)
            yield _Txn(conn, self._quoted, now)
        except BaseException:
            try:
                conn.run("ROLLBACK")
            except Exception:
                self._discard(conn)  # keep the original error, not the rollback's
            raise
        try:
            conn.run("COMMIT")
        except Exception:
            self._discard(conn)
            raise

    # ------------------------------------------------------------------ submit and admit

    def submit(self, spec: JobSpec, job_id: str | None = None) -> str:
        with self._txn() as t:
            if job_id is None:
                job_id = uuid.uuid4().hex
            elif t.run("SELECT 1 FROM {s}.jobs WHERE id = :id", id=job_id):
                return job_id
            seq = t.one("SELECT nextval('{s}.job_seq')")
            t.run(
                "INSERT INTO {s}.jobs (id, owner, seq, submitted_at, state, payload) "
                "VALUES (:id, :owner, :seq, :at, 'queued', :payload)",
                id=job_id,
                owner=spec.owner,
                payload=spec.payload,
                seq=seq,
                at=self._wall(),
            )
            _append(t, job_id, spec.images)
            t.event(job_id, spec.submitted())
            self._admit(t)
            return job_id

    def extend(self, job_id: str, more: Callable[[str], JobSpec]) -> None:
        with self._txn() as t:
            state = self._job(t, job_id)
            spec = more(str(t.one("SELECT payload FROM {s}.jobs WHERE id = :id", id=job_id)))
            spec.check_added()
            there = {
                name: (idx, image_state)
                for idx, name, image_state in t.run(
                    "SELECT idx, name, state FROM {s}.images WHERE job_id = :j", j=job_id
                )
            }
            fresh = tuple(i for i in spec.images if i.name not in there)
            again = [
                there[i.name][0]
                for i in spec.images
                if i.name in there and there[i.name][1] in (ImageState.STOPPED, ImageState.FAILED)
            ]
            if not fresh and not again:
                return
            if fresh:
                tasks = t.one("SELECT count(*) FROM {s}.tasks WHERE job_id = :j", j=job_id)
                more_tasks = sum(s.tasks for i in fresh for s in i.stages)
                check_size(len(there) + len(fresh), tasks + more_tasks)
                _append(t, job_id, fresh, len(there), tasks)
            for idx in again:
                _start_over(t, job_id, idx)
            # A running job goes behind the others: its new images take no one's turn.
            t.run(
                "UPDATE {s}.jobs SET payload = :p, grown = true, seq = CASE WHEN "
                "state = 'queued' THEN seq ELSE nextval('{s}.job_seq') END WHERE id = :id",
                p=spec.payload,
                id=job_id,
            )
            t.event(job_id, added(len(fresh), len(again)))
            if state not in _ACTIVE:
                self._requeue_job(t, job_id, JobState.QUEUED)
            self._admit(t)

    def _requeue_job(self, t: _Txn, job_id: str, state: JobState) -> None:
        """An ended job in ``state`` again, at the end of the queue."""
        t.run(
            "UPDATE {s}.jobs SET state = :st, paused = false, queued_at = :at, "
            "seq = nextval('{s}.job_seq') WHERE id = :id",
            st=state.value,
            at=self._wall(),
            id=job_id,
        )

    def _admit(self, t: _Txn) -> None:
        """See :meth:`MemoryOrchestrator._admit`: a job waiting only on answers holds no slot."""
        rows = t.run(_ADMIT, n=self.max_admitted)
        for job_id, paused in rows:
            state = JobState.PAUSED if paused else JobState.RUNNING
            t.run("UPDATE {s}.jobs SET state = :st WHERE id = :id", st=state.value, id=job_id)
            t.event(job_id, "admitted")

    # ------------------------------------------------------------------------- workers

    def claim(self, worker: str, resource: Resource) -> Lease | None:
        resource = check_worker_resource(resource, coordinator=True)
        with self._txn() as t:
            self._expire(t)
            # Jobs start running when admitted (_admit); one waiting only on answers gives
            # its slot up meanwhile and goes on once answered. Pick, lease and mark the
            # image running in one round trip; a GPU worker also notes itself on line (see
            # model.takes for the rule).
            more = {"since": t.now - self.lease_s} if resource is Resource.CPU else {}
            if resource is Resource.CPU:
                sql = _CLAIM_CPU
            elif resource is Resource.COORDINATOR:
                sql = _CLAIM_COORDINATOR
            elif self._due(worker, t.now):
                sql = _CLAIM_GPU_SEEN
            else:
                sql = _CLAIM_GPU
            until = t.now + self.lease_s
            machine = None if resource is Resource.COORDINATOR else machine_of(worker)
            rows = t.run(sql, w=worker, m=machine, until=until, now=t.now, **more)
            if rows:
                return self._to_lease(rows[0])
            if machine is None:
                return None
            spare = _SPARE_CPU if resource is Resource.CPU else _SPARE_GPU
            found = t.run(spare, m=machine, now=t.now, min_s=self.spare_min_s,
                          after=SPARE_AFTER, min_done=SPARE_MIN_DONE, **more)  # fmt: skip
            if not found:
                return None
            ((task_id, name, ran, median),) = found
            row = t.run(
                "UPDATE {s}.tasks SET spare = :w, spare_started = :now, spare_until = :until "
                "WHERE id = :id RETURNING id, job_id, :name, stage, kind, idx, resource, "
                "spare, spare_until, attempts",
                w=worker, now=t.now, until=until, id=task_id, name=name,
            )[0]  # fmt: skip
            lease = self._to_lease(row)
            ran_for = f"running {ran:.0f} s, the stage's median {median:.0f} s"
            t.event(lease.job_id,
                    f"{name}: {lease.kind} task {lease.index + 1} also run on {worker} "
                    f"({ran_for})")  # fmt: skip
            return lease

    def _due(self, worker: str, now: float) -> bool:
        """Whether GPU ``worker`` should note itself on line now; if so, counts it as done."""
        if now - self._noted.get(worker, -math.inf) < self.lease_s / _SEEN_EVERY:
            return False
        self._noted[worker] = now
        return True

    def _to_lease(self, row: list[Any]) -> Lease:
        task_id, job_id, name, stage, kind, idx, resource, worker, until, attempts = row
        return Lease(
            task_id,
            job_id,
            name,
            stage,
            kind,
            idx,
            Resource(resource),
            worker,
            until,
            attempts,
            self.lease_s,
        )

    def _held(self, t: _Txn, lease: Lease) -> tuple[str, int, int, bool]:
        """The held task's job, image index and stage, and whether ``lease`` is its second
        copy's."""
        rows = t.run(
            "SELECT job_id, image_idx, stage, state, worker, attempts, expires_at, spare, "
            "spare_until FROM {s}.tasks WHERE id = :id FOR UPDATE",
            id=lease.task_id,
        )
        if not rows:
            raise LeaseLostError(f"task {lease.task_id} no longer exists (its job was deleted)")
        job_id, image, stage, state, worker, attempts, until, spare, spare_until = rows[0]
        copy = bool(spare) and lease.worker == spare != worker
        if (state != TaskState.LEASED.value or attempts != lease.attempt
                or (worker != lease.worker and not copy)):  # fmt: skip
            raise LeaseLostError(
                f"task {lease.task_id} is no longer leased to {lease.worker} "
                f"for try {lease.attempt} (it is {state})"
            )
        if copy and spare_until < t.now:  # passed over by the next copy or expiry
            raise LeaseLostError(f"task {lease.task_id}: the lease of {lease.worker} ran out")
        if not copy and until < t.now:
            raise _ExpiredError(lease)
        return job_id, image, stage, copy

    @contextmanager
    def _holding(self, lease: Lease) -> Iterator[tuple[_Txn, str, int, int, bool]]:
        """A transaction with ``lease``'s task held. A lease found run out is queued again
        (committed) before :class:`LeaseLostError` is raised."""
        try:
            with self._txn() as t:
                yield (t, *self._held(t, lease))
        except _ExpiredError:
            with self._txn() as t:
                self._expire(t)
            raise LeaseLostError(
                f"task {lease.task_id}: the lease of {lease.worker} ran out"
            ) from None

    def check(self, lease: Lease) -> Lease:
        # One read, no lock: a lease found run out is put back by the next claim or expire.
        with self._txn(write=False) as t:
            rows = t.run(
                "SELECT t.id, t.job_id, i.name, t.stage, t.kind, t.idx, t.resource, :w, "
                "CASE WHEN t.worker = :w THEN t.expires_at ELSE t.spare_until END, "
                "t.attempts FROM {s}.tasks t JOIN {s}.images i "
                "ON i.job_id = t.job_id AND i.idx = t.image_idx WHERE t.id = :id "
                "AND t.state = 'leased' AND (t.worker = :w OR t.spare = :w) "
                "AND t.attempts = :a",
                id=lease.task_id,
                w=lease.worker,
                a=lease.attempt,
            )
            if not rows:
                raise LeaseLostError(f"task {lease.task_id} is no longer leased to "
                                     f"{lease.worker} for try {lease.attempt}")  # fmt: skip
            found = self._to_lease(rows[0])
            if found.expires_at < t.now:
                raise LeaseLostError(f"task {lease.task_id}: the lease of {lease.worker} ran out")
            return found

    def renew(self, lease: Lease, progress: float | None = None, message: str = "") -> Lease:
        if progress is not None and not 0.0 <= progress <= 1.0:
            raise ValueError(f"progress is 0 to 1, got {progress}")
        with self._holding(lease) as (t, job_id, image, _, copy):
            until = t.now + self.lease_s
            seen = lease.worker in self._noted and self._due(lease.worker, t.now)
            t.run(
                (_RENEW_SEEN if seen else "") + (_RENEW_SPARE if copy else _RENEW),
                until=until,
                p=progress,
                id=lease.task_id,
                **({"now": t.now, "w": lease.worker} if seen else {}),
            )
            if message and not copy:  # the first copy speaks
                t.run(
                    "UPDATE {s}.images SET message = :m WHERE job_id = :j AND idx = :i",
                    m=message,
                    j=job_id,
                    i=image,
                )
            return dataclasses.replace(lease, expires_at=until)

    def complete(self, lease: Lease) -> None:
        with self._holding(lease) as (t, job_id, image, stage, copy):
            left, n_stages = t.run(
                "WITH done AS (UPDATE {s}.tasks SET state = 'done', progress = 1, spare = '', "
                "took_s = :now - CASE WHEN :copy THEN spare_started ELSE started_at END "
                "WHERE id = :id) "
                "UPDATE {s}.images SET left_tasks = left_tasks - 1, done_tasks = done_tasks + 1 "
                "WHERE job_id = :j AND idx = :i RETURNING left_tasks, n_stages",
                id=lease.task_id,
                j=job_id,
                i=image,
                now=t.now,
                copy=copy,
            )[0]
            if left == 0:
                if stage + 1 < n_stages:
                    _next_stage(t, job_id, image, stage + 1)
                    if lease.resource is Resource.COORDINATOR:  # its downloads may all be there
                        self._admit(t)
                else:
                    self._end_image(t, job_id, image, ImageState.SUCCEEDED, "succeeded")

    def fail(self, lease: Lease, error: str, *, retry: bool = True) -> None:
        with self._holding(lease) as (t, job_id, image, _, copy):
            if copy:  # the first copy runs on: not a try, nor the end
                name = t.one(
                    "WITH dropped AS (UPDATE {s}.tasks SET spare = '' WHERE id = :id) "
                    "SELECT name FROM {s}.images WHERE job_id = :j AND idx = :i",
                    id=lease.task_id, j=job_id, i=image,
                )  # fmt: skip
                t.event(job_id, f"{name}: the copy on {lease.worker} failed ({error}); "
                        "the first runs on")  # fmt: skip
                return
            if retry and self._promote(t, lease.task_id, error):
                return
            if retry and lease.attempt < self.max_attempts:
                self._requeue(t, lease.task_id, error)
            else:
                t.run("UPDATE {s}.tasks SET state = 'failed' WHERE id = :id", id=lease.task_id)
                self._end_image(
                    t, job_id, image, ImageState.FAILED, f"{lease.kind} failed: {error}"
                )

    def expire(self) -> list[str]:
        with self._txn() as t:
            return self._expire(t)

    def release_all(self, why: str) -> int:
        """Queues every running task again at once, this try not counted, and returns how
        many there were. Only for a queue whose workers have all been ended on purpose (one
        PC's: georeg.deploy.desktop); any other's are still at work on theirs."""
        with self._txn() as t:
            rows = t.run("UPDATE {s}.tasks SET attempts = attempts - 1, spare = '' "
                         "WHERE state = 'leased' RETURNING id")  # fmt: skip
            for (task_id,) in rows:
                self._requeue(t, task_id, why)
            return len(rows)

    # ------------------------------------------------------------------- questions

    def ask(self, lease: Lease, ask: Ask) -> str:
        with self._holding(lease) as (t, job_id, image, _, copy):
            if copy:  # the first copy asks, if it must
                t.run("UPDATE {s}.tasks SET spare = '' WHERE id = :id", id=lease.task_id)
            else:
                question_id = uuid.uuid4().hex
                t.run(
                    "UPDATE {s}.questions SET state = 'withdrawn' WHERE job_id = :j "
                    "AND image_idx = :i AND key = :k AND state = 'open'",
                    j=job_id,
                    i=image,
                    k=ask.key,
                )
                t.run(
                    "INSERT INTO {s}.questions (id, job_id, image_idx, key, text, options, "
                    "suggestion, evidence, free, asked_at, state) VALUES (:id, :j, :i, :k, :text, "
                    "CAST(:o AS text[]), :sug, :ev, :free, :at, 'open')",
                    id=question_id,
                    j=job_id,
                    i=image,
                    k=ask.key,
                    text=ask.text,
                    o=list(ask.options),
                    sug=ask.suggestion,
                    ev=ask.evidence,
                    free=ask.free,
                    at=self._wall(),
                )
                # Back in its place in the queue, this try not counted: nothing went wrong.
                t.run(
                    "UPDATE {s}.tasks SET state = 'ready', worker = '', progress = 0, "
                    "attempts = attempts - 1 WHERE id = :id",
                    id=lease.task_id,
                )
                name = t.one(
                    "UPDATE {s}.images SET message = :m, state = CASE WHEN state = 'paused' "
                    "THEN 'paused' ELSE 'needs-input' END WHERE job_id = :j AND idx = :i "
                    "RETURNING name",
                    m=f"needs your input: {ask.text}",
                    j=job_id,
                    i=image,
                )
                t.event(job_id, f"{name}: asked ({ask.key}): {ask.text}")
                self._admit(t)  # the job may now wait only on answers, and free its slot
                return question_id
        raise LeaseLostError(f"task {lease.task_id}: a copy does not ask; dropped")

    def answer(self, job_id: str, question_id: str, answer: str, by: str) -> None:
        with self._txn() as t:
            rows = t.run(
                "SELECT q.image_idx, " + _ASK_COLUMNS + ", q.state, i.name "
                "FROM {s}.questions q JOIN {s}.images i ON i.job_id = q.job_id "
                "AND i.idx = q.image_idx WHERE q.job_id = :j AND q.id = :id FOR UPDATE",
                j=job_id,
                id=question_id,
            )
            if not rows:
                self._job(t, job_id)  # an unknown job says so
                raise UnknownJobError(f"job {job_id} has no question {question_id}")
            image, *asked, state, name = rows[0]
            if state != QuestionState.OPEN.value:
                raise JobStateError(f"question {question_id} is {state}")
            ask = _ask(*asked)
            ask.check_answer(answer)
            key = ask.key
            t.run(
                "UPDATE {s}.questions SET state = 'answered', answer = :a, answered_by = :b "
                "WHERE id = :id",
                a=answer,
                b=by,
                id=question_id,
            )
            t.event(job_id, f"{name}: {key} answered {answer!r} by {by}")
            t.run(
                "UPDATE {s}.images i SET message = '', state = CASE WHEN EXISTS "
                "(SELECT 1 FROM {s}.tasks tk WHERE tk.job_id = i.job_id AND tk.image_idx = i.idx "
                "AND tk.state IN ('leased', 'done')) THEN 'running' ELSE 'waiting' END "
                "WHERE i.job_id = :j AND i.idx = :i AND i.state = 'needs-input' AND NOT EXISTS "
                "(SELECT 1 FROM {s}.questions q WHERE q.job_id = i.job_id "
                "AND q.image_idx = i.idx AND q.state = 'open')",
                j=job_id,
                i=image,
            )

    def answers(self, job_id: str, image: str) -> dict[str, str]:
        with self._txn(write=False) as t:
            self._job_exists(t, job_id)
            idx, _ = self._image(t, job_id, image)
            rows = t.run(
                "SELECT key, answer FROM {s}.questions WHERE job_id = :j AND image_idx = :i "
                "AND state = 'answered' ORDER BY seq",
                j=job_id,
                i=idx,
            )
            return {str(k): str(a) for k, a in rows}

    def questions(self, job_id: str | None = None, *, open_only: bool = True) -> list[Question]:
        with self._txn(write=False) as t:
            if job_id is not None:
                self._job_exists(t, job_id)
            rows = t.run(
                "SELECT q.id, q.job_id, j.owner, i.name, " + _ASK_COLUMNS + ", "
                "q.asked_at, q.state, q.answer, q.answered_by "
                "FROM {s}.questions q JOIN {s}.jobs j ON j.id = q.job_id "
                "JOIN {s}.images i ON i.job_id = q.job_id AND i.idx = q.image_idx "
                "WHERE (CAST(:j AS text) IS NULL OR q.job_id = :j) "
                "AND (NOT :open OR q.state = 'open') ORDER BY q.asked_at, j.seq, q.seq",
                j=job_id,
                open=open_only,
            )
            return [
                Question(qid, jid, owner, image, _ask(*asked), at, QuestionState(state), answer, by)
                for qid, jid, owner, image, *asked, at, state, answer, by in rows
            ]

    @staticmethod
    def _job_exists(t: _Txn, job_id: str) -> None:
        if not t.run("SELECT 1 FROM {s}.jobs WHERE id = :id", id=job_id):
            raise UnknownJobError(f"no job {job_id}")

    def _expire(self, t: _Txn) -> list[str]:
        out = []
        rows = t.run(
            "SELECT id, worker FROM {s}.tasks WHERE state = 'leased' "
            "AND expires_at < :now ORDER BY expires_at, id",
            now=t.now,
        )
        for task_id, worker in rows:
            why = f"the lease of {worker} ran out"
            if self._requeue(t, task_id, why):
                out.append(task_id)
        return out

    def _promote(self, t: _Txn, task_id: str, why: str) -> bool:
        """Whether a live second copy of ``task_id`` takes its place, its first copy ended
        by ``why``."""
        rows = t.run(
            "UPDATE {s}.tasks tk SET worker = old.spare, started_at = old.spare_started, "
            "expires_at = old.spare_until, spare = '' FROM {s}.tasks old "
            "WHERE tk.id = :id AND old.id = tk.id AND tk.state = 'leased' AND tk.spare <> '' "
            "AND tk.spare_until >= :now RETURNING tk.job_id, tk.image_idx, tk.kind, tk.idx, "
            "tk.worker, old.worker",
            id=task_id,
            now=t.now,
        )
        if not rows:
            return False
        ((job_id, image, kind, idx, worker, lost),) = rows
        name = t.one(
            "UPDATE {s}.images SET node = CASE WHEN node = :m THEN NULL ELSE node END "
            "WHERE job_id = :j AND idx = :i RETURNING name",
            m=machine_of(lost), j=job_id, i=image,
        )  # fmt: skip
        t.event(job_id, f"{name}: {kind} task {idx + 1} goes on on {worker} ({why})")
        return True

    def _requeue(self, t: _Txn, task_id: str, why: str) -> bool:
        """Hand a leased task to its live copy, or queue it again, or fail its image on its
        last try; False if it is no longer leased (a sibling's failure earlier in the same
        sweep cancelled it)."""
        ((job_id, image, name, kind, idx, attempts, state, worker, copy),) = t.run(
            "SELECT tk.job_id, tk.image_idx, i.name, tk.kind, tk.idx, tk.attempts, tk.state, "
            "tk.worker, tk.spare <> '' AND tk.spare_until >= :now "
            "FROM {s}.tasks tk JOIN {s}.images i ON i.job_id = tk.job_id "
            "AND i.idx = tk.image_idx WHERE tk.id = :id",
            id=task_id,
            now=t.now,
        )
        if state != TaskState.LEASED.value:
            return False
        if copy:
            return self._promote(t, task_id, why)
        if attempts >= self.max_attempts:
            t.run("UPDATE {s}.tasks SET state = 'failed' WHERE id = :id", id=task_id)
            self._end_image(
                t, job_id, image, ImageState.FAILED, f"{kind} failed after {attempts} tries: {why}"
            )
            return True
        t.run(
            "UPDATE {s}.tasks SET state = 'ready', worker = '', progress = 0, spare = '', "
            "ready_seq = nextval('{s}.ready_seq') * 1000000 WHERE id = :id",
            id=task_id,
        )
        t.run(
            "UPDATE {s}.images SET node = NULL WHERE job_id = :j AND idx = :i AND node = :m",
            j=job_id,
            i=image,
            m=machine_of(worker),
        )  # it may be gone
        t.event(job_id, f"{name}: {kind} task {idx + 1} queued again ({why})")
        return True

    def _end_image(self, t: _Txn, job_id: str, image: int, state: ImageState, why: str) -> None:
        name = t.one(
            "UPDATE {s}.images SET state = :st, message = :m WHERE job_id = :j "
            "AND idx = :i RETURNING name",
            st=state.value,
            m=why,
            j=job_id,
            i=image,
        )
        t.run(
            "UPDATE {s}.tasks SET state = 'cancelled' WHERE job_id = :j AND image_idx = :i "
            "AND state IN ('blocked', 'ready', 'leased')",
            j=job_id,
            i=image,
        )
        if state is not ImageState.SUCCEEDED:  # a succeeding image has no open question
            t.run(
                "UPDATE {s}.questions SET state = 'withdrawn' WHERE job_id = :j "
                "AND image_idx = :i AND state = 'open'",
                j=job_id,
                i=image,
            )
        if state is not ImageState.SUCCEEDED:
            t.event(job_id, f"{name}: {why}")
        _release(t, job_id)  # an image that ends no longer holds the others back
        ((open_images, asking),) = t.run(
            "SELECT count(*), count(*) FILTER (WHERE state = 'needs-input') FROM {s}.images "
            "WHERE job_id = :j AND state NOT IN ('stopped', 'succeeded', 'failed')",
            j=job_id,
        )
        if open_images == 0 and t.run(
            "UPDATE {s}.jobs SET state = 'done' WHERE id = :j AND state IN ('queued', "
            "'running', 'paused') RETURNING id",
            j=job_id,
        ):
            t.event(job_id, "done")
            self._admit(t)
        elif open_images and (asking == open_images or self._job(t, job_id) == "queued"):
            # The rest wait for the user (a free slot), or have downloaded.
            self._admit(t)

    # ------------------------------------------------------------------------- control

    @staticmethod
    def _job(t: _Txn, job_id: str) -> str:
        """The job's state."""
        rows = t.run("SELECT state FROM {s}.jobs WHERE id = :id FOR UPDATE", id=job_id)
        if not rows:
            raise UnknownJobError(f"no job {job_id}")
        return str(rows[0][0])

    @staticmethod
    def _image(t: _Txn, job_id: str, name: str) -> tuple[int, str]:
        rows = t.run(
            "SELECT idx, state FROM {s}.images WHERE job_id = :j AND name = :n", j=job_id, n=name
        )
        if not rows:
            raise UnknownJobError(f"job {job_id} has no image {name}")
        return rows[0][0], rows[0][1]

    def pause(self, job_id: str, image: str | None = None) -> None:
        self._set_paused(job_id, image, paused=True)

    def resume(self, job_id: str, image: str | None = None) -> None:
        self._set_paused(job_id, image, paused=False)

    def _set_paused(self, job_id: str, name: str | None, *, paused: bool) -> None:
        verb = "paused" if paused else "resumed"
        with self._txn() as t:
            state = self._job(t, job_id)
            if state not in _ACTIVE:
                raise JobStateError(f"job {job_id} is {state}: it cannot be {verb}")
            if name is not None:
                idx, image_state = self._image(t, job_id, name)
                if image_state in _ENDED:
                    raise JobStateError(f"image {name} is {image_state}: it cannot be {verb}")
                running = t.one(
                    "SELECT count(*) FROM {s}.tasks WHERE job_id = :j AND "
                    "image_idx = :i AND state IN ('leased', 'done')",
                    j=job_id,
                    i=idx,
                )
                asking = not paused and t.run(
                    "SELECT 1 FROM {s}.questions WHERE job_id = :j AND image_idx = :i "
                    "AND state = 'open' LIMIT 1",
                    j=job_id,
                    i=idx,
                )
                if paused:
                    new = ImageState.PAUSED
                elif asking:  # still waiting for the user
                    new = ImageState.ASKING
                else:
                    new = ImageState.RUNNING if running else ImageState.WAITING
                t.run(
                    "UPDATE {s}.images SET state = :st WHERE job_id = :j AND idx = :i",
                    st=new.value,
                    j=job_id,
                    i=idx,
                )
                t.event(job_id, f"{name}: {verb}")
                # The job may now wait only on answers, or on no download that is not paused.
                if new is ImageState.ASKING or state == "queued":
                    self._admit(t)
                return
            t.run(
                "UPDATE {s}.jobs SET paused = :p, state = CASE WHEN state = 'queued' "
                "THEN 'queued' WHEN :p THEN 'paused' ELSE 'running' END WHERE id = :id",
                p=paused,
                id=job_id,
            )
            t.event(job_id, verb)

    def stop(self, job_id: str, image: str | None = None) -> None:
        with self._txn() as t:
            state = self._job(t, job_id)
            if state not in _ACTIVE:
                raise JobStateError(f"job {job_id} is {state}: it cannot be stopped")
            if image is not None:
                idx, image_state = self._image(t, job_id, image)
                if image_state in _ENDED:
                    raise JobStateError(f"image {image} is {image_state}: it cannot be stopped")
                self._end_image(t, job_id, idx, ImageState.STOPPED, "stopped")
                return
            t.run("UPDATE {s}.jobs SET state = 'stopped' WHERE id = :id", id=job_id)
            for (idx,) in t.run(
                "SELECT idx FROM {s}.images WHERE job_id = :j AND state NOT IN "
                "('stopped', 'succeeded', 'failed') ORDER BY idx",
                j=job_id,
            ):
                self._end_image(t, job_id, idx, ImageState.STOPPED, "stopped")
            t.event(job_id, "stopped")
            self._admit(t)

    def rerun(self, job_id: str) -> None:
        with self._txn() as t:
            state = self._job(t, job_id)
            if state in _ACTIVE:
                raise JobStateError(f"job {job_id} is {state}: stop it first")
            redo = [
                i
                for (i,) in t.run(
                    "SELECT idx FROM {s}.images WHERE job_id = :j AND "
                    "state <> 'succeeded' ORDER BY idx",
                    j=job_id,
                )
            ]
            for idx in redo:
                _start_over(t, job_id, idx)
            self._requeue_job(t, job_id, JobState.QUEUED if redo else JobState.DONE)
            t.event(job_id, "queued again (re-run)")
            if not redo:  # every image had succeeded
                t.event(job_id, "done")
            self._admit(t)

    def delete(self, job_id: str) -> None:
        with self._txn() as t:
            if not t.run("DELETE FROM {s}.jobs WHERE id = :id RETURNING id", id=job_id):
                raise UnknownJobError(f"no job {job_id}")
            self._admit(t)

    def log(self, job_id: str, event: str) -> None:
        with self._txn() as t:
            self._job(t, job_id)
            t.event(job_id, event)

    # -------------------------------------------------------------------------- status

    def payload(self, job_id: str) -> str:
        with self._txn(write=False) as t:
            rows = t.run("SELECT payload FROM {s}.jobs WHERE id = :id", id=job_id)
            if not rows:
                raise UnknownJobError(f"no job {job_id}")
            return str(rows[0][0])

    def change_payload(self, lease: Lease, change: Callable[[str], str]) -> None:
        with self._holding(lease) as (t, job_id, _, _, _):
            new = change(str(t.one("SELECT payload FROM {s}.jobs WHERE id = :id", id=job_id)))
            check_payload(new)
            t.run("UPDATE {s}.jobs SET payload = :p WHERE id = :id", p=new, id=job_id)

    def status(self, job_id: str) -> JobStatus:
        with self._txn(write=False) as t:
            rows = t.run(
                "SELECT id, owner, state, submitted_at, seq, paused FROM {s}.jobs WHERE id = :id",
                id=job_id,
            )
            if not rows:
                raise UnknownJobError(f"no job {job_id}")
            position = None
            if rows[0][2] in _ACTIVE:
                position = int(t.one(_POSITION, seq=rows[0][4]))
            return _statuses(t, rows, {job_id: position}, job_id)[0]

    def queue_stats(self) -> QueueStats:
        with self._txn(write=False) as t:
            # The jobs not yet ended, by their partial index (jobs_active).
            jobs = t.run("SELECT state, count(*), "  # noqa: S608 (constant)
                         "min(COALESCE(queued_at, submitted_at)) FILTER "
                         "(WHERE state = 'queued' AND NOT paused AND NOT " + _DOWNLOADS +
                         ") FROM {s}.jobs q WHERE state IN "
                         "('queued', 'running', 'paused') GROUP BY state")  # fmt: skip
            # The admitted jobs' tasks, one query for each partial index (tasks_ready,
            # tasks_leased): a scrape reads only the tasks in play, never the done ones.
            tasks = [(state, resource, n) for state in (TaskState.READY, TaskState.LEASED)
                     for resource, n in t.run(
                         "SELECT tk.resource, count(*) FROM {s}.tasks tk JOIN {s}.jobs j "
                         "ON j.id = tk.job_id WHERE tk.state = :st AND (j.state = 'running' "
                         "OR (tk.resource = 'coordinator' AND j.state = 'queued' "
                         "AND NOT j.paused)) "
                         "GROUP BY tk.resource", st=state.value)]  # fmt: skip
        oldest = [float(at) for _, _, at in jobs if at is not None]
        wait = self._wall() - oldest[0] if oldest else 0.0
        return QueueStats({state: int(n) for state, n, _ in jobs},
                          {(state.value, resource): int(n) for state, resource, n in tasks},
                          max(wait, 0.0))  # fmt: skip

    def jobs(self) -> list[JobStatus]:
        with self._txn(write=False) as t:
            rows = t.run(
                "SELECT id, owner, state, submitted_at, seq, paused FROM {s}.jobs ORDER BY seq"
            )
            active = [row[0] for row in rows if row[2] in _ACTIVE]  # in order: their places
            places = {job_id: n for n, job_id in enumerate(active)}
            return _statuses(t, rows, places)


#: A question's Ask, as :func:`_ask` reads it back.
_ASK_COLUMNS: Final = "q.key, q.text, q.options, q.suggestion, q.evidence, q.free"


def _ask(*row: Any) -> Ask:
    """The Ask of :data:`_ASK_COLUMNS`."""
    key, text, options, suggestion, evidence, free = row
    return Ask(key, text, tuple(options or ()), suggestion, evidence, free)


def close_quietly(conn: pg8000.native.Connection) -> None:
    with suppress(Exception):  # a broken connection is closed as far as it goes
        conn.close()


def quoted_schema(schema: str) -> str:
    """``schema`` checked and quoted for SQL, so that names such as "user" work too."""
    if not _SCHEMA_NAME.fullmatch(schema):
        raise ValueError(f"schema must be a lower-case SQL name, got {schema!r}")
    return f'"{schema}"'


def read_password(path: Path) -> str:
    """The database password kept in ``path`` (its first line; UTF-8, with or without a
    byte-order mark, or UTF-16 as Windows PowerShell 5.1 writes it)."""
    if not (password := first_line(path)):
        raise ValueError(f"{path} holds no password")
    return password


def parse_dsn(dsn: str) -> tuple[str, str, int, str]:
    """``user@host:port/database``'s user, host, port and database. A host that is a full
    path is the folder of the server's Unix socket, as for PostgreSQL's own programs."""
    user, sep, rest = dsn.partition("@")
    hostport, sep2, database = rest.rpartition("/")
    host, sep3, port = hostport.rpartition(":")
    if not (sep and sep2 and sep3 and user and host and database and port.isdigit()):
        raise ValueError(f"expected user@host:port/database, got {dsn!r}")
    return user, host, int(port), database


def connect_from_dsn(
    dsn: str, password: str | None = None, *, timeout: float | None = None
) -> Callable[[], pg8000.native.Connection]:
    """A ``connect`` for :class:`PostgresOrchestrator` from ``user@host:port/database``.
    The password, if the server asks for one, is passed apart (the CLI reads ``PGPASSWORD``)
    so it never sits in a command line or a log. ``timeout``: the most a call waits on the
    server, in seconds (None: no limit)."""
    user, host, port, database = parse_dsn(dsn)
    if host.startswith("/"):
        return lambda: pg8000.native.Connection(
            user, unix_sock=f"{host}/.s.PGSQL.{port}", database=database, password=password,
            timeout=timeout)  # fmt: skip
    return lambda: pg8000.native.Connection(
        user, host=host, port=port, database=database, password=password, timeout=timeout
    )


class _ExpiredError(Exception):
    """The held task's lease ran out (internal: becomes LeaseLostError)."""


class _Txn:
    """One transaction: ``{s}`` in SQL is the schema; ``now`` its time."""

    def __init__(self, conn: pg8000.native.Connection, schema: str, now: float) -> None:
        self.conn, self.s, self.now = conn, schema, now

    def run(self, sql: str, **params: Any) -> list[list[Any]]:
        rows: list[list[Any]] | None = self.conn.run(sql.replace("{s}", self.s), **params)
        return rows or []

    def one(self, sql: str, **params: Any) -> Any:
        return self.run(sql, **params)[0][0]

    def event(self, job_id: str, text: str) -> None:
        self.run("INSERT INTO {s}.job_events (job_id, event) VALUES (:j, :e)", j=job_id, e=text)


def _append(
    t: _Txn, job_id: str, images: Sequence[ImageSpec], first: int = 0, first_task: int = 0
) -> None:
    """Add ``images`` to the job, numbered from ``first`` (their tasks, from
    ``first_task``), each on its first stage with its tasks ready."""
    # One statement per table, from arrays: a 50-image job has thousands of tasks.
    t.run(
        "INSERT INTO {s}.images (job_id, idx, name, n_stages, state) "
        "SELECT :j, CAST(:f AS int) + idx - 1, name, n, 'waiting' "
        "FROM unnest(CAST(:names AS text[]), CAST(:ns AS int[])) "
        "WITH ORDINALITY AS u(name, n, idx)",
        j=job_id,
        f=first,
        names=[i.name for i in images],
        ns=[len(i.stages) for i in images],
    )
    rows = [
        (i, s, k, stage.kind, stage.resource.value, stage.whole_job, stage.spare)
        for i, image in enumerate(images, first)
        for s, stage in enumerate(image.stages)
        for k in range(stage.tasks)
    ]
    t.run(
        "INSERT INTO {s}.tasks (id, job_id, image_idx, stage, idx, kind, resource, "
        "whole_job, spares, state, ready_seq) "
        "SELECT :j || '.' || (CAST(:f AS int) + n - 1), :j, i, st, k, kind, r, wj, sp, "
        "CASE WHEN st = 0 THEN 'ready' ELSE 'blocked' END, "
        "CASE WHEN st = 0 THEN base.b + k ELSE 0 END "
        "FROM unnest(CAST(:i AS int[]), CAST(:st AS int[]), CAST(:k AS int[]), "
        "CAST(:kind AS text[]), CAST(:r AS text[]), CAST(:wj AS boolean[]), "
        "CAST(:sp AS boolean[])) WITH ORDINALITY AS u(i, st, k, kind, r, wj, sp, n), "
        "(SELECT nextval('{s}.ready_seq') * 1000000 AS b) base",
        j=job_id,
        f=first_task,
        i=[r[0] for r in rows],
        st=[r[1] for r in rows],
        k=[r[2] for r in rows],
        kind=[r[3] for r in rows],
        r=[r[4] for r in rows],
        wj=[r[5] for r in rows],
        sp=[r[6] for r in rows],
    )
    t.run(
        "UPDATE {s}.images i SET left_tasks = c.n, stage_tasks = c.n, stage_kind = c.kind, "
        "total_tasks = c.total FROM (SELECT image_idx, count(*) AS total, "
        "count(*) FILTER (WHERE stage = 0) AS n, "
        "min(kind) FILTER (WHERE stage = 0) AS kind "
        "FROM {s}.tasks WHERE job_id = :j AND image_idx >= :f GROUP BY image_idx) c "
        "WHERE i.job_id = :j AND i.idx = c.image_idx",
        j=job_id,
        f=first,
    )


def _start_over(t: _Txn, job_id: str, image: int) -> None:
    t.run(
        "UPDATE {s}.images SET state = 'waiting', message = '', done_tasks = 0, "
        "node = NULL WHERE job_id = :j AND idx = :i",
        j=job_id,
        i=image,
    )
    t.run(
        "UPDATE {s}.tasks SET state = 'blocked', attempts = 0, worker = '', "
        "progress = 0, spare = '' WHERE job_id = :j AND image_idx = :i",
        j=job_id,
        i=image,
    )
    _open_stage(t, job_id, image, 0)


def _next_stage(t: _Txn, job_id: str, image: int, stage: int) -> None:
    """Open the image's ``stage``, or, for a whole-job stage, hold the image there until
    every image of the job has reached it or ended."""
    n, whole, kind = t.run(
        "SELECT count(*), bool_or(whole_job), min(kind) FROM {s}.tasks WHERE job_id = :j "
        "AND image_idx = :i AND stage = :st",
        j=job_id,
        i=image,
        st=stage,
    )[0]
    if not whole:
        _open_stage(t, job_id, image, stage)
        return
    t.run(
        "UPDATE {s}.images SET stage = :st, left_tasks = :n, stage_tasks = :n, "
        "stage_kind = :k, message = :m WHERE job_id = :j AND idx = :i",
        st=stage,
        n=n,
        k=kind,
        m=WAITING_FOR_JOB,
        j=job_id,
        i=image,
    )
    _release(t, job_id)


def _release(t: _Txn, job_id: str) -> None:
    """Open the whole-job stages that every image of the job has reached or ended."""
    rows = t.run(
        "WITH behind AS (SELECT min(stage) AS st FROM {s}.images WHERE job_id = :j "
        "AND state <> ALL(CAST(:ended AS text[]))) "
        "SELECT i.idx, i.stage FROM {s}.images i, behind WHERE i.job_id = :j "
        "AND i.state <> ALL(CAST(:ended AS text[])) AND i.stage <= behind.st "
        "AND EXISTS (SELECT 1 FROM {s}.tasks tk WHERE tk.job_id = i.job_id "
        "AND tk.image_idx = i.idx AND tk.stage = i.stage AND tk.whole_job "
        "AND tk.state = 'blocked') ORDER BY i.idx",
        j=job_id,
        ended=list(_ENDED),
    )
    for idx, stage in rows:
        _open_stage(t, job_id, idx, stage)


def _open_stage(t: _Txn, job_id: str, image: int, stage: int) -> None:
    n, kind = t.run(
        "WITH base AS (SELECT nextval('{s}.ready_seq') * 1000000 AS b), "
        "opened AS (UPDATE {s}.tasks SET state = 'ready', ready_seq = base.b + idx "
        "FROM base WHERE job_id = :j AND image_idx = :i AND stage = :st RETURNING kind) "
        "SELECT count(*), min(kind) FROM opened",
        j=job_id,
        i=image,
        st=stage,
    )[0]
    t.run(
        "UPDATE {s}.images SET stage = :st, left_tasks = :n, stage_tasks = :n, "
        "stage_kind = COALESCE(:k, ''), message = '' WHERE job_id = :j AND idx = :i",
        st=stage,
        n=n,
        k=kind,
        j=job_id,
        i=image,
    )


def _statuses(
    t: _Txn, rows: list[list[Any]], places: Mapping[str, int | None], job_id: str | None = None
) -> list[JobStatus]:
    """The status of the jobs in ``rows`` (every job, or ``job_id``'s, when it is given):
    their images' kept
    counts, the progress of the few tasks running, and their events, each in one statement
    for all the jobs, not one per job."""
    images: dict[str, list[list[Any]]] = {}
    for r in t.run(
        "SELECT job_id, idx, name, n_stages, state, stage, left_tasks, message, total_tasks, "
        "done_tasks, stage_tasks, stage_kind FROM {s}.images "
        "WHERE (CAST(:j AS text) IS NULL OR job_id = :j) "
        "ORDER BY job_id, idx",
        j=job_id,
    ):
        images.setdefault(r[0], []).append(r[1:])
    running: dict[str, dict[int, float]] = {}
    for j, i, p in t.run(
        "SELECT job_id, image_idx, sum(progress) FROM {s}.tasks "
        "WHERE state = 'leased' AND (CAST(:j AS text) IS NULL OR job_id = :j) "
        "GROUP BY job_id, image_idx",
        j=job_id,
    ):
        running.setdefault(j, {})[i] = p
    events: dict[str, list[str]] = {}
    for j, e in t.run(
        "SELECT job_id, event FROM {s}.job_events "
        "WHERE (CAST(:j AS text) IS NULL OR job_id = :j) ORDER BY job_id, n",
        j=job_id,
    ):
        events.setdefault(j, []).append(e)
    return [
        _status(
            row,
            places.get(row[0]),
            images.get(row[0], []),
            running.get(row[0], {}),
            events.get(row[0], []),
        )
        for row in rows
    ]


def _status(
    row: list[Any],
    position: int | None,
    image_rows: list[list[Any]],
    running: dict[int, float],
    events: list[str],
) -> JobStatus:
    job_id, owner, state, submitted_at, _, paused = row
    images = []
    for idx, name, n_stages, image_state, at_stage, left, last_message, *counts in image_rows:
        total, done, in_stage, kind = counts
        stage, message = at_stage, last_message
        if image_state in _ENDED:
            stage = n_stages
        elif not message:
            message = f"{kind}: {in_stage - left} of {in_stage} done"
        progress = 1.0 if image_state == "succeeded" else (done + running.get(idx, 0.0)) / total
        images.append(
            ImageStatus(name, ImageState(image_state), stage, done, total, progress, message)
        )
    return JobStatus(
        job_id,
        owner,
        JobState(state),
        submitted_at,
        position,
        tuple(images),
        tuple(events),
        paused,
    )
