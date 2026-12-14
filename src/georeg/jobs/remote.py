"""Workers on other machines: the coordinator serves the worker side of the queue over
gRPC (plan, Phase 5; SRS FR-JOB-003, NFR-OPS-012).

A worker machine needs only the coordinator's address and a worker token an administrator
issued for it (:mod:`georeg.coordinator.worker_tokens`), never a database login. On every
site the calls go through the organization's NGINX, which terminates TLS with the site's
certificate and passes gRPC over HTTP/2 to the coordinator (``grpc_pass``); the coordinator
can also serve TLS itself where there is no NGINX in front.

The service is :class:`WorkerService`, at ``/georeg.WorkerQueue/<Method>``; its client
is :class:`RemoteQueue`, a :class:`~georeg.jobs.orchestrator.WorkerQueue` a
:class:`~georeg.jobs.worker.Worker` and the task handlers run on unchanged. Messages are
JSON objects (a reply is ``{"r": <result>}``), so the service needs no generated code.

What the token allows, checked on every call:

* **its own workers only**: a worker is named after its machine, or
  ``<machine>/<resource>``, and the machine must be the token's. A lease is checked
  against the queue before anything is done with it, and the queue's own record of the
  task (its job, image and stage) is used, never the one the caller sent;
* **its own jobs only**: the job a worker reads (the payload, answers, status) or logs to
  must be the job of a task it holds at that moment;
* **no user actions**: submitting, pausing, stopping, deleting and answering stay with the
  API and its users.

A worker's audit entries (task failures, questions asked, data read in restricted mode)
are sent to the coordinator's log through the same service, as ``worker/<resource>``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import re
import ssl
import threading
import time
from collections.abc import Callable, Mapping
from concurrent import futures
from pathlib import Path
from typing import Any, Final, NoReturn
from urllib.parse import urlsplit

import grpc

from georeg.audit import AuditLog, Outcome
from georeg.connectors.inside import address_of
from georeg.jobs.model import (
    Ask,
    ImageState,
    ImageStatus,
    JobState,
    JobStatus,
    Lease,
    Resource,
    check_worker_resource,
)
from georeg.jobs.nodes import MemoryNodeStore, NodeReport, NodeStore
from georeg.jobs.orchestrator import (
    JobError,
    JobStateError,
    LeaseLostError,
    Orchestrator,
    UnknownJobError,
)

log = logging.getLogger(__name__)

SERVICE: Final = "georeg.WorkerQueue"
#: The largest message either side takes: a job's payload is at most 8 MB.
MAX_MESSAGE: Final = 16 * 1024 * 1024
#: How long a call may take before the worker gives up on it and tries again later.
CALL_TIMEOUT_S: Final = 60.0
_OPTIONS: Final = [
    ("grpc.max_send_message_length", MAX_MESSAGE),
    ("grpc.max_receive_message_length", MAX_MESSAGE),
    ("grpc.keepalive_time_ms", 30_000),
    ("grpc.keepalive_permit_without_calls", 0),
]
#: The kind of a refusal, in the trailing metadata, so the client raises the same error the
#: queue did.
_KIND: Final = "georeg-error"
_ACTOR = re.compile(r"worker/(gpu|cpu)")


class RemoteError(JobError):
    """The coordinator refused a call for a reason other than the queue's own: a token it
    does not know, a call the token does not allow, or a request it cannot read (a worker
    of another version). Never a reason to fail an image for good: the task is tried
    again."""


class _MalformedError(Exception):
    """A request the service cannot read: a field missing, of the wrong type, or unknown."""


# ------------------------------------------------------------------------------- wire


def _lease_out(lease: Lease) -> dict[str, Any]:
    return dataclasses.asdict(lease)


def _lease_in(d: Mapping[str, Any]) -> Lease:
    try:
        lease = Lease(**d)
        return dataclasses.replace(lease, resource=Resource(lease.resource))
    except (TypeError, ValueError) as exc:
        raise _MalformedError(f"not a lease: {exc}") from None


def _status_out(s: JobStatus) -> dict[str, Any]:
    return dataclasses.asdict(s)


def _status_in(d: Mapping[str, Any]) -> JobStatus:
    images = tuple(ImageStatus(**{**i, "state": ImageState(i["state"])}) for i in d["images"])
    return JobStatus(**{**d, "state": JobState(d["state"]), "images": images,
                        "events": tuple(d["events"])})  # fmt: skip


def _encode(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def _decode(data: bytes) -> Any:
    return json.loads(data)


# ----------------------------------------------------------------------------- server

Context = grpc.ServicerContext


class _RefusedError(Exception):
    def __init__(self, code: grpc.StatusCode, kind: str, message: str) -> None:
        super().__init__(message)
        self.code, self.kind = code, kind


_ERRORS: Final[tuple[tuple[type[Exception], grpc.StatusCode, str], ...]] = (
    (LeaseLostError, grpc.StatusCode.FAILED_PRECONDITION, "lease-lost"),
    (UnknownJobError, grpc.StatusCode.NOT_FOUND, "unknown-job"),
    (JobStateError, grpc.StatusCode.FAILED_PRECONDITION, "job-state"),
    (ValueError, grpc.StatusCode.INVALID_ARGUMENT, "invalid"),
)
_METHODS: Final = ("Claim", "Renew", "Complete", "Fail", "Ask", "Answers", "Payload", "Status",
                   "Log", "Record", "Anchor", "Report")  # fmt: skip
#: What workers record in the audit log; the service keeps nothing else from them.
WORKER_ACTIONS: Final = frozenset(
    {"worker.start", "worker.stop", "task.failed", "task.ask", "image.graded", "image.exported"}
)


class WorkerService:
    """The worker side of ``queue``, for the machines ``check`` (a worker token's secret
    to its machine's name, or None) lets in. Audit entries from workers go to ``audit``."""

    def __init__(
        self,
        queue: Orchestrator,
        check: Callable[[str | None], str | None],
        audit: AuditLog,
        nodes: NodeStore | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.queue, self._check, self.audit = queue, check, audit
        self.nodes, self._clock = nodes or MemoryNodeStore(), clock

    # Each method takes the request's JSON object and the caller's machine.

    def _own(self, machine: str, d: Mapping[str, Any]) -> Lease:
        """The lease sent, if it names one of ``machine``'s workers. The queue itself checks
        that this worker holds the task, for this try, when it renews or settles it; and it
        acts on the task by its id, so the job and image the lease names do not matter."""
        lease = _lease_in(d)
        if not _owns(machine, lease.worker):
            raise _not_theirs(machine, lease.worker)
        return lease

    def _held(self, machine: str, d: Mapping[str, Any]) -> Lease:
        """The task as the queue holds it, if ``machine``'s worker holds it now: for reads
        and log lines, which name the job, so the job is taken from the queue."""
        return self.queue.check(self._own(machine, d))

    def claim(self, machine: str, r: Mapping[str, Any]) -> object:
        worker, resource = str(r["worker"]), check_worker_resource(r["resource"])
        if not _owns(machine, worker):
            raise _not_theirs(machine, worker)
        lease = self.queue.claim(worker, resource)
        return None if lease is None else _lease_out(lease)

    def renew(self, machine: str, r: Mapping[str, Any]) -> object:
        p = r.get("progress")
        progress = None if p is None else float(p)
        lease = self.queue.renew(self._own(machine, r["lease"]), progress, str(r["message"]))
        return _lease_out(lease)

    def complete(self, machine: str, r: Mapping[str, Any]) -> object:
        self.queue.complete(self._own(machine, r["lease"]))
        return None

    def fail(self, machine: str, r: Mapping[str, Any]) -> object:
        self.queue.fail(self._own(machine, r["lease"]), str(r["error"]), retry=bool(r["retry"]))
        return None

    def ask(self, machine: str, r: Mapping[str, Any]) -> object:
        a = r["ask"]
        ask = Ask(**{**a, "options": tuple(a["options"])})
        return self.queue.ask(self._own(machine, r["lease"]), ask)

    def answers(self, machine: str, r: Mapping[str, Any]) -> object:
        return self.queue.answers(self._held(machine, r["lease"]).job_id, str(r["image"]))

    def payload(self, machine: str, r: Mapping[str, Any]) -> object:
        return self.queue.payload(self._held(machine, r["lease"]).job_id)

    def status(self, machine: str, r: Mapping[str, Any]) -> object:
        return _status_out(self.queue.status(self._held(machine, r["lease"]).job_id))

    def log(self, machine: str, r: Mapping[str, Any]) -> object:
        self.queue.log(self._held(machine, r["lease"]).job_id, str(r["event"]))
        return None

    def record(self, machine: str, r: Mapping[str, Any]) -> object:
        actor, action = str(r["actor"]), str(r["action"])
        if not _ACTOR.fullmatch(actor):
            raise _MalformedError(f"a worker records as worker/gpu or worker/cpu, not {actor!r}")
        if action not in WORKER_ACTIONS:
            raise _MalformedError(f"a worker does not record {action!r}")
        subject, detail, ms = r.get("subject") or {}, r.get("detail") or {}, r.get("duration_ms")
        if not isinstance(subject, dict) or not isinstance(detail, dict):
            raise _MalformedError("an entry's subject and detail are JSON objects")
        if ms is not None and not isinstance(ms, int | float):
            raise _MalformedError("an entry's duration is a number of milliseconds")
        outcome: Outcome = "failed" if r.get("outcome") == "failed" else "ok"
        self.audit.record(actor, action, outcome, subject=subject,
                          detail={**detail, "machine": machine}, duration_ms=ms)  # fmt: skip
        return None

    def anchor(self, machine: str, r: Mapping[str, Any]) -> object:
        """The audit log's head, noted for an image of a job the worker holds a task of."""
        held = self._held(machine, r["lease"])
        return self.audit.anchor(f"job {held.job_id} {str(r['image'])[:100]}")

    def report(self, machine: str, r: Mapping[str, Any]) -> object:
        """The machine's health and speeds (:mod:`georeg.jobs.nodes`), as its own."""
        try:
            report = NodeReport.from_json(r["report"])
        except ValueError as exc:
            raise _MalformedError(str(exc)) from None
        if report.machine != machine:
            raise _not_theirs(machine, report.machine)
        self.nodes.report(report, self._clock())
        return None

    def _call(self, method: Callable[[str, Mapping[str, Any]], object],
              request: Any, context: Context) -> object:  # fmt: skip
        metadata = dict(context.invocation_metadata())
        scheme, _, secret = str(metadata.get("authorization", "")).partition(" ")
        machine = self._check(secret.strip() if scheme.lower() == "bearer" else None)
        if machine is None:
            _abort(
                context,
                grpc.StatusCode.UNAUTHENTICATED,
                "denied",
                "no valid worker token: an administrator issues one for this machine",
            )
        try:
            if not isinstance(request, dict):
                raise _MalformedError("a request is a JSON object")
            return {"r": method(machine, request)}
        except _RefusedError as exc:
            _abort(context, exc.code, exc.kind, str(exc))
        except _MalformedError as exc:
            _abort(context, grpc.StatusCode.INVALID_ARGUMENT, "malformed", str(exc))
        except Exception as exc:
            for kind, code, name in _ERRORS:  # the queue's own errors first
                if isinstance(exc, kind):
                    _abort(context, code, name, str(exc))
            if isinstance(exc, (KeyError, TypeError)):  # a field missing or of a wrong type
                _abort(context, grpc.StatusCode.INVALID_ARGUMENT, "malformed",
                       f"a malformed request: {type(exc).__name__}: {exc}")  # fmt: skip
            log.exception("worker call %s failed", method.__name__)
            _abort(
                context,
                grpc.StatusCode.INTERNAL,
                "internal",
                "the coordinator could not carry out the call: see its log",
            )

    def handler(self) -> grpc.GenericRpcHandler:
        methods = {  # the names in _METHODS
            "Claim": self.claim, "Renew": self.renew, "Complete": self.complete,
            "Fail": self.fail, "Ask": self.ask, "Answers": self.answers,
            "Payload": self.payload, "Status": self.status, "Log": self.log,
            "Record": self.record, "Anchor": self.anchor, "Report": self.report,
        }  # fmt: skip

        def bind(m: Callable[[str, Mapping[str, Any]], object]) -> grpc.RpcMethodHandler[Any, Any]:
            return grpc.unary_unary_rpc_method_handler(
                lambda req, ctx: self._call(m, req, ctx),
                request_deserializer=_decode,
                response_serializer=_encode,
            )

        return grpc.method_handlers_generic_handler(
            SERVICE, {name: bind(m) for name, m in methods.items()}
        )


def _not_theirs(machine: str, worker: str) -> _RefusedError:
    return _RefusedError(grpc.StatusCode.PERMISSION_DENIED, "denied",
                         f"worker {worker!r} is not machine {machine!r}'s")  # fmt: skip


def _owns(machine: str, worker: str) -> bool:
    """Whether ``worker`` is ``machine``'s: named after it, or ``<machine>/<resource>``."""
    name, sep, rest = worker.partition("/")
    return name == machine and (not sep or (bool(rest) and "/" not in rest))


def _abort(context: Context, code: grpc.StatusCode, kind: str, message: str) -> NoReturn:
    context.set_trailing_metadata(((_KIND, kind),))
    context.abort(code, message)
    raise AssertionError("unreachable")  # abort raises


def serve_workers(
    service: WorkerService,
    address: str,
    *,
    tls: tuple[bytes, bytes] | None = None,
    threads: int = 32,
) -> tuple[grpc.Server, int]:
    """Start serving ``service`` on ``address`` (``host:port``, port 0 for any free one);
    returns the started server (``.stop(grace)`` ends it) and its port. ``tls`` is the
    certificate chain and key (PEM) for a coordinator with no NGINX in front; without it
    the server speaks plain HTTP/2, for NGINX (or a test) on the same machine or network
    to reach."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=threads,
                                                    thread_name_prefix="worker-rpc"),
                         options=_OPTIONS)  # fmt: skip
    server.add_generic_rpc_handlers((service.handler(),))
    if tls is None:
        port = server.add_insecure_port(address)
    else:
        port = server.add_secure_port(address, grpc.ssl_server_credentials([tls]))
    if port == 0:
        raise ValueError(f"cannot listen on {address}")
    server.start()
    return server, port


# ----------------------------------------------------------------------------- client


def _target(url: str) -> tuple[str, bool]:
    """``host:port`` and whether to use TLS, for a coordinator address: ``https://host``
    (port 443 unless given), or ``http://host:port`` for this machine only."""
    parts = urlsplit(url)
    if (parts.scheme not in ("https", "http") or not parts.hostname
            or parts.path not in ("", "/") or parts.query or parts.username):  # fmt: skip
        raise ValueError(f"the coordinator's address is https://host[:port], got {url!r}")
    tls = parts.scheme == "https"
    if not tls and not _loopback(parts.hostname):
        raise ValueError("plain http reaches only this machine: give the coordinator's "
                         "https:// address (through the site's NGINX)")  # fmt: skip
    return host_port(parts.hostname, parts.port or (443 if tls else 80)), tls


def host_port(host: str, port: int) -> str:
    """``host:port``, an IPv6 host in brackets."""
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def system_cas() -> bytes | None:
    """This machine's trusted CA certificates (PEM), where a site installs its own CA:
    the OpenSSL bundle (``SSL_CERT_FILE`` or the system's) and, on Windows, the system
    store. gRPC would otherwise trust only the public CAs it ships with. None: none found
    (gRPC's own are used)."""
    pem = b""
    paths = ssl.get_default_verify_paths()
    for f in (os.environ.get("SSL_CERT_FILE"), paths.cafile, paths.openssl_cafile):
        if f and Path(f).is_file():
            with contextlib.suppress(OSError):
                return Path(f).read_bytes()
    ctx = ssl.create_default_context()  # no bundle file (Windows): the system store
    for der in ctx.get_ca_certs(binary_form=True):
        pem += ssl.DER_cert_to_PEM_cert(der).encode()
    return pem or None


def _loopback(host: str) -> bool:
    return host == "localhost" or ((a := address_of(host)) is not None and a.is_loopback)


class RemoteQueue:
    """A :class:`~georeg.jobs.orchestrator.WorkerQueue` on the coordinator at ``url``,
    reached with the worker ``token``; ``ca`` is the PEM of the site's CA when this
    machine's trust store (:func:`system_cas`) does not hold it.

    The client remembers the tasks it holds, so that a handler's reads of its job (the
    payload, answers, status) and its log lines are sent with the lease that allows them."""

    def __init__(self, url: str, token: str, *, ca: bytes | None = None) -> None:
        target, tls = _target(url)
        if tls:
            creds = grpc.ssl_channel_credentials(root_certificates=ca or system_cas())
            self._channel = grpc.secure_channel(target, creds, options=_OPTIONS)
        else:
            self._channel = grpc.insecure_channel(target, options=_OPTIONS)
        self._auth = (("authorization", f"Bearer {token}"),)
        self._stubs = {m: self._channel.unary_unary(f"/{SERVICE}/{m}", request_serializer=_encode,
                                                    response_deserializer=_decode)
                       for m in _METHODS}  # fmt: skip
        self._held: dict[str, Lease] = {}
        self._lock = threading.Lock()

    def close(self) -> None:
        self._channel.close()

    def _call(self, method: str, request: Mapping[str, Any]) -> Any:
        try:
            reply = self._stubs[method](request, timeout=CALL_TIMEOUT_S, metadata=self._auth)
        except grpc.RpcError as exc:
            raise _error(exc) from None
        if not isinstance(reply, dict) or "r" not in reply:
            raise RemoteError(f"the coordinator answered {method} with no result")
        return reply["r"]

    def _keep(self, lease: Lease, *, renewed: bool = False) -> Lease:
        """Note ``lease`` as held; a renewal only while its task still is (a renewal
        answered after the task was reported must not bring it back)."""
        with self._lock:
            if not renewed or lease.task_id in self._held:
                self._held[lease.task_id] = lease
        return lease

    def _drop(self, lease: Lease) -> None:
        with self._lock:
            self._held.pop(lease.task_id, None)

    def _for_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            held = [x for x in self._held.values() if x.job_id == job_id]
        lease = max(held, key=lambda x: x.expires_at, default=None)  # the freshest
        if lease is None:
            raise LeaseLostError(f"this worker holds no task of job {job_id}")
        return _lease_out(lease)

    def claim(self, worker: str, resource: Resource) -> Lease | None:
        found = self._call("Claim", {"worker": worker, "resource": str(resource)})
        return None if found is None else self._keep(_lease_in(found))

    def renew(self, lease: Lease, progress: float | None = None, message: str = "") -> Lease:
        try:
            got = self._call("Renew", {"lease": _lease_out(lease), "progress": progress,
                                       "message": message})  # fmt: skip
        except LeaseLostError:
            self._drop(lease)
            raise
        return self._keep(_lease_in(got), renewed=True)

    def _settle(self, method: str, lease: Lease, **more: object) -> Any:
        try:
            return self._call(method, {"lease": _lease_out(lease), **more})
        finally:  # settled or not, a worker reports a task once
            self._drop(lease)

    def complete(self, lease: Lease) -> None:
        self._settle("Complete", lease)

    def fail(self, lease: Lease, error: str, *, retry: bool = True) -> None:
        self._settle("Fail", lease, error=error, retry=retry)

    def ask(self, lease: Lease, ask: Ask) -> str:
        return str(self._settle("Ask", lease, ask=dataclasses.asdict(ask)))

    def answers(self, job_id: str, image: str) -> dict[str, str]:
        got = self._call("Answers", {"lease": self._for_job(job_id), "image": image})
        return {str(k): str(v) for k, v in got.items()}

    def payload(self, job_id: str) -> str:
        return str(self._call("Payload", {"lease": self._for_job(job_id)}))

    def status(self, job_id: str) -> JobStatus:
        return _status_in(self._call("Status", {"lease": self._for_job(job_id)}))

    def log(self, job_id: str, event: str) -> None:
        self._call("Log", {"lease": self._for_job(job_id), "event": event})

    def record(self, entry: Mapping[str, object]) -> None:
        """Keep an audit entry (:meth:`AuditLog.record`'s arguments) in the coordinator's log."""
        self._call("Record", entry)

    def report(self, report: NodeReport) -> None:
        """Send this machine's report (:mod:`georeg.jobs.nodes`)."""
        self._call("Report", {"report": report.to_json()})

    def anchor(self, job_id: str, image: str) -> str | None:
        """The coordinator's log head, noted there for ``image`` of a job of a held task."""
        head = self._call("Anchor", {"lease": self._for_job(job_id), "image": image})
        return head if isinstance(head, str) else None


class RemoteAuditLog(AuditLog):
    """A worker's audit log, kept by the coordinator: each entry is sent as it is recorded.
    Like every audit log it never raises; an entry that cannot be sent is logged here."""

    durable = False

    def __init__(self, queue: RemoteQueue) -> None:
        super().__init__()
        self._queue = queue

    def record(
        self,
        actor: str,
        action: str,
        outcome: Outcome = "ok",
        *,
        subject: Mapping[str, object] | None = None,
        detail: Mapping[str, object] | None = None,
        duration_ms: float | None = None,
    ) -> None:
        try:
            self._queue.record({"actor": actor, "action": action, "outcome": outcome,
                                "subject": subject, "detail": detail,
                                "duration_ms": duration_ms})  # fmt: skip
        except Exception:
            log.warning("audit entry %s not sent to the coordinator", action, exc_info=True)

    def anchor(self, where: str) -> str | None:
        """The coordinator's log head, noted there for ``where`` (``job <id> <image>``,
        for an image of a task this worker holds); None when it cannot be had."""
        job_id, _, image = where.removeprefix("job ").partition(" ")  # as MissionTasks notes it
        try:
            return self._queue.anchor(job_id, image)
        except Exception:
            log.warning("audit head not anchored at the coordinator", exc_info=True)
            return None


def _error(exc: grpc.RpcError) -> Exception:
    """The error a refused call raises here: the queue's own, or :class:`RemoteError`."""
    call: Any = exc  # a grpc.Call as well
    kind = dict(call.trailing_metadata() or ()).get(_KIND, "")
    message = str(call.details() or call.code())
    for error, _, name in _ERRORS:
        if kind == name:
            return error(message)
    if call.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
        return ConnectionError(f"the coordinator cannot be reached: {message}")
    return RemoteError(message)


def read_token(path: Path) -> str:
    """The worker token on ``path``'s first line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    token = lines[0].strip() if lines else ""
    if not token:
        raise ValueError(f"{path} holds no worker token")
    return token


__all__ = ["SERVICE", "RemoteAuditLog", "RemoteError", "RemoteQueue", "WorkerService",
           "read_token", "serve_workers"]  # fmt: skip
