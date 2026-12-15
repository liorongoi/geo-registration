"""Prometheus metrics: the queue and the worker machines, scraped from the coordinator
(SRS NFR-REL-002, NFR-EFF-009, NFR-OPS-005; plan, Phase 5, ADR 0017).

Served on a port of their own (``georeg serve --metrics-port``), apart from the signed-in
API: Prometheus asks without a session. Only this machine and the networks named with
``--metrics-allow`` are answered. The text is Prometheus' exposition format 0.0.4, written
here (no client library): every value is read from the queue and the machines' latest
reports when scraped, so nothing is kept between scrapes.

What a scrape shows: jobs by state; the admitted jobs' ready and leased tasks by resource
(the queue depth the autoscaler scales the workers on: the work workers can take now); how
long the oldest queued job has waited; whether each machine reported lately; and for each
machine that did, its GPU memory, RAM, free disk by storage root, its workers busy and
idle, and its seconds per task by kind (a matcher's tile batches per second are its
inverse).
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final

from georeg.jobs.model import QueueStats, Resource, TaskState
from georeg.jobs.nodes import OFFLINE_S, Node, WorkerState

log = logging.getLogger(__name__)

#: Prometheus' content type for the text format.
CONTENT_TYPE: Final = "text/plain; version=0.0.4; charset=utf-8"
_MB: Final = 1024 * 1024

#: The task counts always shown, zero or not, so that the autoscaler's series never vanish.
_TASK_SERIES: Final = tuple((s.value, r.value) for s in (TaskState.READY, TaskState.LEASED)
                            for r in Resource)  # fmt: skip


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class _Text:
    """Prometheus' text format, a metric family at a time."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def family(self, name: str, help_text: str, samples: Iterable[tuple[dict[str, str], float]],
               kind: str = "gauge") -> None:  # fmt: skip
        self.lines += [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]
        for labels, value in samples:
            inside = ",".join(f'{k}="{_label(v)}"' for k, v in labels.items())
            number = str(int(value)) if float(value).is_integer() else repr(float(value))
            self.lines.append(f"{name}{{{inside}}} {number}" if inside else f"{name} {number}")


def render(stats: QueueStats, nodes: Sequence[Node], *, wall: float, clock: float) -> str:
    """The metrics text for ``stats`` and ``nodes``. ``wall`` is now by the wall clock
    (jobs' submission times), ``clock`` by the nodes' store's clock (their reports)."""
    out = _Text()
    out.family("georeg_jobs", "Jobs by state.",
               (({"state": s}, n) for s, n in sorted(stats.jobs.items())))  # fmt: skip
    tasks = {key: stats.tasks.get(key, 0) for key in _TASK_SERIES} | stats.tasks
    out.family("georeg_tasks", "Tasks ready for a worker or leased to one, by resource.",
               (({"state": s, "resource": r}, n)
                for (s, r), n in sorted(tasks.items())))  # fmt: skip
    waited = 0.0 if stats.oldest_queued_at is None else max(wall - stats.oldest_queued_at, 0.0)
    out.family("georeg_queue_wait_seconds",
               "How long the oldest queued job has waited for a place (0: none waits).",
               [({}, round(waited, 3))])  # fmt: skip

    up = [clock - n.seen_at < OFFLINE_S for n in nodes]
    out.family("georeg_node_up", "1 if the machine reported lately, else 0.",
               (({"machine": n.report.machine}, float(u))
                for n, u in zip(nodes, up, strict=True)))  # fmt: skip
    # A silent machine's last report says nothing of now: its health and workers are left
    # out, so that a lost GPU machine's workers are not counted on line.
    reports = [(n.report, {"machine": n.report.machine})
               for n, u in zip(nodes, up, strict=True) if u]  # fmt: skip
    for name, help_text, field in (
        ("georeg_node_gpu_total_bytes", "The machine's GPU memory.", "gpu_total_mb"),
        ("georeg_node_gpu_used_bytes", "GPU memory in use.", "gpu_used_mb"),
        ("georeg_node_ram_total_bytes", "The machine's RAM.", "ram_total_mb"),
        ("georeg_node_ram_available_bytes", "RAM available.", "ram_available_mb"),
        ("georeg_node_ram_budget_bytes", "The workers' RAM budget.", "ram_budget_mb"),
    ):
        out.family(name, help_text, ((m, getattr(r, field) * _MB) for r, m in reports
                                     if getattr(r, field) is not None))  # fmt: skip
    out.family("georeg_node_disk_free_bytes", "Free disk under each storage root.",
               (({**m, "root": root}, mb * _MB) for r, m in reports
                for root, mb in sorted(r.disk_free_mb.items())))  # fmt: skip
    out.family("georeg_node_workers", "The machine's workers, busy or idle, by resource.",
               (({**m, "resource": res, "state": state}, n) for r, m in reports
                for (res, state), n in sorted(_workers(r.workers).items())))  # fmt: skip
    out.family("georeg_task_seconds",
               "Seconds per task of each kind on the machine (moving average).",
               (({**m, "kind": kind}, round(s, 3)) for r, m in reports
                for kind, s in sorted(r.seconds_per_task.items())))  # fmt: skip
    return "\n".join(out.lines) + "\n"


def _workers(workers: Iterable[WorkerState]) -> Counter[tuple[str, str]]:
    return Counter((w.resource, "busy" if w.task_kind else "idle") for w in workers)


class _Allowed:
    """This machine, and the networks given."""

    def __init__(self, networks: Sequence[str]) -> None:
        self.networks = [ipaddress.ip_network(n, strict=False) for n in networks]

    def __call__(self, client: str) -> bool:
        try:
            address = ipaddress.ip_address(client)
        except ValueError:
            return False
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        return address.is_loopback or any(address in n for n in self.networks)


def serve_metrics(
    scrape: Callable[[], str], host: str, port: int, allow: Sequence[str] = ()
) -> ThreadingHTTPServer:
    """Serve ``GET /metrics`` (``scrape()``'s text) on ``host:port`` in a thread, to this
    machine and the networks in ``allow``; returns the server (``shutdown()`` stops it)."""
    allowed = _Allowed(allow)
    failing = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not allowed(self.client_address[0]):
                self._send(HTTPStatus.FORBIDDEN, "metrics are served to this machine and "
                           "the --metrics-allow networks only\n")  # fmt: skip
            elif self.path.split("?")[0] != "/metrics":
                self._send(HTTPStatus.NOT_FOUND, "the metrics are at /metrics\n")
            else:
                try:
                    body = scrape()
                except Exception as exc:
                    # The first failure with its traceback, then a line each until it reads
                    # again: a scrape every 15 s must not flood the logs in an outage.
                    if not failing.is_set():
                        log.exception("the metrics could not be read")
                    else:
                        log.warning("the metrics still cannot be read: %s", exc)
                    failing.set()
                    self._send(HTTPStatus.SERVICE_UNAVAILABLE, "the queue cannot be read now\n")
                else:
                    if failing.is_set():
                        log.info("the metrics can be read again")
                        failing.clear()
                    self._send(HTTPStatus.OK, body, CONTENT_TYPE)

        def _send(self, code: HTTPStatus, body: str, kind: str = "text/plain") -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass  # a scrape every few seconds would fill the log

    bare = host.strip("[]")

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in bare else socket.AF_INET
        daemon_threads = True

    server = Server((bare, port), Handler)
    threading.Thread(target=server.serve_forever, name="metrics", daemon=True).start()
    return server


def scraper(queue_stats: Callable[[], QueueStats], nodes: Callable[[], list[Node]],
            *, clock: Callable[[], float] = time.time) -> Callable[[], str]:  # fmt: skip
    """What :func:`serve_metrics` calls: the queue's counts and the machines, read now."""
    return lambda: render(queue_stats(), nodes(), wall=time.time(), clock=clock())


__all__ = ["CONTENT_TYPE", "render", "scraper", "serve_metrics"]
