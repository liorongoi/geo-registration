"""georeg: register satellite images against an orthophoto.

``georeg register IMAGE ORTHO --dem TILE [TILE ...] --vendor-ce90 M`` runs one image
through the whole chain (orthorectify, match, fit the RPC bias, verify, grade) and writes
a JSON report. With ``--rpc-out`` it also writes the corrected RPC, in the format its file
name says (``_RPC.TXT`` or ``.rpc`` text, ``.RPB``, a GeoTIFF or NITF copy of the image, or
a copy of its DIMAP ``RPC_*.XML``;
see :mod:`georeg.parsers.rpc_write`), for grades A to C only (removing any older file
there otherwise). The exit status is 0 for grades A to C, 2 for D and F, and 1 on errors,
including a corrected RPC that was asked for but could not be written.

``georeg serve [--dsn USER@HOST:PORT/DB] [--root NAME=FOLDER ...] [--workers gpu,cpu]``
runs the coordinator's job API on this machine, over the PostgreSQL queue (password from
``PGPASSWORD``) or, without ``--dsn``, an in-memory queue that a restart empties; with
``--workers`` it also runs the missions' tasks itself (one node).

``georeg worker --dsn USER@HOST:PORT/DB --root NAME=FOLDER ...`` runs missions' tasks from
the PostgreSQL queue on this machine, with its files under the storage roots given.

``georeg gate make FOLDER`` writes a synthetic mission of many images whose truth is known;
``georeg gate run FOLDER`` submits it to a running coordinator, follows it to its end and
checks every image's outputs (:mod:`georeg.gate`); the exit status is 0 when it passes.
"""

from __future__ import annotations

import argparse
import getpass
import ipaddress
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rasterio.errors import RasterioError

from georeg import logs
from georeg.aoi import Aoi, RpcScope
from georeg.audit import AuditLog
from georeg.connectors.http import ConnectorError
from georeg.geometry.ortho import Band
from georeg.geometry.rpc import RpcModel
from georeg.jobs.model import Resource, check_worker_resource
from georeg.jobs.orchestrator import Orchestrator, WorkerQueue
from georeg.jobs.storage import StorageRoots
from georeg.parsers.metadata import parse_band
from georeg.parsers.rpc import RpcFormatError, open_image
from georeg.parsers.rpc_write import IMAGE_COPY, check_image_copy, format_for, write_rpc

if TYPE_CHECKING:
    from georeg.coordinator.api import Access
    from georeg.coordinator.worker_tokens import WorkerTokens
    from georeg.jobs.nodes import NodeReport, NodeStore

from georeg.pipeline import (
    RegisterParams,
    RegisterResult,
    prepare,
    register,
    write_crop,
)
from georeg.qa.grade import Grade, GradeParams
from georeg.qa.report import atomic_write, report, writable_rpc
from georeg.qa.targets import TARGET_RANGE_M
from georeg.qa.verify import VerifyParams


def _target(text: str) -> float:
    value = _positive(text)
    low, high = TARGET_RANGE_M
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(
            f"the mission's CE90 target is {low:g} to {high:g} m, got {text}"
        )
    return value


def _positive(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a positive number, got {text}")
    return value


def _bands(text: str) -> Band:
    try:
        return parse_band(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _input_files(args: argparse.Namespace) -> list[Path]:
    """The input files that exist, with every file GDAL reads with the image (its RPC
    sidecar, DIMAP ``RPC_*.XML``, vendor metadata)."""
    given = (args.image, args.rpc, args.ortho, *args.dem, args.geoid)
    inputs = [p for p in given if p is not None and p.exists()]
    if args.image.exists():
        with open_image(args.image) as src:
            inputs += [Path(f) for f in src.files]
    return inputs


def cmd_register(args: argparse.Namespace) -> int:
    inputs = _input_files(args)
    outputs = [p for p in (args.rpc_out, args.crop_out) if p is not None]
    for o in outputs:
        # samefile, not path equality: macOS and Windows file names ignore case.
        if o.exists() and any(o.samefile(p) for p in inputs):
            raise ValueError("--rpc-out and --crop-out must not overwrite an input file")
    written = [p.resolve() for p in (*outputs, args.out) if p is not None]
    if len(set(written)) < len(written):
        raise ValueError("--rpc-out, --crop-out and --out must be different files")
    if args.crop_out and args.rpc_scope != RpcScope.AOI:
        raise ValueError("--crop-out goes with --rpc-scope aoi")
    fmt = format_for(args.rpc_out) if args.rpc_out else None
    if fmt in IMAGE_COPY:
        if args.rpc_scope == RpcScope.AOI:
            raise ValueError("scope aoi: the image carrying the RPC is the crop (--crop-out); "
                             "give --rpc-out a .txt, .rpc or .rpb name")  # fmt: skip
        check_image_copy(fmt, args.image)  # before the run, not after it
    aoi = Aoi.parse(args.aoi) if args.aoi else None
    for o in outputs:
        # Whatever happens next, no earlier run's output stays there looking current.
        o.unlink(missing_ok=True)
    model, band, heights = prepare(args.image, args.dem, args.geoid, args.rpc, args.bands)
    params = RegisterParams(tile_px=args.tile_px, nodata=args.nodata, scope=args.rpc_scope,
                            aoi_falloff=args.aoi_falloff, band=band,
                            dem_le90_m=args.dem_le90,
                            grade=GradeParams(target_m=args.target_ce90),
                            # The verifier never calls a residual within the target false.
                            verify=VerifyParams(outlier_floor_m=args.target_ce90))  # fmt: skip
    result = register(args.image, args.ortho, heights, model, vendor_ce90_m=args.vendor_ce90,
                      eros_c=args.eros_c, params=params, route=args.route,
                      matcher=args.matcher, aoi=aoi)  # fmt: skip
    out = report(args.image, result, args.target_ce90)
    passed = result.grade.grade < Grade.D
    status = 0 if passed else 2
    if outputs:
        out["rpc_out"] = _write_outputs(args, model, result) if passed else None
        if passed and out["rpc_out"]["error"] is not None:
            status = 1  # asked for a corrected RPC and did not get one
    text = json.dumps(out, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    return status


def _write_outputs(
    args: argparse.Namespace, model: RpcModel, result: RegisterResult
) -> dict[str, Any]:
    """Write the corrected RPC (and, for scope ``aoi``, the cropped image carrying it);
    the report's ``rpc_out`` entry. ``error`` is None when everything asked was written."""
    entry: dict[str, Any] = {
        "path": None,
        "crop_path": None,
        "format": None,
        "format_error_px": None,
        "fold_error_px": None,
        "review": result.grade.review,
        "shift_only": result.shift_only,
        "error": None,
    }
    folded, entry["error"], entry["fold_error_px"] = writable_rpc(model, result)
    if folded is None:
        return entry
    crop = result.aoi.crop if result.aoi is not None else None
    if args.rpc_out:
        fmt = format_for(args.rpc_out)
        try:
            error = atomic_write(args.rpc_out,
                                 lambda p: write_rpc(folded.model, p, args.image, fmt))  # fmt: skip
        except (RpcFormatError, OSError) as e:  # the run's report still goes out
            entry["error"] = f"{type(e).__name__}: {e}" if isinstance(e, OSError) else str(e)
            return entry
        entry["path"] = str(args.rpc_out)
        entry["format"] = str(fmt)
        entry["format_error_px"] = error
    if args.crop_out and crop is not None:
        atomic_write(args.crop_out, lambda p: write_crop(args.image, p, crop, folded.model,
                                                    nodata=args.nodata))  # fmt: skip
        entry["crop_path"] = str(args.crop_out)
    return entry


def _connect(args: argparse.Namespace, timeout: float | None = None) -> Callable[[], Any]:
    """Connections to the database ``--dsn`` names (password from ``--password-file``,
    else ``PGPASSWORD``); a call waits ``timeout`` seconds at most (None: no limit)."""
    from georeg.jobs.postgres import connect_from_dsn  # noqa: PLC0415

    return connect_from_dsn(args.dsn, _password(args), timeout=timeout)


def _lead(args: argparse.Namespace) -> Callable[..., Any] | None:
    """Several coordinators on one database: the one holding the leader's lock runs the
    site's background work (Phase 5); None without a database (this one leads)."""
    if not args.dsn:
        return None
    from georeg.coordinator.leader import TIMEOUT_S, Leadership  # noqa: PLC0415

    connect = _connect(args, timeout=TIMEOUT_S)
    return lambda leads, follows: Leadership(connect, args.schema, leads, follows)


def _pg_store[T](args: argparse.Namespace, store: Callable[..., T], what: str) -> T:
    """``store`` (``what`` it holds) kept in the database ``--dsn`` names."""
    import pg8000.exceptions  # noqa: PLC0415 (the queue's commands only)

    try:
        return store(_connect(args), args.schema)
    except pg8000.exceptions.Error as exc:
        raise ValueError(f"cannot open the {what} at {args.dsn}: {exc}") from exc


def _queue(args: argparse.Namespace) -> Orchestrator:
    """The PostgreSQL queue ``--dsn`` names (password from ``PGPASSWORD``), or none."""
    import pg8000.exceptions  # noqa: PLC0415 (the queue's commands only)

    from georeg.jobs.postgres import PostgresOrchestrator  # noqa: PLC0415

    try:
        return PostgresOrchestrator(_connect(args), schema=args.schema)
    except pg8000.exceptions.Error as exc:
        raise ValueError(f"cannot open the queue at {args.dsn}: {exc}") from exc


def _start_workers(
    orchestrator: WorkerQueue,
    roots: StorageRoots,
    resources: Sequence[Resource],
    name: str,
    audit: AuditLog,
    *,
    send: Callable[[NodeReport], None],
) -> tuple[threading.Event, list[threading.Thread]]:
    """One worker thread per resource, and per GPU on a machine with several CUDA GPUs
    (``<name>/gpu0``, ``<name>/gpu1``, each pinned to its GPU), running missions' tasks,
    each holding back new tasks while its machine is short of memory; and the machine's
    report sent with ``send`` every few seconds. Set the event to stop."""
    from georeg.jobs import Worker  # noqa: PLC0415
    from georeg.jobs.nodes import Headroom, Reporter, Speeds, budget_mb, gather  # noqa: PLC0415
    from georeg.jobs.registration import MissionTasks  # noqa: PLC0415 (loads the engine)

    handlers = MissionTasks(orchestrator, roots, audit).handlers()
    stop = threading.Event()
    speeds = Speeds()  # the machine's, shared by its workers
    budget = budget_mb()
    workers: list[Worker] = []
    gate = threading.Lock()

    def busy() -> bool:
        return any(w.busy for w in workers)

    for r, label, index in _slots(resources):
        hold = Headroom(busy, budget_mb=budget, device=index)
        device = f"cuda:{index}" if label != r else None  # one of several GPUs
        workers.append(Worker(orchestrator, f"{name}/{label}", r, handlers, audit=audit,
                              speeds=speeds, device=device, hold=hold, gate=gate))  # fmt: skip
    threads = []
    for w in workers:
        threads.append(threading.Thread(target=w.run, args=(stop,), name=w.name, daemon=True))
        threads[-1].start()
    Reporter(lambda: gather(name, roots, workers, speeds), send).start(stop)
    return stop, threads


def _slots(resources: Sequence[Resource]) -> list[tuple[Resource, str, int | None]]:
    """Each worker to start: its resource, the last part of its name and the CUDA GPU it
    watches. A GPU worker per CUDA GPU (``gpu0``, ``gpu1``, pinned to it) when there are
    several, unless ``GEOREG_DEVICE`` names one."""
    from georeg.compute.device import ENV_VAR, cuda_count, select_device  # noqa: PLC0415

    gpus = cuda_count() if Resource.GPU in resources else 0
    first: int | None = 0 if gpus else None
    if gpus and os.environ.get(ENV_VAR, "auto").strip().lower() not in ("", "auto"):
        chosen = select_device().torch_device  # the one device GEOREG_DEVICE names
        gpus, first = 1, (chosen.index or 0) if chosen.type == "cuda" else None
    slots: list[tuple[Resource, str, int | None]] = []
    for r in resources:
        if r is Resource.GPU and gpus > 1:
            slots += [(r, f"gpu{i}", i) for i in range(gpus)]
        else:
            slots.append((r, str(r), first if r is Resource.GPU else None))
    return slots


def _resources(text: str) -> list[Resource]:
    """``gpu``, ``cpu`` or both, comma separated; ``auto`` (an empty list) for what this
    machine has, found when the workers start."""
    if text.strip() == "auto":
        return []
    try:
        values = [check_worker_resource(v.strip()) for v in text.split(",") if v.strip()]
    except ValueError:
        values = []
    if not values:
        raise argparse.ArgumentTypeError(f"give gpu, cpu, gpu,cpu or auto, got {text!r}")
    return list(dict.fromkeys(values))


def _password_arg(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--password-file", type=Path, metavar="PATH",
                    help="the database password, on this file's first line (in place of "
                         "PGPASSWORD; the Windows services use one)")  # fmt: skip


def _migrate_parsers(sub: Any) -> None:
    """``georeg migrate export|import|verify``: moving a site to another setup
    (:mod:`georeg.migrate`, NFR-OPS-011)."""
    mp = sub.add_parser("migrate", help="move a site to another setup: export its database, "
                        "import it there, verify")  # fmt: skip
    mp.set_defaults(fn=cmd_migrate)
    msub = mp.add_subparsers(dest="step", required=True)

    def database(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--dsn", required=True, metavar="USER@HOST:PORT/DB",
                        help="the site's database (password from --password-file or "
                             "PGPASSWORD)")  # fmt: skip
        _password_arg(sp)
        sp.add_argument("--schema", default="georeg_jobs", help="the queue's schema")

    def renames(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--rename-root", action="append", default=[], metavar="OLD=NEW",
                        help="a root the new setup names otherwise; repeatable")  # fmt: skip

    ex = msub.add_parser("export", help="the old setup's tables to a folder (workers "
                         "drained, the coordinator stopped)")  # fmt: skip
    database(ex)
    ex.add_argument("--to", type=Path, required=True, help="a new folder for the export")
    ex.add_argument("--secret-key-file", type=Path, metavar="PATH",
                    help="the coordinator's map-service key, carried with the export")  # fmt: skip
    im = msub.add_parser("import", help="an export into the new setup's database, verified")
    database(im)
    im.add_argument("--from", dest="source", type=Path, required=True)
    renames(im)
    im.add_argument("--replace", action="store_true",
                    help="replace a site already there (its jobs and audit log go)")  # fmt: skip
    ve = msub.add_parser("verify", help="the database against an export, and the audit "
                         "log's chain")  # fmt: skip
    database(ve)
    ve.add_argument("--from", dest="source", type=Path, required=True)
    renames(ve)


def cmd_migrate(args: argparse.Namespace) -> int:
    """Each step prints what it did (JSON); 0 when done, 2 when it stopped (it says why)."""
    import pg8000.exceptions  # noqa: PLC0415

    from georeg import migrate  # noqa: PLC0415

    connect = _connect(args)
    try:
        if args.step == "export":
            manifest = migrate.export(connect, args.schema, args.to,
                                      key_file=args.secret_key_file)  # fmt: skip
            done: dict[str, Any] = {"exported": str(args.to), **manifest}
        elif args.step == "import":
            done = migrate.import_(connect, args.schema, args.source,
                                   rename=migrate.parse_renames(args.rename_root),
                                   replace=args.replace)  # fmt: skip
            if (args.source / migrate.KEY_FILE).exists():
                done["key"] = (f"copy {args.source / migrate.KEY_FILE} to the new "
                               "coordinator's --secret-key-file before it starts")  # fmt: skip
        else:
            done = migrate.verify(connect, args.schema, args.source,
                                  rename=migrate.parse_renames(args.rename_root))  # fmt: skip
    except (migrate.MigrateError, OSError, pg8000.exceptions.Error) as exc:
        print(f"migrate {args.step}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(done, indent=1))
    return 0


def _queue_args(sp: argparse.ArgumentParser, *, dsn_help: str, dsn_required: bool) -> None:
    """The options naming the queue and this machine's storage roots."""
    sp.add_argument("--dsn", required=dsn_required, metavar="USER@HOST:PORT/DB", help=dsn_help)
    _password_arg(sp)
    sp.add_argument("--schema", default="georeg_jobs", help="the queue's schema")
    sp.add_argument("--root", action="append", default=[], metavar="NAME=FOLDER",
                    help="a storage root missions name files under (repeat for each)")  # fmt: skip


def _access(args: argparse.Namespace) -> Access | None:
    """Sign-in from ``--ad-config`` or ``--accounts-file``, and ``--admin-password-file``
    (NFR-SEC-001); None without any."""
    from georeg.coordinator.accounts import LocalAccounts  # noqa: PLC0415
    from georeg.coordinator.api import Access  # noqa: PLC0415
    from georeg.coordinator.auth import LocalAdmin, Sessions, SignIn  # noqa: PLC0415
    from georeg.coordinator.ldap import LdapDirectory, LdapSettings  # noqa: PLC0415

    if args.ad_config is None and args.admin_password_file is None and args.accounts_file is None:
        return None
    if args.ad_config is not None and args.accounts_file is not None:
        raise ValueError("--accounts-file is for a site without AD: leave out --ad-config")
    accounts = None if args.accounts_file is None else LocalAccounts(args.accounts_file)
    directory = accounts if args.ad_config is None else LdapDirectory(
        LdapSettings.read(args.ad_config))  # fmt: skip
    admin = LocalAdmin(args.admin_password_file)
    return Access(SignIn(directory, admin), Sessions(), accounts=accounts, local_admin=admin,
                  hosts=tuple(args.public_host or ()),
                  proxies=tuple(args.trusted_proxy or ()),
                  by_address=args.tls_cert is not None)  # fmt: skip


def _tls(args: argparse.Namespace) -> tuple[Path, Path | None] | None:
    """The web app's certificate and key files."""
    if args.tls_cert is None:
        if args.tls_key is not None:
            raise ValueError("--tls-key needs --tls-cert")
        return None
    # The worker machines' port listens on the same address, with a certificate of its own.
    if args.worker_port is not None and args.worker_tls_cert is None:
        raise ValueError("--tls-cert with --worker-port needs --worker-tls-cert too")
    return args.tls_cert, args.tls_key


def _sign_in_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--ad-config", type=Path, metavar="JSON",
                    help="sign-in against AD over LDAPS: url, domain, base_dn, users_group, "
                         "admins_group, optional ca_file (georeg.coordinator.ldap)")  # fmt: skip
    sp.add_argument("--admin-password-file", type=Path, metavar="PATH",
                    help="sign-in for the local administrator georeg-admin, from the hash "
                         "`georeg admin-password` wrote")  # fmt: skip
    sp.add_argument("--accounts-file", type=Path, metavar="JSON",
                    help="sign-in with georeg's own accounts, kept in this file (made when an "
                         "administrator adds the first user), in place of AD")  # fmt: skip
    sp.add_argument("--tls-cert", type=Path, metavar="PEM",
                    help="encrypt here, with this certificate chain, where no NGINX in front "
                         "does: with sign-in, georeg may then listen beyond this PC")  # fmt: skip
    sp.add_argument("--tls-key", type=Path, metavar="PEM",
                    help="the key of --tls-cert, when it is not in the same file")  # fmt: skip
    sp.add_argument("--public-host", action="append", metavar="NAME",
                    help="a host name users reach the app by (this server's or its NGINX's); "
                         "repeatable")  # fmt: skip
    sp.add_argument("--trusted-proxy", action="append", metavar="ADDRESS",
                    help="the address or network (10.0.0.0/24) of an NGINX in front of the "
                         "app; others are refused. Needed to listen beyond this machine; "
                         "repeatable")  # fmt: skip


def _backup_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """``georeg backup ...`` and ``georeg restore`` (Phase 5, NFR-OPS-004)."""
    sp = sub.add_parser("backup", help="back up the database: base backups and its WAL")
    bp = sp.add_subparsers(dest="backup_cmd", required=True)
    base = bp.add_parser("base", help="take a base backup now (run daily, or more often)")
    base.add_argument("--dsn", required=True, metavar="USER@HOST:PORT/DB",
                      help="the database; its user needs the REPLICATION right")  # fmt: skip
    _password_arg(base)
    base.add_argument("--to", required=True, type=Path, metavar="FOLDER",
                      help="the backups' folder, on the share")  # fmt: skip
    base.add_argument("--file", action="append", type=Path, default=[], metavar="PATH",
                      help="a file to keep with it (the secret key, the AD settings); "
                           "repeatable")  # fmt: skip
    base.add_argument("--keep-days", type=float, default=None, metavar="DAYS",
                      help="then remove base backups older than this, and the WAL they "
                           "alone need (the newest always stays)")  # fmt: skip
    base.set_defaults(fn=cmd_backup_base)
    conf = bp.add_parser("configure", help="set the server to archive its WAL to a folder "
                                           "(a superuser; restart PostgreSQL after)")  # fmt: skip
    conf.add_argument("--dsn", required=True, metavar="USER@HOST:PORT/DB")
    _password_arg(conf)
    conf.add_argument("--to", required=True, type=Path, metavar="FOLDER")
    conf.set_defaults(fn=cmd_backup_configure)
    wal = bp.add_parser("wal", help="PostgreSQL's archive_command: keep one WAL file")
    wal.add_argument("path", type=Path, help="%%p")
    wal.add_argument("name", help="%%f")
    wal.add_argument("--to", required=True, type=Path, metavar="FOLDER")
    wal.set_defaults(fn=cmd_backup_wal)
    get = bp.add_parser("wal-get", help="PostgreSQL's restore_command: give back a WAL file")
    get.add_argument("name", help="%%f")
    get.add_argument("path", type=Path, help="%%p")
    get.add_argument("--from", dest="source", required=True, type=Path, metavar="FOLDER")
    get.set_defaults(fn=cmd_backup_wal_get)
    chk = bp.add_parser("check", help="the restore drill: the newest backup restored into a "
                        "scratch folder, started, and the queue read back")  # fmt: skip
    chk.add_argument("--from", dest="source", required=True, type=Path, metavar="FOLDER")
    chk.add_argument("--dsn", required=True, metavar="USER@HOST:PORT/DB",
                     help="the backed-up database's user and name (not its host)")  # fmt: skip
    _password_arg(chk)
    chk.add_argument("--schema", default="georeg_jobs")
    chk.set_defaults(fn=cmd_backup_check)
    rs = sub.add_parser("restore", help="restore the database into a new data folder; "
                        "PostgreSQL started there replays the WAL")  # fmt: skip
    rs.add_argument("--from", dest="source", required=True, type=Path, metavar="FOLDER")
    rs.add_argument("--data", required=True, type=Path, metavar="FOLDER",
                    help="PostgreSQL's new data folder (empty or not there yet)")  # fmt: skip
    rs.add_argument("--at", type=_moment, default=None, metavar="TIME",
                    help="the moment to restore to, ISO 8601 with its zone "
                         "(2026-12-15T09:30+02:00), within the archive; default: "
                         "its end")  # fmt: skip
    rs.set_defaults(fn=cmd_restore)


def _moment(text: str) -> float:
    from datetime import datetime  # noqa: PLC0415

    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an ISO 8601 time: {text!r}") from None
    if when.tzinfo is None:
        raise argparse.ArgumentTypeError("give the time's zone (Z or +02:00)")
    return when.timestamp()


def _password(args: argparse.Namespace) -> str | None:
    from georeg.jobs.postgres import read_password  # noqa: PLC0415

    if args.password_file is not None:
        return read_password(args.password_file)
    return os.environ.get("PGPASSWORD")


def cmd_backup_base(args: argparse.Namespace) -> int:
    from georeg import backup  # noqa: PLC0415

    taken = backup.take_base(args.dsn, _password(args), args.to, args.file)
    print(f"base backup {taken.folder}")
    if args.keep_days is not None:
        for gone in backup.prune(args.to, args.keep_days):
            print(f"removed {gone}")
    return 0


def cmd_backup_configure(args: argparse.Namespace) -> int:
    from georeg import backup  # noqa: PLC0415

    if backup.Dsn.parse(args.dsn).host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("run backup configure on the database's own machine (a DSN on "
                         "127.0.0.1): PostgreSQL runs the archive command there")  # fmt: skip
    args.to.mkdir(parents=True, exist_ok=True)
    conn = _connect(args)()
    try:
        backup.configure(conn, args.to)
    finally:
        conn.close()
    print(f"the server archives its WAL to {args.to} once PostgreSQL restarts")
    return 0


def cmd_backup_wal(args: argparse.Namespace) -> int:
    from georeg import backup  # noqa: PLC0415

    backup.archive_wal(args.path, args.name, args.to)
    return 0


def cmd_backup_wal_get(args: argparse.Namespace) -> int:
    from georeg import backup  # noqa: PLC0415

    return 0 if backup.fetch_wal(args.name, args.path, args.source) else 1


def cmd_backup_check(args: argparse.Namespace) -> int:
    from georeg import backup  # noqa: PLC0415

    d = backup.Dsn.parse(args.dsn)
    found = backup.check(args.source, d.user, _password(args), database=d.database,
                         schema=args.schema)  # fmt: skip
    print(json.dumps(found, indent=2))
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from georeg import backup  # noqa: PLC0415

    base = backup.restore(args.source, args.data, args.at)
    kept = f"; the kept files are in {args.data / 'georeg-files'}" if base.files else ""
    print(f"restored base backup {base.folder.name} into {args.data}; start PostgreSQL "
          f"there and it replays the archived WAL{kept}")  # fmt: skip
    return 0


def _admin_password_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sp = sub.add_parser("admin-password",
                        help="set the local administrator's password (kept as a hash)")  # fmt: skip
    sp.add_argument("file", type=Path, help="where to keep the hash")
    sp.set_defaults(fn=cmd_admin_password)


def cmd_admin_password(args: argparse.Namespace) -> int:
    from georeg.coordinator.auth import set_admin_password  # noqa: PLC0415

    first = getpass.getpass("New password for georeg-admin (12 or more characters): ")
    if getpass.getpass("Again: ") != first:
        print("error: the two differ", file=sys.stderr)
        return 2
    set_admin_password(args.file, first)
    print(f"kept in {args.file} (scrypt hash, readable by this account only)")
    return 0


def _serve_workers(
    args: argparse.Namespace,
    queue: Orchestrator,
    tokens: WorkerTokens,
    audit: AuditLog,
    nodes: NodeStore,
) -> Any:
    """The queue's gRPC service for worker machines, started on ``--worker-port``."""
    from georeg.jobs.remote import WorkerService, host_port, serve_workers  # noqa: PLC0415

    def machine(secret: str | None) -> str | None:
        token = tokens.check(secret)
        return None if token is None else token.machine

    tls = None
    if (args.worker_tls_cert is None) != (args.worker_tls_key is None):
        raise ValueError("--worker-tls-cert and --worker-tls-key go together")
    if args.worker_tls_cert is not None:
        tls = (args.worker_tls_cert.read_bytes(), args.worker_tls_key.read_bytes())
    address = host_port(args.host, args.worker_port)
    roots = StorageRoots.parse(args.root)  # served to machines that cannot see the share
    service = WorkerService(queue, machine, audit, nodes, roots=roots if roots.names else None)
    server, port = serve_workers(service, address, tls=tls)
    print(f"worker machines: gRPC on {host_port(args.host, port)}{' with TLS' if tls else ''}",
          file=sys.stderr)  # fmt: skip
    return server


def _check_cache(args: argparse.Namespace) -> None:
    """``--cache`` only for a machine that reaches the coordinator and sees no share, and
    with its size."""
    if args.cache is None:
        return
    if args.coordinator is None or args.root:
        raise ValueError("--cache is for a machine that cannot see the share: give "
                         "--coordinator, and no --root")  # fmt: skip
    if args.cache_gb is None:
        raise ValueError("--cache needs --cache-gb: the most this machine keeps")


def _cache_gb(text: str) -> float:
    gb = float(text)
    if not 2**-10 <= gb < 1e6:  # 1 MiB at least
        raise argparse.ArgumentTypeError(f"give a size in GB above 0, got {text!r}")
    return gb


def _match_batches(text: str) -> int:
    from georeg.jobs.mission import MAX_MATCH_BATCHES  # noqa: PLC0415

    n = int(text)
    if not 1 <= n <= MAX_MATCH_BATCHES:
        raise argparse.ArgumentTypeError(f"from 1 to {MAX_MATCH_BATCHES}")
    return n


def cmd_serve(args: argparse.Namespace) -> int:  # noqa: PLR0912, PLR0915 (one store after another)
    from georeg.aoi_library import (  # noqa: PLC0415
        AoiLibrary,
        MemoryAoiLibrary,
        PostgresAoiLibrary,
    )
    from georeg.audit import FileAuditLog, MemoryAuditLog, PostgresAuditLog  # noqa: PLC0415
    from georeg.connectors.library import (  # noqa: PLC0415
        ConnectionStore,
        LocalConnectionStore,
        PostgresConnectionStore,
    )
    from georeg.connectors.vault import Vault, VaultError, load_or_create_key  # noqa: PLC0415
    from georeg.coordinator.api import check_local, serve  # noqa: PLC0415 (server only)
    from georeg.coordinator.delivery import DeliveryStore, PostgresDeliveryStore  # noqa: PLC0415
    from georeg.coordinator.image_search import DownloadsFolder  # noqa: PLC0415
    from georeg.coordinator.tokens import PostgresTokenStore, TokenStore  # noqa: PLC0415
    from georeg.coordinator.worker_tokens import (  # noqa: PLC0415
        MemoryWorkerTokenStore,
        PostgresWorkerTokenStore,
        WorkerTokens,
        WorkerTokenStore,
    )
    from georeg.gcp_library import (  # noqa: PLC0415
        GcpLibrary,
        MemoryGcpLibrary,
        PostgresGcpLibrary,
    )
    from georeg.jobs import MemoryOrchestrator  # noqa: PLC0415
    from georeg.jobs.nodes import (  # noqa: PLC0415
        MemoryNodeStore,
        PostgresNodeStore,
    )
    from georeg.localfile import LocalFile, default_folder  # noqa: PLC0415
    from georeg.own_folders import OwnFolders  # noqa: PLC0415
    from georeg.settings import (  # noqa: PLC0415
        LocalSettings,
        MemorySettings,
        PostgresSettings,
        SettingsStore,
    )
    from georeg.watch import PostgresWatchStore, WatchStore  # noqa: PLC0415
    from georeg.workflow import (  # noqa: PLC0415
        LocalWorkflowStore,
        PostgresWorkflowStore,
        WorkflowStore,
    )

    access = _access(args)  # before connecting to anything
    tls = _tls(args)
    check_local(args.host, access, tls=tls is not None)
    roots = StorageRoots.parse(args.root)
    if args.own_folders is not None and access is not None:
        raise ValueError("--own-folders is for one person's own PC, without sign-in")
    heights = _height_share(args, roots)
    for stored in (args.reference_cache, args.downloads):
        if stored is not None:
            roots.resolve(stored)  # StorageError names a root that is not there
    for network in (*args.mcp_allow, *args.mcc_allow, *args.metrics_allow):
        ipaddress.ip_network(network, strict=False)  # ValueError names it
    restricted = _restricted(args)
    orchestrator: Orchestrator
    settings: SettingsStore
    library: GcpLibrary
    audit: AuditLog
    aois: AoiLibrary
    connections: tuple[ConnectionStore, Vault] | None = None
    watch: WatchStore | None = None
    workflows: WorkflowStore | None = None
    tokens: TokenStore | None = None
    worker_store: WorkerTokenStore = MemoryWorkerTokenStore()
    nodes: NodeStore = MemoryNodeStore()
    deliveries: DeliveryStore | None = None
    if args.dsn:
        if args.state is not None:
            raise ValueError("--state is for a server without --dsn: the database keeps the "
                             "settings and the map services")  # fmt: skip
        orchestrator = _queue(args)
        settings = _pg_store(args, PostgresSettings, "settings")  # kept with the queue
        library = _pg_store(args, PostgresGcpLibrary, "GCP library")
        aois = _pg_store(args, PostgresAoiLibrary, "AOI library")
        audit = _pg_store(args, PostgresAuditLog, "audit log")
        watch = _pg_store(args, PostgresWatchStore, "watch folders")
        workflows = _pg_store(args, PostgresWorkflowStore, "workflows")
        tokens = _pg_store(args, PostgresTokenStore, "MCP tokens")
        worker_store = _pg_store(args, PostgresWorkerTokenStore, "worker tokens")
        nodes = _pg_store(args, PostgresNodeStore, "worker machines")
        if args.secret_key_file is not None:
            try:
                key = load_or_create_key(args.secret_key_file)
            except VaultError as exc:
                raise ValueError(str(exc)) from None
            connections = (_pg_store(args, PostgresConnectionStore, "connections"), Vault(key))
            deliveries = _pg_store(args, PostgresDeliveryStore, "MCP targets")
        else:
            print("warning: no --secret-key-file: saved map-service connections and MCP "
                  "targets are kept in memory and a restart empties them",
                  file=sys.stderr)  # fmt: skip
    else:
        print("warning: no --dsn: the queue, the libraries and the watch folders are in "
              "memory and a restart empties them", file=sys.stderr)  # fmt: skip
        orchestrator, settings = MemoryOrchestrator(), MemorySettings()
        try:
            state = args.state or default_folder()
            file = LocalFile(state / "state.sqlite3")
            key = load_or_create_key(args.secret_key_file or state / "connections.key")
            settings, connections = LocalSettings(file), (LocalConnectionStore(file), Vault(key))
            workflows = LocalWorkflowStore(file)
            print(f"settings, map services and workflows: kept in {state}", file=sys.stderr)
        except VaultError as exc:
            raise ValueError(str(exc)) from None
        except (OSError, RuntimeError) as exc:  # not writable, or an account with no home
            if args.state is not None:
                raise ValueError(f"--state {args.state}: {exc}") from None
            print(f"warning: the settings, map services and workflows are in memory too, and "
                  f"a restart empties them ({exc}): name a folder for them with --state",
                  file=sys.stderr)  # fmt: skip
        library, aois = MemoryGcpLibrary(), MemoryAoiLibrary()
        audit = (
            FileAuditLog(args.audit_file, max_bytes=int(args.audit_file_mb * 1e6))
            if args.audit_file
            else MemoryAuditLog()
        )
    worker_tokens = WorkerTokens(worker_store)
    rpc = stop = metrics = None
    try:
        if args.worker_port is not None:
            rpc = _serve_workers(args, orchestrator, worker_tokens, audit, nodes)
        if args.metrics_port is not None:
            from georeg.coordinator.metrics import scraper, serve_metrics  # noqa: PLC0415

            metrics = serve_metrics(scraper(orchestrator.queue_stats, nodes.nodes), args.host,
                                    args.metrics_port, args.metrics_allow)  # fmt: skip
            print(f"metrics: port {metrics.server_address[1]}, /metrics", file=sys.stderr)
        if args.workers is not None:  # the engine loads into this process
            resources = args.workers or _local_resources()
            stop, _ = _start_workers(orchestrator, roots, resources, socket.gethostname(), audit,
                                     send=nodes.report)  # fmt: skip
        serve(orchestrator, args.host, args.port, roots, settings=settings, library=library,
              audit=audit, basemaps=not args.no_basemap, aois=aois,
              access=access, connections=connections, watch=watch, workflows=workflows,
              tokens=tokens,
              heights=heights, mcp_allow=tuple(args.mcp_allow), deliveries=deliveries,
              mcc_allow=tuple(args.mcc_allow),
              reference_cache=args.reference_cache, restricted=restricted,
              downloads=None if args.downloads is None else DownloadsFolder(
                  args.downloads, int(args.download_max_gb * 2**30)),
              worker_tokens=worker_tokens, nodes=nodes,
              match_batches=args.match_batches, lead=_lead(args),
              own_folders=None if args.own_folders is None else OwnFolders(
                  roots, args.own_folders),
              json_logs=args.log_format == "json", tls=tls)  # fmt: skip
    finally:
        if metrics is not None:
            metrics.shutdown()
            metrics.server_close()
        if rpc is not None:
            rpc.stop(grace=5.0)
        if stop is not None:
            stop.set()  # the threads are daemons: a running task ends with the process
        audit.close()
    return 0


def _local_resources() -> list[Resource]:
    """GPU and CPU workers on a machine with a CUDA or Apple GPU; a CPU worker otherwise."""
    from georeg.compute import select_device  # noqa: PLC0415 (loads torch)

    try:
        gpu = select_device().is_gpu
    except RuntimeError as e:  # GEOREG_DEVICE names a device this machine lacks
        raise ValueError(f"{e}; or pass --resource") from e
    return [Resource.GPU, Resource.CPU] if gpu else [Resource.CPU]


def cmd_worker(args: argparse.Namespace) -> int:
    roots = StorageRoots.parse(args.root)
    _check_cache(args)
    resources = args.resource or _local_resources()
    queue: WorkerQueue
    audit: AuditLog
    send: Callable[[NodeReport], None]
    if args.coordinator is not None:  # another machine's queue, over gRPC (Phase 5)
        from georeg.jobs.remote import RemoteAuditLog, RemoteQueue, read_token  # noqa: PLC0415

        if args.dsn is not None:
            raise ValueError("give --coordinator or --dsn, not both")
        if args.token_file is None:
            raise ValueError("--coordinator needs --token-file: the worker token an "
                             "administrator issued for this machine")  # fmt: skip
        ca = None if args.ca_file is None else args.ca_file.read_bytes()
        remote = RemoteQueue(args.coordinator, read_token(args.token_file), ca=ca)
        queue, audit, send = remote, RemoteAuditLog(remote), remote.report
        if args.cache is not None:  # no share here: the coordinator's files (Phase 5)
            from georeg.jobs.cache import FetchedRoots, FileCache  # noqa: PLC0415

            roots = FetchedRoots(remote, FileCache(args.cache.resolve(),
                                                   int(args.cache_gb * 2**30)))  # fmt: skip
    else:
        if args.dsn is None:
            raise ValueError("give --coordinator (another machine's queue) or --dsn")
        from georeg.audit import PostgresAuditLog  # noqa: PLC0415
        from georeg.jobs.nodes import PostgresNodeStore  # noqa: PLC0415

        queue, audit = _queue(args), _pg_store(args, PostgresAuditLog, "audit log")
        send = _pg_store(args, PostgresNodeStore, "worker machines").report
    stop, threads = _start_workers(queue, roots, resources, args.name, audit, send=send)
    print(f"worker {args.name}: running {', '.join(resources)} tasks; Ctrl+C stops",
          file=sys.stderr)  # fmt: skip
    try:
        run_until_stopped(stop, threads, args.drain_file)
    finally:
        audit.close()
    return 0


def run_until_stopped(stop: threading.Event, threads: Sequence[threading.Thread],
                      drain_file: Path | None = None, poll_s: float = 1.0) -> None:  # fmt: skip
    """Waits for the worker threads. Ctrl+C, SIGTERM (as a service manager or Kubernetes
    stops it) or ``drain_file`` (``georeg drain``; at once if it is there already) stops
    them after their running tasks; the drain file then becomes :func:`drained`, telling
    ``georeg drain`` it is done (and the next start that it was answered)."""
    term = threading.Event()  # a flag, not an exception: nothing is cut short mid-step
    restore = None
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        restore = signal.signal(signal.SIGTERM, lambda *_: term.set())
    try:
        while any(t.is_alive() for t in threads):
            if term.is_set() or (drain_file is not None and drain_file.exists()):
                print("stopping after the running tasks", file=sys.stderr)
                break
            for t in threads:
                t.join(timeout=poll_s / max(len(threads), 1))
    except KeyboardInterrupt:
        print("stopping after the running tasks", file=sys.stderr)
    finally:
        stop.set()
        for t in threads:
            t.join()
        if restore is not None:
            signal.signal(signal.SIGTERM, restore)
    if drain_file is not None and drain_file.exists():
        drain_file.replace(drained(drain_file))


def drained(drain_file: Path) -> Path:
    """Where a worker answers ``drain_file``: it renames the request so once drained."""
    return drain_file.with_name(drain_file.name + ".done")


def cmd_drain(args: argparse.Namespace) -> int:
    """``georeg drain``: asks the worker to finish its running tasks and stop, and waits
    until it has (0), or ``--timeout`` passes (2: it is still draining). A request the
    worker has not answered stays: a worker that starts later stops at once."""
    done = drained(args.file)
    done.unlink(missing_ok=True)
    args.file.touch()
    deadline = time.monotonic() + args.timeout
    while not done.exists():
        if time.monotonic() >= deadline:
            print(f"still draining after {args.timeout:g} s: its tasks are running; wait, "
                  f"or stop the service (they then go back to the queue)",
                  file=sys.stderr)  # fmt: skip
            return 2
        time.sleep(max(0.0, min(1.0, deadline - time.monotonic())))
    print("drained: the worker has stopped", file=sys.stderr)
    return 0


def cmd_audit_verify(args: argparse.Namespace) -> int:
    """Check the audit log's hash chain: 0 when whole, 2 at a break."""
    from georeg.audit import FileAuditLog, PostgresAuditLog, anchors_in_reports  # noqa: PLC0415

    if (args.dsn is None) == (args.audit_file is None):
        raise ValueError("name the audit log: --dsn or --audit-file")
    reports = anchors_in_reports(args.reports)  # beside those the store keeps
    audit: AuditLog = (_pg_store(args, PostgresAuditLog, "audit log") if args.dsn
                       else FileAuditLog(args.audit_file))  # fmt: skip
    try:
        check = audit.verify(reports)
    finally:
        audit.close()
    print(f"{check.entries} entries; head {check.head}; {check.anchors} anchors found")
    if not check.intact:
        print(f"broken at {check.broken_at}: {check.reason}")
        return 2
    print("intact")
    return 0


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915 (one statement per option)
    p = argparse.ArgumentParser(prog="georeg", description=__doc__.split("\n")[0])
    p.add_argument("--log-format", choices=logs.FORMATS,
                   default=os.environ.get("GEOREG_LOG_FORMAT", "text"),
                   help="log lines as text, or as one JSON object a line naming each task's "
                        "job and image, for a log collector (default: GEOREG_LOG_FORMAT, or "
                        "text)")  # fmt: skip
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("register", help="register one image and write a JSON report")
    sp.add_argument("image", type=Path, help="raw image with an RPC (embedded or sidecar)")
    sp.add_argument("ortho", type=Path, help="reference orthophoto (GeoTIFF, projected)")
    sp.add_argument("--dem", type=Path, nargs="+", required=True, help="DEM tiles (WGS 84)")
    sp.add_argument("--geoid", type=Path, help="geoid grid; omit only for ellipsoidal DEMs")
    sp.add_argument("--dem-le90", type=_positive, default=RegisterParams().dem_le90_m,
                    metavar="M", help="DEM height error, LE90 (m); default: GLO-30's")  # fmt: skip
    sp.add_argument("--target-ce90", type=_target, default=GradeParams().target_m,
                    metavar="M", help="the mission's accuracy gate: CE90 against the "
                    "orthophoto, in metres, from 3 to 10 (as 3, 5 or 10); default: 3")  # fmt: skip
    sp.add_argument("--vendor-ce90", type=_positive, required=True, metavar="M",
                    help="the vendor's stated CE90 for the image, in metres")  # fmt: skip
    sp.add_argument("--rpc", type=Path, help="RPC text file, if not found with the image")
    sp.add_argument("--eros-c", action="store_true", help="EROS C image (F: not registered)")
    sp.add_argument("--route", choices=("auto", "cpu", "gpu"), help="default: GEOREG_ROUTE or auto")
    sp.add_argument("--matcher", help="the route's matcher (CPU: cfog, sift); "
                    "default: GEOREG_MATCHER, or the route's first with its fallback "
                    "tried when it grades D or F")  # fmt: skip
    sp.add_argument("--tile-px", type=int, default=RegisterParams().tile_px)
    sp.add_argument("--nodata", type=float, help="image no-data value")
    sp.add_argument(
        "--bands",
        type=_bands,
        metavar="N|R,G,B",
        help="image band to match (1-based), or the red, green and blue bands of a "
        "colour (pan-sharpened) image; default: from the file and its metadata",
    )
    sp.add_argument("--out", type=Path, help="write the report here instead of stdout")
    sp.add_argument(
        "--rpc-out",
        type=Path,
        metavar="PATH",
        help="write the corrected RPC, as its name says: _RPC.TXT or .rpc text, .RPB, or a "
        "copy of a GeoTIFF (.tif) or NITF (.ntf) image or of its DIMAP RPC_*.XML (.xml); "
        "grades A to C only. Scope aoi: "
        "the RPC of the cropped image (see --crop-out), not of the input image",
    )
    sp.add_argument(
        "--aoi",
        metavar="AOI",
        help="area of interest: a GeoJSON polygon file or lon0,lat0,lon1,lat1",
    )
    sp.add_argument(
        "--rpc-scope",
        choices=[s.value for s in RpcScope],
        default="image",
        help="image: fit the whole image; aoi: fit and output for the AOI only "
        "(a cropped image and its RPC); aoi-focus: favour the AOI, output "
        "for the whole image",
    )
    sp.add_argument(
        "--aoi-falloff",
        type=float,
        default=RegisterParams().aoi_falloff,
        metavar="W",
        help="aoi-focus: fit weight one AOI width outside the AOI",
    )
    sp.add_argument("--crop-out", type=Path, metavar="PATH",
                    help="scope aoi: write the cropped AOI image (GeoTIFF with RPC)")  # fmt: skip
    sp.set_defaults(fn=cmd_register)

    sp = sub.add_parser("serve", help="run the job API on this machine")
    _queue_args(
        sp,
        dsn_required=False,
        dsn_help="the PostgreSQL queue (password from PGPASSWORD); default: in memory",
    )
    sp.add_argument("--host", default="127.0.0.1",
                    help="the address to listen on: this machine's own only, unless sign-in "
                         "is on")  # fmt: skip
    _sign_in_args(sp)
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument(
        "--workers",
        type=_resources,
        metavar="gpu,cpu",
        help="also run workers in this process: gpu, cpu, gpu,cpu, or auto for what "
        "this machine has",
    )
    sp.add_argument("--own-folders", type=Path, metavar="JSON",
                    help="on one person's own PC: the web app adds storage roots, picked in "
                         "this PC's own file window, and keeps them in this file "
                         "(the per-user Windows install)")  # fmt: skip
    sp.add_argument("--no-basemap", action="store_true",
                    help="the map uses no online basemap (an air-gapped site)")  # fmt: skip
    sp.add_argument("--audit-file", type=Path, metavar="PATH",
                    help="without --dsn: keep the audit log in this JSON-lines file "
                         "(default: in memory)")  # fmt: skip
    sp.add_argument("--state", type=Path, metavar="FOLDER",
                    help="without --dsn: where the settings and the saved map services are "
                         "kept (default: georeg-server in this account's data folder). It "
                         "holds their key too: name one only this account can open")  # fmt: skip
    sp.add_argument("--secret-key-file", type=Path, metavar="PATH",
                    help="the key that encrypts map-service passwords (made, readable by this "
                         "account only, if missing); keep it outside the database and its "
                         "backups (default without --dsn: in the --state folder)")  # fmt: skip
    sp.add_argument("--audit-file-mb", type=float, default=10.0, metavar="MB",
                    help="a full audit file is renamed _1, _2... and a new one begun; none "
                         "is deleted (default: 10 MB)")  # fmt: skip
    sp.add_argument("--height", type=Path, metavar="JSON",
                    help="the height share (as for `georeg height`): the MCP point transforms "
                         "take the terrain and the geoids from it")  # fmt: skip
    sp.add_argument(
        "--height-cache",
        type=Path,
        metavar="DIR",
        help="with --height: where `georeg height index` keeps the indexes",
    )
    sp.add_argument("--metrics-port", type=int, metavar="PORT",
                    help="serve Prometheus metrics (the queue and the worker machines) at "
                         "/metrics on this port, on --host; off by default")  # fmt: skip
    sp.add_argument("--metrics-allow", action="append", default=[], metavar="NETWORK",
                    help="with --metrics-port: a network (10.0.0.0/8) Prometheus may scrape "
                         "from; this machine always may. Repeatable")  # fmt: skip
    sp.add_argument("--mcp-allow", action="append", default=[], metavar="NETWORK",
                    help="a network (10.20.0.0/16) agents may reach /mcp from; this machine "
                         "always may. Repeatable")  # fmt: skip
    sp.add_argument("--restricted", metavar="MARKING",
                    help="the restricted security mode: MARKING (the classification, as "
                         "SECRET//REL) on every output and report page, every data read "
                         "audited, online basemaps off, and map services only on the "
                         "--site-network networks")  # fmt: skip
    sp.add_argument("--site-network", action="append", default=[], metavar="NETWORK",
                    help="with --restricted: a site network (10.0.0.0/8) map services may "
                         "be on; none: no map service is reached. Repeatable")  # fmt: skip
    sp.add_argument("--reference-cache", metavar="STORED",
                    help="a folder on a storage root every worker reads (refs:services): "
                         "missions may then take their orthophoto from a saved map-service "
                         "connection, fetched there when submitted")  # fmt: skip
    sp.add_argument("--downloads", metavar="STORED",
                    help="a folder on a storage root (inputs:downloads): image search may "
                         "then download products the account holds there, from catalogues "
                         "an administrator marked as held")  # fmt: skip
    sp.add_argument(
        "--download-max-gb",
        type=float,
        default=100.0,
        metavar="GB",
        help="the most one downloaded product may take (default 100)",
    )
    sp.add_argument("--worker-port", type=int, metavar="PORT",
                    help="serve the queue to worker machines over gRPC on this port, on "
                         "--host; each needs a worker token an administrator issues "
                         "(POST /admin/worker-tokens). Off by default")  # fmt: skip
    sp.add_argument("--worker-tls-cert", type=Path, metavar="PEM",
                    help="with --worker-port: serve TLS with this certificate chain, where "
                         "no NGINX in front terminates it")  # fmt: skip
    sp.add_argument("--worker-tls-key", type=Path, metavar="PEM",
                    help="the key of --worker-tls-cert")  # fmt: skip
    sp.add_argument("--match-batches", type=_match_batches, default=1, metavar="N",
                    help="split each image's matching into N tile batches, tasks any "
                         "worker may run, joined for one fit per image: the same result "
                         "(default 1: matched within the image's register task)")  # fmt: skip
    sp.add_argument("--mcc-allow", action="append", default=[], metavar="NETWORK",
                    help="turns MCP client mode on: a site network (10.30.0.0/16) result "
                         "targets may be on; others are refused. Repeatable")  # fmt: skip
    sp.set_defaults(fn=cmd_serve)

    _admin_password_parser(sub)
    _backup_parsers(sub)
    _migrate_parsers(sub)

    sp = sub.add_parser("worker", help="run missions' tasks from the coordinator's queue")
    _queue_args(sp, dsn_required=False,
                dsn_help="the PostgreSQL queue (password from PGPASSWORD), on the "
                         "coordinator's own machine; others use --coordinator")  # fmt: skip
    sp.add_argument("--coordinator", metavar="URL", action="append",
                    help="the coordinator's address, https://host[:port] (through the "
                         "site's NGINX): the queue over gRPC, with no database login; "
                         "repeat for a site's standby coordinators, tried in turn")  # fmt: skip
    sp.add_argument("--token-file", type=Path, metavar="PATH",
                    help="with --coordinator: the worker token an administrator issued for "
                         "this machine, on the file's first line")  # fmt: skip
    sp.add_argument("--ca-file", type=Path, metavar="PEM",
                    help="with --coordinator: the site's CA certificate, when this "
                         "machine's trust store does not hold it")  # fmt: skip
    sp.add_argument("--cache", type=Path, metavar="FOLDER",
                    help="with --coordinator and no --root (a machine that cannot see the "
                         "share): fetch the files from the coordinator, keeping inputs in "
                         "this folder")  # fmt: skip
    sp.add_argument("--cache-gb", type=_cache_gb, metavar="GB",
                    help="with --cache: the most the cache holds, least recently used "
                         "files going first")  # fmt: skip
    sp.add_argument(
        "--resource",
        type=_resources,
        metavar="gpu,cpu",
        help="the tasks to run (default: what this machine has, gpu,cpu with a CUDA or "
        "Apple GPU, cpu without; a CPU worker also runs GPU-preferred tasks while no GPU "
        "worker is on line)",
    )
    sp.add_argument(
        "--name",
        default=socket.gethostname(),
        help="this worker's name, unique among the queue's workers",
    )
    sp.add_argument("--drain-file", type=Path, metavar="PATH",
                    help="when this file appears (georeg drain), finish the running tasks, "
                         "rename it to <file>.done and stop")  # fmt: skip
    sp.set_defaults(fn=cmd_worker)

    sp = sub.add_parser("drain", help="ask a worker to finish its tasks and stop (before "
                        "an update or a reboot), and wait until it has")  # fmt: skip
    sp.add_argument("file", type=Path, help="the worker's --drain-file")
    sp.add_argument("--timeout", type=float, default=3600.0, metavar="S",
                    help="give up waiting after this long (default an hour)")  # fmt: skip
    sp.set_defaults(fn=cmd_drain)

    sp = sub.add_parser("audit-verify", help="check the audit log's hash chain")
    sp.add_argument("--dsn", metavar="USER@HOST:PORT/DB",
                    help="the queue's database (password from PGPASSWORD)")  # fmt: skip
    _password_arg(sp)
    sp.add_argument("--schema", default="georeg_jobs", help="the queue's schema")
    sp.add_argument("--audit-file", type=Path, metavar="PATH",
                    help="or the coordinator's audit file (and its numbered files)")  # fmt: skip
    sp.add_argument("--reports", type=Path, nargs="*", default=[], metavar="PATH",
                    help="QA reports, or folders of them, whose audit heads the log must "
                         "hold")  # fmt: skip
    sp.set_defaults(fn=cmd_audit_verify)

    _setup_windows_parser(sub)
    _setup_linux_parser(sub)
    _check_parser(sub)
    _gate_parsers(sub)
    _soak_parsers(sub)
    _reference_parsers(sub)
    _height_parsers(sub)
    return p


def _reference_parsers(sub: Any) -> None:
    """``georeg reference layers`` and ``georeg reference fetch``
    (see :mod:`georeg.connectors.reference`)."""
    sp = sub.add_parser("reference", help="reference orthophotos from WMS, WMTS, XYZ or ArcGIS")
    ref = sp.add_subparsers(dest="reference", required=True)
    source_help = (
        "a JSON file with the source: {connection: {url, add_ons}, layer: {kind, ...}}; "
        "a password or token comes from GEOREG_SOURCE_PASSWORD or GEOREG_SOURCE_TOKEN, "
        "never from the file"
    )
    ls = ref.add_parser("layers", help="list what a service offers (its capabilities)")
    ls.add_argument("source", type=Path, help=source_help)
    ls.add_argument("--user", help="HTTP Basic user name (password from GEOREG_SOURCE_PASSWORD)")
    ls.set_defaults(fn=cmd_reference_layers)
    fe = ref.add_parser("fetch", help="fetch an area into a COG (reused when already there)")
    fe.add_argument("source", type=Path, help=source_help)
    fe.add_argument("--box", required=True, metavar="W,S,E,N", help="degrees, WGS 84")
    fe.add_argument("--gsd", type=float, required=True, metavar="M", help="ground pixel, metres")
    fe.add_argument("--out", type=Path, required=True, help="the cache folder")
    fe.add_argument("--user", help="HTTP Basic user name (password from GEOREG_SOURCE_PASSWORD)")
    fe.set_defaults(fn=cmd_reference_fetch)


def _reference_source(args: argparse.Namespace) -> Any:
    """The source file, with the credentials from the environment."""
    from pydantic import SecretStr  # noqa: PLC0415

    from georeg.connectors.http import BasicAuth, TokenAuth  # noqa: PLC0415
    from georeg.connectors.reference import ReferenceSource  # noqa: PLC0415

    source = ReferenceSource.model_validate_json(args.source.read_bytes())
    if source.connection.auth is not None:  # also a user:password@ in the URL
        raise ValueError("keep credentials out of the source file (auth, or user:password@ "
                         "in the URL): use --user and GEOREG_SOURCE_PASSWORD, or "
                         "GEOREG_SOURCE_TOKEN")  # fmt: skip
    password, token = (
        os.environ.get("GEOREG_SOURCE_PASSWORD"),
        os.environ.get("GEOREG_SOURCE_TOKEN"),
    )
    auth: BasicAuth | TokenAuth | None = None
    if args.user:
        if not password:
            raise ValueError("--user needs the password in GEOREG_SOURCE_PASSWORD")
        auth = BasicAuth(username=args.user, password=SecretStr(password))
    elif token:
        auth = TokenAuth(token=SecretStr(token))
    conn = source.connection.model_copy(update={"auth": auth})
    return source.model_copy(update={"connection": conn})


def cmd_reference_layers(args: argparse.Namespace) -> int:
    from georeg.connectors.http import ServiceClient  # noqa: PLC0415
    from georeg.connectors.reference import describe_service  # noqa: PLC0415

    source = _reference_source(args)
    with ServiceClient(source.connection) as client:
        print(json.dumps(describe_service(client, source.layer), indent=1))
    return 0


def cmd_reference_fetch(args: argparse.Namespace) -> int:
    from georeg.connectors.reference import Area, fetch_reference  # noqa: PLC0415

    ref = fetch_reference(_reference_source(args), Area(*_box(args.box), args.gsd), args.out)
    g = ref.grid
    print(json.dumps({"path": str(ref.path), "cached": ref.cached, "level": ref.level,
                      "size": [g.width, g.height], "pieces": ref.pieces, "missing": ref.missing,
                      "quota_remaining": ref.quota_remaining}, indent=1))  # fmt: skip
    return 0


def _height_parsers(sub: Any) -> None:
    """``georeg height index`` and ``georeg height plan`` (see :mod:`georeg.connectors.height`)."""
    sp = sub.add_parser("height", help="height tiles (GeoTIFF, DTED) from folders on the share")
    hp = sp.add_subparsers(dest="height", required=True)
    ix = hp.add_parser("index", help="read the tiles' headers into the kept index (changed files)")
    _height_common(ix)
    ix.set_defaults(fn=cmd_height_index)
    pl = hp.add_parser("plan", help="the sources an area reads, and the parts no tile covers "
                                    "(exit 3 if any)")  # fmt: skip
    _height_common(pl)
    pl.add_argument("--box", required=True, metavar="W,S,E,N", help="degrees, WGS 84")
    pl.set_defaults(fn=cmd_height_plan)


def _height_common(cp: argparse.ArgumentParser) -> None:
    cp.add_argument(
        "config", type=Path, help="a JSON file: {folders: [{name, folder, datum}], geoids: {...}}"
    )
    cp.add_argument(
        "--root",
        action="append",
        default=[],
        metavar="NAME=FOLDER",
        help="a storage root the folders are named under (repeat for each)",
    )
    cp.add_argument("--cache", type=Path, required=True, help="where the indexes are kept")


def _height_config(args: argparse.Namespace) -> tuple[Any, StorageRoots]:
    from georeg.connectors.height import HeightConfig  # noqa: PLC0415

    return HeightConfig.model_validate_json(args.config.read_bytes()), StorageRoots.parse(args.root)


def _restricted(args: argparse.Namespace) -> Any:
    """``serve``'s restricted mode, from ``--restricted`` and ``--site-network``."""
    from georeg.coordinator.api import Restricted  # noqa: PLC0415 (server only)

    if args.restricted is None:
        if args.site_network:
            raise ValueError("--site-network goes with --restricted")
        return None
    return Restricted(args.restricted, tuple(args.site_network))  # ValueError: not valid


def _height_share(args: argparse.Namespace, roots: StorageRoots) -> Any:
    """``serve``'s height share, from ``--height`` and ``--height-cache``; None without."""
    if args.height is None:
        if args.height_cache is not None:
            raise ValueError("--height-cache goes with --height")
        return None
    from georeg.connectors.height import HeightConfig  # noqa: PLC0415
    from georeg.transforms import HeightShare  # noqa: PLC0415

    if args.height_cache is None:
        raise ValueError("--height needs --height-cache, where its indexes are kept")
    return HeightShare(HeightConfig.model_validate_json(args.height.read_bytes()), roots,
                       args.height_cache)  # fmt: skip


def cmd_height_index(args: argparse.Namespace) -> int:
    from georeg.connectors.height import update_index  # noqa: PLC0415

    config, roots = _height_config(args)
    out = []
    for folder in config.folders:
        index = update_index(folder, roots, args.cache)
        out.append({"name": folder.name, "tiles": len(index.tiles), "reused": index.reused,
                    "problems": [{"path": p, "error": e} for p, e in index.problems]})  # fmt: skip
    print(json.dumps(out, indent=1))
    return 0


def cmd_height_plan(args: argparse.Namespace) -> int:
    from georeg.connectors.height import load_index, plan_heights  # noqa: PLC0415

    config, _ = _height_config(args)
    indexes = {f.name: i for f in config.folders if (i := load_index(args.cache, f)) is not None}
    plan = plan_heights(config, indexes, _box(args.box))
    print(json.dumps(plan.to_json(), indent=1))
    return 0 if plan.complete else 3


def _box(text: str) -> tuple[float, float, float, float]:
    try:
        w, s, e, n = (float(v) for v in text.split(","))
    except ValueError:
        raise ValueError(f"--box: four numbers W,S,E,N expected, got {text!r}") from None
    return w, s, e, n


def _gate_parsers(sub: Any) -> None:
    """``georeg gate make`` and ``georeg gate run`` (see :mod:`georeg.gate`)."""
    sp = sub.add_parser("gate", help="the many-image gate, end to end through the API")
    gate = sp.add_subparsers(dest="gate", required=True)
    mk = gate.add_parser("make", help="write a synthetic mission whose truth is known")
    mk.add_argument("folder", type=Path, help="where (roots inputs, refs, height, outputs)")
    mk.add_argument("--images", type=int, default=50)
    mk.add_argument("--side", type=int, default=4000, help="image side, pixels of 1 m")
    mk.add_argument("--seed", type=int, default=0)
    mk.set_defaults(fn=cmd_gate_make)
    run = gate.add_parser("run", help="submit a mission to the coordinator, follow and check")
    run.add_argument("folder", type=Path, nargs="?", help="a folder 'gate make' wrote")
    run.add_argument("--mission", type=Path, help="or a mission's JSON")
    run.add_argument("--output", type=Path, help="and the folder its output root names")
    run.add_argument("--url", default="http://127.0.0.1:8000", help="the coordinator's API")
    run.add_argument("--poll", type=float, default=1.0, metavar="S")
    run.add_argument(
        "--report", type=Path, help="write the report (JSON) here, and print only its totals"
    )
    run.add_argument("--summary", type=Path, help="and append its totals (Markdown) here")
    run.set_defaults(fn=cmd_gate_run)
    _gate5_parsers(gate)


def _gate5_parsers(gate: Any) -> None:
    """The Phase 5 gate's scripts (see :mod:`georeg.gate5`)."""
    od = gate.add_parser("order", help="jobs submitted together finish in job-first order")
    od.add_argument("mission", type=Path,
                    help="a mission's JSON (its orthophoto, output ...), or a folder 'gate "
                         "make' wrote")  # fmt: skip
    od.add_argument("--source", action="append", default=[], metavar="ROOT:FOLDER",
                    help="a job's images: every image in this folder of the share, one job "
                         "per --source, in the order given (as inputs:site-a)")  # fmt: skip
    od.add_argument("--jobs", type=int, default=10,
                    help="without --source: how many times to submit the mission")  # fmt: skip
    od.add_argument("--url", default="http://127.0.0.1:8000", help="the coordinator's API")
    od.add_argument("--poll", type=float, default=1.0, metavar="S")
    od.set_defaults(fn=cmd_gate_order)
    cp = gate.add_parser("compare", help="two runs' corrected RPCs agree within 0.05 px")
    cp.add_argument("first", type=Path, help="a run's job folder, <output>/<job id>")
    cp.add_argument("second", type=Path, help="the other run's job folder")
    cp.add_argument("--tolerance-px", type=float, default=0.05)
    cp.set_defaults(fn=cmd_gate_compare)
    fo = gate.add_parser("failover", help="a mission outlives its leading coordinator")
    fo.add_argument("folder", type=Path, help="a folder 'gate make' wrote")
    fo.add_argument("--url", action="append", required=True,
                    help="each coordinator's API, directly (not through the proxy)")  # fmt: skip
    fo.add_argument("--stop", required=True, metavar="COMMAND",
                    help="what stops the leading coordinator, as \"ssh coord1 sudo systemctl "
                         "stop georeg-coordinator\" (run as given, with no shell)")  # fmt: skip
    fo.add_argument("--after", type=float, default=60.0, metavar="S",
                    help="seconds into the mission to stop it")  # fmt: skip
    fo.add_argument("--poll", type=float, default=1.0, metavar="S")
    fo.set_defaults(fn=cmd_gate_failover)
    sc = gate.add_parser("scale", help="images per hour against the number of workers")
    sc.add_argument("reports", type=Path, nargs="+", help="'gate run --report' files")
    sc.set_defaults(fn=cmd_gate_scale)


def _report(result: dict[str, Any]) -> int:
    print(json.dumps(result, indent=1))
    return 0 if result["passed"] else 2


def cmd_gate_order(args: argparse.Namespace) -> int:
    from georeg.gate import http  # noqa: PLC0415
    from georeg.gate5 import from_folder, order  # noqa: PLC0415

    path: Path = args.mission
    mission = json.loads((path / "mission.json" if path.is_dir() else path).read_text())
    api = http(args.url)
    if args.source:
        missions = [from_folder(api, mission, source) for source in args.source]
    else:
        missions = [mission] * args.jobs
    if len(missions) < 2:
        raise ValueError("give 2 jobs or more (--source, or --jobs), to have an order")
    return _report(order(api, missions, poll_s=args.poll))


def cmd_gate_compare(args: argparse.Namespace) -> int:
    from georeg.gate5 import compare  # noqa: PLC0415

    return _report(compare(args.first, args.second, args.tolerance_px))


def cmd_gate_failover(args: argparse.Namespace) -> int:
    import shlex  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    from georeg.gate import follow  # noqa: PLC0415
    from georeg.gate5 import failover  # noqa: PLC0415

    folder: Path = args.folder
    body = json.loads((folder / "mission.json").read_text())

    def stop() -> None:  # the site's own command, run as given (no shell)
        subprocess.run(shlex.split(args.stop), check=True)  # noqa: S603

    def job(output: Path | None) -> dict[str, Any]:
        def run(api: Any, mission: dict[str, Any]) -> dict[str, Any]:
            return follow(api, mission, poll_s=args.poll, output=output)

        return failover(args.url, body, stop, after_s=args.after, follow=run, poll_s=args.poll)

    report = _gate_check(job, body, folder / "outputs/gate", folder / "truth", args.poll)
    report["passed"] = report["passed"] and report["failover"]["passed"]
    return _report(report)


def _gate_check(job: Any, body: dict[str, Any], output: Path, truth: Path | None,
                poll_s: float) -> dict[str, Any]:  # fmt: skip
    """``job(output folder to watch, for a joint mission)``'s report, checked as the gate
    checks a run (an early export is seen at the next poll); what the job reports beside
    its status (``failover``) is kept."""
    from georeg.gate import EARLY_SLACK_S, check  # noqa: PLC0415
    from georeg.jobs.mission import Mission  # noqa: PLC0415

    m = Mission.model_validate(body)
    done = job(output if m.joint else None)
    report = check(done, output, truth, m.target_ce90_m, joint=m.joint,
                   slack_s=EARLY_SLACK_S + poll_s)  # fmt: skip
    return report | {k: done[k] for k in ("failover",) if k in done}


def cmd_gate_scale(args: argparse.Namespace) -> int:
    from georeg.gate5 import scale, scale_table  # noqa: PLC0415

    result = scale([json.loads(p.read_text()) for p in args.reports])
    print(scale_table(result))
    print(json.dumps(result, indent=1))
    return 0


def _workers_on_line(api: Any) -> dict[str, int] | None:
    """The site's workers on line by resource, or None where the API does not say (sign-in
    on, or an older coordinator)."""
    from georeg.gate5 import workers_on_line  # noqa: PLC0415

    try:
        return workers_on_line(api("/admin/nodes"))
    except (OSError, ValueError):
        return None


def cmd_gate_make(args: argparse.Namespace) -> int:
    from georeg.gate import make  # noqa: PLC0415

    print(f"wrote {make(args.folder, args.images, args.side, args.seed)}")
    return 0


def cmd_gate_run(args: argparse.Namespace) -> int:
    from georeg.gate import follow, http, summary  # noqa: PLC0415

    folder: Path | None = args.folder
    if folder is not None:
        if args.mission or args.output:
            raise ValueError("give a folder 'gate make' wrote, or --mission and --output")
        mission, output, truth = folder / "mission.json", folder / "outputs/gate", folder / "truth"
    else:
        if args.mission is None or args.output is None:
            raise ValueError("give a folder 'gate make' wrote, or --mission and --output")
        mission, output, truth = args.mission, args.output, None
    body = json.loads(mission.read_text())
    api = http(args.url)
    workers = _workers_on_line(api)
    report = _gate_check(lambda out: follow(api, body, poll_s=args.poll, output=out),
                         body, output, truth, args.poll)  # fmt: skip
    after = _workers_on_line(api)  # workers that joined while it ran count too
    if workers is not None and after is not None:  # for 'gate scale'
        report["workers"] = dict(sorted((Counter(workers) | Counter(after)).items()))
    text = json.dumps(report, indent=1)
    if args.summary is not None:  # appended: a CI summary page gathers several steps
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(summary(report))
    if args.report is not None:  # the whole report there, its totals here
        args.report.write_text(text)
        print(summary(report))
    else:
        print(text)
    return 0 if report["passed"] else 2


def _setup_linux_parser(sub: Any) -> None:
    """``georeg setup-linux``: the Linux package's set-up (:mod:`georeg.deploy.linux`, the
    bundle's stdlib-only ``georeg-setup-linux.py``), with the same flags."""
    from georeg.deploy import linux  # noqa: PLC0415

    sp = sub.add_parser("setup-linux", description=linux.DESCRIPTION,
                        help="set up georeg's containers on this Linux machine (Podman "
                             "Quadlet services)")  # fmt: skip
    linux.add_arguments(sp)
    sp.set_defaults(fn=linux.run_setup)


def _soak_parsers(sub: Any) -> None:
    """``georeg soak`` and ``georeg load``, the Phase 6 load and soak tests (see
    :mod:`georeg.soak`). Both only report."""
    sk = sub.add_parser("soak", help="keep jobs coming, and report how the site holds up")
    sk.add_argument("mission", type=Path,
                    help="a mission's JSON: its orthophoto, output and the rest; the images "
                         "come from --source")  # fmt: skip
    sk.add_argument("--source", action="append", required=True, metavar="ROOT:FOLDER",
                    help="a job's images: every image in this folder of the share; one job "
                         "per --source, round after round (as inputs:site-a)")  # fmt: skip
    sk.add_argument("--concurrent", type=int, default=2, help="jobs in flight at once")
    sk.add_argument(
        "--rounds",
        type=int,
        help="stop after this many rounds of every --source (default: at Ctrl-C)",
    )
    sk.add_argument("--delete-done", action="store_true",
                    help="delete each job whose images all ended done (a job with a failed "
                         "image is kept, to look at)")  # fmt: skip
    sk.add_argument("--output", type=Path, metavar="FOLDER",
                    help="with --delete-done: the mission's output folder as this machine "
                         "sees it; a deleted job's folder in it goes too, so a long soak does "
                         "not fill the share")  # fmt: skip
    sk.add_argument("--pid", type=int,
                    help="the coordinator's process, to follow its memory (Linux, run on "
                         "the coordinator's machine)")  # fmt: skip
    sk.add_argument(
        "--sample",
        type=float,
        default=60.0,
        metavar="S",
        help="seconds between samples of the API, the queue and the machines",
    )
    sk.add_argument("--poll", type=float, default=5.0, metavar="S")
    sk.add_argument("--url", default="http://127.0.0.1:8000", help="the coordinator's API")
    sk.add_argument("--report", type=Path, help="write the report (JSON) here, and print "
                    "only its totals")  # fmt: skip
    sk.add_argument(
        "--samples", type=Path, help="append each sample here as it is taken (JSON lines)"
    )
    sk.set_defaults(fn=cmd_soak)
    ld = sub.add_parser("load", help="many callers reading the API at once")
    ld.add_argument("--clients", type=int, default=8)
    ld.add_argument("--requests", type=int, help="stop after this many calls")
    ld.add_argument("--seconds", type=float, help="stop after this long (default: Ctrl-C)")
    ld.add_argument(
        "--path",
        action="append",
        metavar="PATH",
        help="what to read (default: the web app's most frequent calls)",
    )
    ld.add_argument("--url", default="http://127.0.0.1:8000", help="the coordinator's API")
    ld.set_defaults(fn=cmd_load)


def cmd_soak(args: argparse.Namespace) -> int:
    from georeg.gate import http  # noqa: PLC0415
    from georeg.gate5 import from_folder  # noqa: PLC0415
    from georeg.soak import Soak, summary  # noqa: PLC0415

    api = http(args.url)
    mission = json.loads(args.mission.read_text())
    missions = [from_folder(api, mission, source) for source in args.source]

    def keep(sample: dict[str, Any]) -> None:
        if args.samples is not None:
            with args.samples.open("a", encoding="utf-8") as f:
                f.write(json.dumps(sample) + "\n")

    report = Soak(api, missions, concurrent=args.concurrent, rounds=args.rounds,
                  sample_s=args.sample, poll_s=args.poll, delete_done=args.delete_done,
                  output=args.output, pid=args.pid, on_sample=keep).run()  # fmt: skip
    report["sources"] = args.source
    text = json.dumps(report, indent=1)
    if args.report is not None:
        args.report.write_text(text)
        print(summary(report))
    else:
        print(text)
    return 0


def cmd_load(args: argparse.Namespace) -> int:
    from georeg.gate import http  # noqa: PLC0415
    from georeg.soak import LOAD_PATHS, load  # noqa: PLC0415

    report = load(http(args.url), clients=args.clients, requests=args.requests,
                  seconds=args.seconds, paths=args.path or LOAD_PATHS)  # fmt: skip
    print(json.dumps(report, indent=1))
    return 0


def _check_parser(sub: Any) -> None:
    """``georeg check``: the install checks (:mod:`georeg.install_check`)."""
    sp = sub.add_parser(
        "check",
        help="before a service starts: test the coordinator address, GPU, shares and AD "
        "it is given",
        description="Give the service's own command and arguments: georeg check worker "
        "--coordinator https://georeg.example.org --token-file t.txt --root in=/mnt/in. "
        "Exits 2 when a check fails, naming what to fix.",
    )
    sp.add_argument("--json", action="store_true", help="the findings as JSON")
    sp.add_argument("command", choices=("serve", "worker"), help="the service")
    sp.add_argument("args", nargs=argparse.REMAINDER, help="its arguments")
    sp.set_defaults(fn=cmd_check)


def cmd_check(args: argparse.Namespace) -> int:
    from georeg.install_check import as_json, findings, passed, summary  # noqa: PLC0415

    service = build_parser().parse_args([args.command, *args.args])
    found = list(findings(args.command, service))
    print(as_json(found) if args.json else summary(found))
    return 0 if passed(found) else 2


def _setup_windows_parser(sub: Any) -> None:
    """``georeg setup-windows``, run by the MSI (see :mod:`georeg.deploy.windows`)."""
    from georeg.deploy.windows import DEFAULT_ACCOUNT, DEFAULT_PG_PORT  # noqa: PLC0415

    sp = sub.add_parser("setup-windows", help="the Windows MSI's set-up step")
    sp.add_argument("--home", type=Path, required=True, help="the install folder")
    sp.add_argument("--data", type=Path, required=True, help="the data folder (ProgramData)")
    sp.add_argument("--role", choices=("coordinator", "worker"), default="coordinator")
    sp.add_argument("--account", default=DEFAULT_ACCOUNT,
                    help="the services' account, given access to the data folder")  # fmt: skip
    sp.add_argument("--port", type=int, default=8000, help="the coordinator's API port")
    sp.add_argument("--pg-port", type=int, default=DEFAULT_PG_PORT)
    sp.add_argument("--dsn", default="",
                    help="worker: the coordinator's database, USER@HOST:PORT/DB")  # fmt: skip
    sp.add_argument("--roots", default="",
                    help="storage roots, NAME=FOLDER separated by ';'")  # fmt: skip
    sp.add_argument("--no-basemap", action="store_true")
    sp.add_argument("--password-source", default="",
                    help="worker: where the coordinator's db.txt was copied")  # fmt: skip
    sp.add_argument("--ad-config", default="",
                    help="coordinator: the AD settings to sign users in with")  # fmt: skip
    sp.add_argument("--public-hosts", default="",
                    help="coordinator: the site's names, separated by ';'")  # fmt: skip
    sp.add_argument("--trusted-proxies", default="",
                    help="coordinator: its NGINX servers, separated by ';'")  # fmt: skip
    sp.add_argument("--coordinators", default="",
                    help="worker: the coordinator's https:// addresses through the site's "
                         "NGINX, separated by ';' (instead of --dsn)")  # fmt: skip
    sp.add_argument(
        "--token-source",
        default="",
        help="worker with --coordinators: where its worker token was copied",
    )
    sp.add_argument("--ca-source", default="",
                    help="worker with --coordinators: the site's CA certificate (none: "
                         "forget the one given before)")  # fmt: skip
    sp.add_argument(
        "--cache-gb",
        default="",
        help="worker with --coordinators and no roots: its cache's size in GB",
    )
    sp.add_argument("--checks", default="",
                    help="warn: install even when the install checks fail (default: "
                         "stop)")  # fmt: skip
    sp.add_argument("--av-exclusions", default="",
                    help="1: add the recommended Microsoft Defender exclusions; 0: remove "
                         "them; nothing: leave Defender as it is")  # fmt: skip
    sp.set_defaults(fn=cmd_setup_windows)
    av = sub.add_parser("defender-exclusions", help="the Windows MSI's uninstall step: "
                        "remove the Defender exclusions it added")  # fmt: skip
    av.add_argument("--remove", action="store_true", required=True,
                    help="remove them (the only step: setup-windows adds them)")  # fmt: skip
    av.add_argument("--home", type=Path, required=True, help="the install folder")
    av.add_argument("--data", type=Path, required=True, help="the data folder (ProgramData)")
    av.set_defaults(fn=cmd_defender_exclusions)


def cmd_setup_windows(args: argparse.Namespace) -> int:
    from georeg.deploy.windows import (  # noqa: PLC0415
        DEFAULT_ACCOUNT,
        FORGET,
        Layout,
        Options,
        check_argv,
        listed,
        one,
        setup,
    )
    from georeg.install_check import findings, passed, summary  # noqa: PLC0415

    def path(text: str) -> Path | None:
        return Path(text.strip()) if text.strip() else None

    av = args.av_exclusions.strip()  # "none" is no choice here: 0 says remove
    if av not in ("", "0", "1"):
        raise ValueError(f"AVEXCLUSIONS is 1 (add) or 0 (remove), got {av!r}")
    options = Options(role=args.role, account=args.account.strip() or DEFAULT_ACCOUNT,
                      port=args.port, pg_port=args.pg_port, roots=listed(args.roots),
                      dsn=one(args.dsn), basemap=not args.no_basemap,
                      password_source=path(args.password_source),
                      ad_config=path(args.ad_config), public_hosts=listed(args.public_hosts),
                      proxies=listed(args.trusted_proxies),
                      coordinators=listed(args.coordinators),
                      token_source=path(args.token_source),
                      ca_source=FORGET if args.ca_source.strip().lower() == FORGET
                      else path(args.ca_source),
                      cache_gb=float(gb) if (gb := one(args.cache_gb)) else None,
                      defender={"": None, "1": True, "0": False}[av])  # fmt: skip
    checks = one(args.checks).lower() or "stop"
    if checks not in ("stop", "warn"):
        raise ValueError(f"CHECKS is warn (install even when a check fails), got {checks!r}")
    layout = Layout(args.home, args.data)

    # The install checks, before anything changes: a failed one leaves the machine as it was.
    argv = check_argv(layout, options)
    found = list(findings(argv[0], build_parser().parse_args(argv)))
    print(summary(found))  # into the MSI's log
    if checks == "stop" and not passed(found):
        raise ValueError("the install checks failed (above): fix what they name and install "
                         "again, or install with CHECKS=warn")  # fmt: skip
    for written in setup(layout, options):
        print(f"wrote {written}")
    # Kept once the data folder is closed (setup), for the administrator to read again.
    (layout.logs / "install-check.txt").write_text(summary(found) + "\n", encoding="utf-8")
    return 0


def cmd_defender_exclusions(args: argparse.Namespace) -> int:
    from georeg.deploy.windows import Layout, defender_or_warn  # noqa: PLC0415

    return 0 if defender_or_warn(Layout(args.home, args.data), None, add=False) else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        logs.configure(args.log_format)  # GEOREG_LOG_FORMAT is not checked by argparse
        return int(args.fn(args))
    except (RpcFormatError, RasterioError, ValueError, OSError, ConnectorError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
