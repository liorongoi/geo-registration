"""Backups of the coordinator's database for a 15 min RPO and a 1 h RTO (SRS NFR-OPS-004;
plan, Phase 5).

Everything a site keeps lives in PostgreSQL: the queue, the settings, the GCP and AOI
libraries, the tokens and the audit log. A backup is PostgreSQL's own: base backups taken
by ``pg_basebackup`` on a schedule, and every WAL segment archived as the server fills it
(``archive_command``), at least every :data:`ARCHIVE_TIMEOUT_S` seconds even when it is
quiet. A restore takes the newest base backup before the moment asked for and replays the
archived WAL up to it, so at most the last few minutes are lost. The few files a
coordinator keeps beside the database (its secret key, its sign-in settings) are copied
with each base backup when named.

The backups go to a folder on the share (no object storage: the sites are air-gapped)::

    <folder>/base/<UTC time>/base.tar.gz, pg_wal.tar.gz, files/..., done.json
    <folder>/wal/<segment>.gz

``done.json`` is written last: a base backup without it was cut short and is passed over.
:func:`check` restores the newest backup into a scratch folder, starts it on a private
port, waits for the WAL replay and reads the queue back: the restore drill, timed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from georeg.qa.report import atomic_write

log = logging.getLogger(__name__)

#: The longest a quiet server waits before it archives a part-filled WAL segment: with a
#: base backup at least daily, the most a restore can lose (the RPO is 15 min).
ARCHIVE_TIMEOUT_S: Final = 300
#: How long base backups are kept by default (the plan's default, Lior's question 4).
KEEP_DAYS: Final = 14
#: A WAL file's name as PostgreSQL gives it to ``archive_command``.
_WAL = re.compile(r"[0-9A-F]{24}(\.partial|\.[0-9A-F]{8}\.backup)?|[0-9A-F]{8}\.history")
_STAMP = "%Y%m%dT%H%M%SZ"
_DONE = "done.json"


class BackupError(ValueError):
    """A backup, archive or restore that cannot be done; the message says why."""


# ------------------------------------------------------------------ the server's tools


def pg_bin(name: str) -> str:
    """The PostgreSQL program ``name`` (pg_basebackup, pg_ctl): in ``GEOREG_PG_BIN``, on
    the PATH, or in the newest /usr/lib/postgresql/*/bin."""
    exe = name + (".exe" if os.name == "nt" else "")
    if (given := os.environ.get("GEOREG_PG_BIN")) and (Path(given) / exe).is_file():
        return str(Path(given) / exe)
    if found := shutil.which(name):
        return found
    places = sorted((str(p) for p in Path("/usr/lib/postgresql").glob("*/bin")),
                     key=lambda p: int(Path(p).parent.name) if Path(p).parent.name.isdigit()
                     else 0, reverse=True)  # fmt: skip
    for place in places:
        if place and (Path(place) / exe).is_file():
            return str(Path(place) / exe)
    raise BackupError(f"{name} not found: set GEOREG_PG_BIN to PostgreSQL's bin folder")


@dataclass(frozen=True, slots=True)
class Dsn:
    user: str
    host: str
    port: int
    database: str

    @classmethod
    def parse(cls, dsn: str) -> Dsn:
        user, _, rest = dsn.partition("@")
        hostport, _, database = rest.partition("/")
        host, _, port = hostport.rpartition(":")
        if not (user and host and database and port.isdigit()):
            raise ValueError(f"expected user@host:port/database, got {dsn!r}")
        return cls(user, host, int(port), database)


def _run(argv: Sequence[str], password: str | None = None) -> None:
    env = dict(os.environ)
    if password is not None:
        env["PGPASSWORD"] = password  # to the program only, never on its command line
    done = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)  # noqa: S603
    if done.returncode:
        raise BackupError(f"{Path(argv[0]).name} failed: {done.stderr.strip()[-2000:]}")


# ------------------------------------------------------------------ base backups


@dataclass(frozen=True, slots=True)
class BaseBackup:
    """A finished base backup: its folder, when it was taken and the first WAL it needs."""

    folder: Path
    taken_at: float
    start_wal: str
    files: tuple[str, ...]


def bases(folder: Path) -> list[BaseBackup]:
    """The finished base backups in ``folder``, oldest first."""
    found = []
    for d in sorted((folder / "base").glob("*")):
        try:
            done = json.loads((d / _DONE).read_text(encoding="utf-8"))
            found.append(BaseBackup(d, float(done["taken_at"]), str(done["start_wal"]),
                                    tuple(done.get("files", ()))))  # fmt: skip
        except (OSError, ValueError, KeyError, TypeError):
            continue  # cut short, or not one of ours
    return found


def _start_wal(base_tar: Path) -> str:
    """The first WAL segment a base backup needs, from its backup_label."""
    try:
        with tarfile.open(base_tar, "r:gz") as tar:
            member = tar.extractfile("backup_label")
            label = member.read().decode("ascii") if member is not None else ""
    except (KeyError, tarfile.TarError, OSError):
        label = ""
    if m := re.search(r"START WAL LOCATION: .*\(file ([0-9A-F]{24})\)", label):
        return m.group(1)
    raise BackupError("the base backup has no backup_label")


def take_base(
    dsn: str,
    password: str | None,
    folder: Path,
    files: Sequence[Path] = (),
    *,
    clock: Callable[[], float] = time.time,
) -> BaseBackup:
    """A base backup of the database ``dsn`` names (its user needs the REPLICATION right),
    with copies of ``files``, into ``folder``."""
    d = Dsn.parse(dsn)
    names = [f.name for f in files]
    if len(set(names)) != len(names):
        raise BackupError("two of the files to keep have the same name")
    stamp = datetime.fromtimestamp(clock(), UTC).strftime(_STAMP)
    final = folder / "base" / stamp
    if final.exists():
        raise BackupError(f"{final} exists: one base backup a second")
    work = folder / "base" / f".{stamp}.partial"
    shutil.rmtree(work, ignore_errors=True)
    work.parent.mkdir(parents=True, exist_ok=True)
    try:
        _run([pg_bin("pg_basebackup"), "-h", d.host, "-p", str(d.port), "-U", d.user,
              "-D", str(work), "-Ft", "-z", "-X", "stream", "--checkpoint=fast", "-w"],
             password)  # fmt: skip
        now = clock()  # consistent from here: a restore to a moment needs it before
        if extra := sorted(p.name for p in work.glob("*.tar.gz")
                           if p.name not in ("base.tar.gz", "pg_wal.tar.gz")):  # fmt: skip
            raise BackupError(f"the database uses tablespaces ({', '.join(extra)}), which "
                              "these backups do not take: keep it in the data folder")  # fmt: skip
        (work / "files").mkdir()
        for f in files:
            shutil.copy2(f, work / "files" / f.name)
        start = _start_wal(work / "base.tar.gz")
        done = {"taken_at": now, "start_wal": start, "files": names, "database": d.database}
        atomic_write(work / _DONE, lambda p: p.write_text(json.dumps(done), encoding="utf-8"))
        work.rename(final)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return BaseBackup(final, now, start, tuple(names))


# ------------------------------------------------------------------ the WAL archive


def _wal_name(name: str) -> str:
    if not _WAL.fullmatch(name):
        raise BackupError(f"not a WAL file's name: {name!r}")
    return name


def _digest(chunks: Iterator[bytes]) -> bytes:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.digest()


def _chunks(f: Any) -> Iterator[bytes]:
    while c := f.read(2**20):
        yield c


def archive_wal(path: Path, name: str, folder: Path) -> None:
    """Keep the WAL file ``path`` (PostgreSQL's ``%p``) as ``name`` (``%f``) in ``folder``:
    written whole and synced before PostgreSQL may recycle it. The same file archived again
    is accepted; a different one under a name already kept is refused (two servers
    archiving to one folder)."""
    dest = folder / "wal" / f"{_wal_name(name)}.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with path.open("rb") as new, gzip.open(dest, "rb") as old:
            if _digest(_chunks(new)) == _digest(_chunks(old)):
                return
        raise BackupError(f"{dest} holds a different {name}: is another server archiving here?")

    def write(tmp: Path) -> None:
        with path.open("rb") as src, tmp.open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1, mtime=0) as gz:
                shutil.copyfileobj(src, gz, 2**20)
            raw.flush()
            os.fsync(raw.fileno())

    atomic_write(dest, write)
    if os.name != "nt":  # the rename, too, on disk before PostgreSQL recycles the segment
        fd = os.open(dest.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def fetch_wal(name: str, dest: Path, folder: Path) -> bool:
    """Write the archived WAL file ``name`` to ``dest`` (PostgreSQL's ``restore_command``);
    False when it is not archived (the end of the archive, for a restore)."""
    src = folder / "wal" / f"{_wal_name(name)}.gz"
    if not src.is_file():
        return False
    with gzip.open(src, "rb") as gz:
        atomic_write(dest, lambda p: p.write_bytes(gz.read()))
    return True


def prune(folder: Path, keep_days: float = KEEP_DAYS, *,
          clock: Callable[[], float] = time.time) -> list[Path]:  # fmt: skip
    """Remove base backups older than ``keep_days`` (the newest always stays) and the WAL
    no kept base backup needs; returns what was removed."""
    found = bases(folder)
    if not found:
        return []
    removed = []
    for partial in (folder / "base").glob(".*.partial"):  # cut short over a day ago
        if partial.stat().st_mtime < clock() - 86400:
            shutil.rmtree(partial, ignore_errors=True)
            removed.append(partial)
    cutoff = clock() - keep_days * 86400
    old = [b for b in found[:-1] if b.taken_at < cutoff]
    for b in old:
        shutil.rmtree(b.folder)
        removed.append(b.folder)
    first = min(b.start_wal for b in found if b not in old)
    for w in sorted((folder / "wal").glob("*.gz")):
        segment = w.name.removesuffix(".gz")
        if not segment.endswith(".history") and segment[:24] < first:
            w.unlink()
            removed.append(w)
    return removed


def _self(*args: str) -> str:
    """A command line that runs this georeg (for PostgreSQL to call)."""
    return " ".join([_quoted(sys.executable), "-m", "georeg.cli", *args])


def configure(conn: Any, folder: Path) -> None:
    """Set the server ``conn`` is connected to (as a superuser) to archive its WAL into
    ``folder`` (``ALTER SYSTEM``); archive_mode takes effect at its next restart. The
    command names this georeg and ``folder`` as this machine sees them, so run it on the
    database's own machine, as an account PostgreSQL's can reach both from."""
    command = _self("backup", "wal", '"%p"' if os.name == "nt" else "%p", "%f", "--to",
                    _quoted(str(folder.resolve())))  # fmt: skip
    for name, value in (("archive_mode", "on"), ("archive_command", command),
                        ("archive_timeout", str(ARCHIVE_TIMEOUT_S))):  # fmt: skip
        conn.run(f"ALTER SYSTEM SET {name} = {_conf_text(value)}")
    conn.run("SELECT pg_reload_conf()")


# ------------------------------------------------------------------ restoring


def _conf_text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _quoted(arg: str) -> str:
    """``arg`` for the shell PostgreSQL runs ``restore_command`` in."""
    if os.name == "nt":
        return '"' + arg.replace('"', "") + '"'
    return "'" + arg.replace("'", "'\\''") + "'"


@dataclass(frozen=True, slots=True)
class Restored:
    data: Path
    base: BaseBackup
    target: float | None


def restore(folder: Path, data: Path, at: float | None = None) -> Restored:
    """Put the newest base backup taken before ``at`` (None: the newest) into ``data``, an
    empty or new folder, set to replay the archived WAL up to ``at`` (None: all of it) when
    PostgreSQL starts there. The kept files are in ``data/georeg-files`` to put back."""
    found = [b for b in bases(folder) if at is None or b.taken_at <= at]
    if not found:
        raise BackupError(f"no finished base backup in {folder}"
                          + ("" if at is None else " before that time"))  # fmt: skip
    base = found[-1]
    if data.exists() and any(data.iterdir()):
        raise BackupError(f"{data} is not empty: restore into a new folder")
    data.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        data.chmod(0o700)  # PostgreSQL refuses a data folder others can read
    with tarfile.open(base.folder / "base.tar.gz", "r:gz") as tar:
        tar.extractall(data, filter="data")
    with tarfile.open(base.folder / "pg_wal.tar.gz", "r:gz") as tar:
        tar.extractall(data / "pg_wal", filter="data")
    if base.files:
        shutil.copytree(base.folder / "files", data / "georeg-files")
    command = _self("backup", "wal-get", "%f", '"%p"' if os.name == "nt" else "%p", "--from",
                    _quoted(str(folder.resolve())))  # fmt: skip
    # Not into the archive it came from: a restored copy archives once someone sets it
    # to (georeg backup configure), so that a test restore never mixes in its timeline.
    lines = [f"restore_command = {_conf_text(command)}",
             "recovery_target_action = 'promote'", "archive_mode = off"]  # fmt: skip
    if at is not None:
        when = datetime.fromtimestamp(at, UTC).strftime("%Y-%m-%d %H:%M:%S+00")
        lines.append(f"recovery_target_time = {_conf_text(when)}")
    with (data / "postgresql.auto.conf").open("a", encoding="utf-8") as f:
        f.write("\n# georeg restore\n" + "\n".join(lines) + "\n")
    (data / "recovery.signal").touch()
    # Debian keeps these in /etc, out of the backup: a restored folder needs its own.
    if not (data / "postgresql.conf").exists():
        (data / "postgresql.conf").write_text("# georeg restore: settings in .auto.conf\n")
    if not (data / "pg_hba.conf").exists():
        (data / "pg_hba.conf").write_text("host all all 127.0.0.1/32 scram-sha-256\n")
    if not (data / "pg_ident.conf").exists():
        (data / "pg_ident.conf").write_text("")
    return Restored(data, base, at)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def check(
    folder: Path,
    user: str,
    password: str | None,
    *,
    database: str = "postgres",
    schema: str = "georeg_jobs",
    timeout_s: float = 3600,
) -> dict[str, Any]:
    """The restore drill: the newest backup restored into a scratch folder, started on a
    private port (this machine only, with the backup's own users and passwords), its WAL
    replayed, and the queue read back. Returns what it found and how long each step took
    (their sum is the time to restore, the RTO)."""
    import pg8000.exceptions  # noqa: PLC0415 (the server's commands only)
    import pg8000.native  # noqa: PLC0415

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="georeg-restore-") as tmp:
        data = Path(tmp) / "data"
        restored = restore(folder, data)
        took_restore = time.monotonic() - started
        # Only this machine, with passwords: the drill holds the site's data.
        (data / "pg_hba.conf").write_text("host all all 127.0.0.1/32 scram-sha-256\n",
                                          encoding="ascii")  # fmt: skip
        port = _free_port()
        options = f"-p {port} -c listen_addresses=127.0.0.1 -c archive_mode=off"
        if os.name != "nt":
            options += f" -k {_quoted(tmp)}"
        log_file = Path(tmp) / "log"
        ctl = pg_bin("pg_ctl")
        try:
            _run([ctl, "-D", str(data), "-l", str(log_file), "-w", "-t", str(int(timeout_s)),
                  "-o", options, "start"])  # fmt: skip

            def connect() -> pg8000.native.Connection:
                return pg8000.native.Connection(user, host="127.0.0.1", port=port,
                                                database=database, password=password)  # fmt: skip

            conn = _until(connect, timeout_s)
            try:
                _until(lambda: not conn.run("SELECT pg_is_in_recovery()")[0][0] or None,
                       timeout_s)  # fmt: skip
                found = _contents(conn, schema)
            finally:
                conn.close()
        except (BackupError, pg8000.exceptions.Error) as exc:
            tail = log_file.read_text(errors="replace")[-2000:] if log_file.exists() else ""
            raise BackupError(f"the restored database could not be read: {exc}\n{tail}") from None
        finally:
            subprocess.run([ctl, "-D", str(data), "-m", "fast", "-w", "stop"],  # noqa: S603
                           capture_output=True, check=False)  # fmt: skip
    return {"base_backup": restored.base.folder.name,
            "taken_at": datetime.fromtimestamp(restored.base.taken_at, UTC).isoformat(),
            "restore_s": round(took_restore, 1),
            "total_s": round(time.monotonic() - started, 1), **found}  # fmt: skip


def _until[T](get: Callable[[], T | None], timeout_s: float) -> T:
    """``get()`` once it gives something, trying for ``timeout_s`` seconds."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if (got := get()) is not None:
                return got
        except Exception as exc:  # the server still starting
            if time.monotonic() > deadline:
                raise BackupError(f"the restored server did not answer: {exc}") from None
        if time.monotonic() > deadline:
            raise BackupError("the restored server did not finish replaying the WAL")
        time.sleep(0.2)


def _contents(conn: Any, schema: str) -> dict[str, Any]:
    """The queue's tables and their rows in the restored database."""
    from georeg.jobs.postgres import quoted_schema  # noqa: PLC0415

    quoted = quoted_schema(schema)
    tables = [r[0] for r in conn.run(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = :s "
        "ORDER BY table_name", s=schema)]  # fmt: skip
    if not tables:
        raise BackupError(f"the restored database has no {schema} schema")
    rows = {t: int(conn.run(f'SELECT count(*) FROM {quoted}."{t}"')[0][0]) for t in tables}  # noqa: S608 (names from the catalogue)
    return {"schema": schema, "rows": rows}


__all__ = ["ARCHIVE_TIMEOUT_S", "KEEP_DAYS", "BackupError", "BaseBackup", "Restored",
           "archive_wal", "bases", "check", "configure", "fetch_wal", "pg_bin", "prune", "restore",
           "take_base"]  # fmt: skip
