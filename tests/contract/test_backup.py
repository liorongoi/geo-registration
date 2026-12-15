"""The restore drill against a PostgreSQL of its own: archive its WAL, take a base
backup, add work after it, and restore: what came after the base backup is replayed from
the archive (NFR-OPS-004; plan, Phase 5)."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pg8000.native
import pytest

from georeg import backup
from georeg.jobs import ImageSpec, JobSpec, Resource, StageSpec
from georeg.jobs.postgres import PostgresOrchestrator

PASSWORD = "a-test-only-password"  # a throwaway cluster


class Cluster:
    def __init__(self, bin_dir: Path, data: Path, port: int, sockets: Path) -> None:
        self.bin, self.data, self.port, self.sockets = bin_dir, data, port, sockets

    def ctl(self, *args: str) -> None:
        options = f"-p {self.port} -c listen_addresses=127.0.0.1 -c fsync=off"
        if os.name != "nt":
            options += f" -k {self.sockets}"
        argv = [self.bin / "pg_ctl", "-D", self.data, "-l", self.data.parent / "log", "-w", "-o",
                options, *args]  # fmt: skip
        subprocess.run(argv, check=True, capture_output=True)  # noqa: S603

    def connect(self) -> pg8000.native.Connection:
        return pg8000.native.Connection("georeg", host="127.0.0.1", port=self.port,
                                        database="postgres", password=PASSWORD)  # fmt: skip

    @property
    def dsn(self) -> str:
        return f"georeg@127.0.0.1:{self.port}/postgres"


@pytest.fixture
def cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cluster]:
    try:
        bin_dir = Path(backup.pg_bin("initdb")).parent
    except backup.BackupError:
        pytest.skip("needs PostgreSQL's programs")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("initdb refuses root")
    monkeypatch.setenv("GEOREG_PG_BIN", str(bin_dir))
    pw = tmp_path / "pw"
    pw.write_text(PASSWORD)
    data = tmp_path / "data"
    initdb = [bin_dir / "initdb", "-D", data, "-U", "georeg", "--auth=scram-sha-256",
              f"--pwfile={pw}", "-E", "UTF8", "--no-locale"]  # fmt: skip
    subprocess.run(initdb, check=True, capture_output=True)  # noqa: S603
    c = Cluster(bin_dir, data, backup._free_port(), tmp_path)
    c.ctl("start")
    try:
        yield c
    finally:
        stop = [bin_dir / "pg_ctl", "-D", data, "-m", "immediate", "stop"]
        subprocess.run(stop, check=False, capture_output=True)  # noqa: S603


def _job(queue: PostgresOrchestrator, name: str) -> str:
    stages = (StageSpec("k", Resource.CPU),)
    return queue.submit(JobSpec("lior", (ImageSpec(name, stages),)))


def _archived(conn: pg8000.native.Connection, timeout_s: float = 60) -> None:
    """Switch to a new WAL segment and wait until the full one is archived."""
    [[segment]] = conn.run("SELECT pg_walfile_name(pg_switch_wal())")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        [[last, failed]] = conn.run("SELECT last_archived_wal, last_failed_wal "
                                    "FROM pg_stat_archiver")  # fmt: skip
        if last is not None and last >= segment:
            return
        assert failed is None, f"archiving failed at {failed}"
        time.sleep(0.1)
    raise AssertionError("the WAL was not archived in time")


def test_a_restore_replays_the_work_after_the_base_backup(cluster: Cluster, tmp_path: Path) -> None:
    folder = tmp_path / "backups"
    conn = cluster.connect()
    backup.configure(conn, folder)
    conn.close()
    cluster.ctl("restart")  # archive_mode takes effect
    queue = PostgresOrchestrator(cluster.connect, schema="georeg_jobs")
    _job(queue, "before")
    key = tmp_path / "secret.key"
    key.write_bytes(b"k")
    base = backup.take_base(cluster.dsn, PASSWORD, folder, [key])
    _job(queue, "after")  # only in the WAL archive
    conn = cluster.connect()
    _archived(conn)
    conn.close()
    queue.close()

    found = backup.check(folder, "georeg", PASSWORD)
    assert found["base_backup"] == base.folder.name
    assert found["rows"]["jobs"] == 2  # the base backup's job and the one replayed after it
    assert found["total_s"] < 3600  # the RTO, for a database this size

    data = tmp_path / "restored"
    done = backup.restore(folder, data)
    assert (data / "recovery.signal").exists()
    assert (data / "georeg-files" / "secret.key").read_bytes() == b"k"
    assert done.base == base
    auto = (data / "postgresql.auto.conf").read_text()
    assert "wal-get" in auto
    assert auto.rstrip().endswith("archive_mode = off")  # a restored copy archives nothing

    removed = backup.prune(folder, 0)  # the newest base backup and the WAL it needs stay
    assert removed
    assert all(p.name[:24] < base.start_wal for p in removed)
    assert backup.bases(folder) == [base]
