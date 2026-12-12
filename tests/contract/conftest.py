"""Databases for the contract tests of the persistent implementations.

The PostgreSQL queue is tested against ``GEOREG_TEST_PG`` (``user@host:port/database``,
trust or peer authentication) when it is set; otherwise against a throwaway cluster
started from the PostgreSQL binaries found on the machine (``initdb`` and ``pg_ctl`` on
the PATH, in ``PG_BIN`` or ``PGBIN``, or under ``/usr/lib/postgresql``). Without either the
tests are skipped, unless ``GEOREG_REQUIRE_PG`` is set (the Linux CI jobs), which makes a
missing database fail them.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pg8000.native
import pytest

Connect = Callable[[], pg8000.native.Connection]


def _binaries() -> Path | None:
    candidates = [os.environ.get("PG_BIN", ""), os.environ.get("PGBIN", "")]
    if found := shutil.which("pg_ctl"):
        candidates.append(str(Path(found).parent))
    candidates += sorted((str(p) for p in Path("/usr/lib/postgresql").glob("*/bin")),
                         reverse=True)  # fmt: skip
    for c in candidates:
        if c and ((Path(c) / "initdb").exists() or (Path(c) / "initdb.exe").exists()):
            return Path(c)
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="session")
def pg_connect() -> Iterator[Connect | None]:
    """Opens a connection to the test database; None when there is none."""
    if dsn := os.environ.get("GEOREG_TEST_PG"):
        user, rest = dsn.split("@", 1)
        hostport, database = rest.split("/", 1)
        host, port = hostport.rsplit(":", 1)
        yield lambda: pg8000.native.Connection(user, host=host, port=int(port), database=database)
        return
    bin_dir = _binaries()
    if bin_dir is None or (hasattr(os, "geteuid") and os.geteuid() == 0):  # initdb refuses root
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="georeg-pg-") as tmp:
        data = Path(tmp) / "data"
        try:
            subprocess.run([bin_dir / "initdb", "-D", data, "-A", "trust", "-U", "georeg"],
                           check=True, capture_output=True)  # fmt: skip
            # The free port can be taken before the server binds it (another pytest-xdist
            # worker starting its own cluster): then try another.
            for tries_left in reversed(range(3)):
                port = _free_port()
                options = f"-p {port} -c listen_addresses=127.0.0.1 -c fsync=off"
                if os.name != "nt":
                    options += f" -k {tmp}"  # its Unix socket in the temporary folder
                try:
                    subprocess.run([bin_dir / "pg_ctl", "-D", data, "-l", Path(tmp) / "log",
                                    "-w", "-o", options, "start"],
                                   check=True, capture_output=True)  # fmt: skip
                    break
                except subprocess.CalledProcessError:
                    if not tries_left:
                        raise
        except (OSError, subprocess.CalledProcessError):
            if os.environ.get("GEOREG_REQUIRE_PG"):
                raise
            yield None  # this machine's PostgreSQL would not start: the tests skip
            return
        try:
            yield lambda: pg8000.native.Connection("georeg", host="127.0.0.1", port=port,
                                                   database="postgres")  # fmt: skip
        finally:
            subprocess.run([bin_dir / "pg_ctl", "-D", data, "-m", "immediate", "stop"],
                           check=False, capture_output=True)  # fmt: skip


@pytest.fixture
def pg_schema(pg_connect: Connect | None) -> Iterator[tuple[Connect, str]]:
    """A connection factory and a prefix for fresh schemas, dropped afterwards."""
    if pg_connect is None:
        if os.environ.get("GEOREG_REQUIRE_PG"):
            pytest.fail("no PostgreSQL for the persistent queue's tests (set GEOREG_TEST_PG)")
        pytest.skip("no PostgreSQL: set GEOREG_TEST_PG or install PostgreSQL")
    prefix = f"georeg_test_{uuid.uuid4().hex[:12]}"
    yield pg_connect, prefix
    conn = pg_connect()
    for (name,) in conn.run("SELECT nspname FROM pg_namespace WHERE nspname LIKE :p",
                            p=prefix + "%") or []:  # fmt: skip
        conn.run(f"DROP SCHEMA {name} CASCADE")
    conn.close()
