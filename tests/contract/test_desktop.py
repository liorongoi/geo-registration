"""georeg's desktop start (georeg.deploy.desktop) with the real PostgreSQL programs and the
real coordinator: what the per-user Windows installer sets up, on any system."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from georeg.deploy.desktop import Site, prepare
from georeg.deploy.windows import Layout


@pytest.mark.skipif(os.name == "nt", reason="stands in for the .exe files with links; the "
                                            "Windows CI installs the real ones")  # fmt: skip
def test_the_database_and_the_coordinator_come_up_and_stop(tmp_path: Path) -> None:
    pg_ctl = shutil.which("pg_ctl") or next(
        (str(p) for p in Path("/usr/lib/postgresql").glob("*/bin/pg_ctl")), None)  # fmt: skip
    if pg_ctl is None or os.geteuid() == 0:  # initdb refuses root
        pytest.skip("no PostgreSQL this user can start")
    layout = Layout(tmp_path / "home", tmp_path / "data")
    programs = {name: str(Path(pg_ctl).with_name(name)) for name in ("initdb", "pg_ctl")}
    for name, real in programs.items():
        _script(layout.home / "pgsql" / "bin" / f"{name}.exe", real)
    _script(layout.python, sys.executable)
    prepare(layout, tmp_path / "work")
    site = Site(layout, port=18200, pg_port=18300)
    try:
        site.start(timeout=300)
        assert site.healthy()
        assert site.active_jobs() == 0
        site.restart()  # the queue's tables are there already
        assert site.healthy()
    finally:
        site.stop()
    assert not (layout.pgdata / "postmaster.pid").exists()


def _script(path: Path, program: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{program}" "$@"\n')
    path.chmod(0o755)
