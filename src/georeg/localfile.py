"""What a coordinator without a database still remembers: a small SQLite file in a folder of
its own, for the settings (:mod:`georeg.settings`), the saved map services
(:mod:`georeg.connectors.library`) and the workflows (:mod:`georeg.workflow`). The services'
passwords are sealed with a key beside it.

Each document is JSON, read and written whole in one transaction, so a crash leaves the old
one, and two servers of one account do not undo each other's changes.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Final

#: How long a change waits for another server's, seconds.
_WAIT_S: Final = 10.0


def default_folder() -> Path:
    """Where this account's programs keep their data."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "georeg-server"


class LocalFile:
    """The file at ``path``, made when there is none; readable by this account only,
    but on Windows by whom its folder lets (the default one is the account's own).
    OSError when it cannot be written, ValueError when it is something else."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
        try:
            with self._transaction(write=True) as db:
                db.execute("CREATE TABLE IF NOT EXISTS docs (name TEXT PRIMARY KEY, body TEXT)")
        except sqlite3.OperationalError as e:
            raise OSError(f"{path}: {e}") from None
        except sqlite3.DatabaseError as e:
            raise ValueError(f"{path}: {e}") from None

    @contextlib.contextmanager
    def _transaction(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        with contextlib.closing(
            sqlite3.connect(self.path, timeout=_WAIT_S, isolation_level=None)
        ) as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.execute("COMMIT")  # an exception closes it instead: nothing is changed

    @contextlib.contextmanager
    def rows(self, name: str, *, write: bool = False) -> Iterator[list[dict[str, Any]]]:
        """The document ``name``, a list; with ``write``, kept as the block leaves it."""
        with self._transaction(write=write) as db:
            found = db.execute("SELECT body FROM docs WHERE name = ?", (name,)).fetchone()
            rows: list[dict[str, Any]] = json.loads(found[0]) if found else []
            yield rows
            if write:
                db.execute("INSERT OR REPLACE INTO docs VALUES (?, ?)", (name, json.dumps(rows)))

    # Many small documents of one kind, each changed without the others: "<kind>:<id>".

    def entries(self, kind: str) -> list[dict[str, Any]]:
        """Every document of ``kind``."""
        with self._transaction(write=False) as db:
            found = db.execute("SELECT body FROM docs WHERE name GLOB ?", (f"{kind}:*",))
            return [json.loads(body) for (body,) in found]

    def change(self, kind: str, kept: Mapping[str, object], gone: Iterable[str] = ()) -> None:
        """Keep the documents ``kept``, by id, and drop those ``gone``, in one step."""
        with self._transaction(write=True) as db:
            db.executemany("INSERT OR REPLACE INTO docs VALUES (?, ?)",
                           [(f"{kind}:{i}", json.dumps(d)) for i, d in kept.items()])  # fmt: skip
            db.executemany("DELETE FROM docs WHERE name = ?", [(f"{kind}:{i}",) for i in gone])
