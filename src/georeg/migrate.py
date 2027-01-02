"""Moving a site from one setup to another (SRS NFR-OPS-011; plan, Phase 6).

Everything a site keeps is in its PostgreSQL schema (the queue and its history, the audit
log, the settings, the GCP and AOI libraries, the watch folders, the tokens, the saved
map-service connections), and every stored path is ``root:relative`` (georeg.jobs.storage),
so a site moves between setups (Windows MSI, Linux containers, OpenShift) like this:

1. **drain**: the workers finish their tasks (``georeg drain``), and the coordinator stops;
2. **export**: ``georeg migrate export`` writes every table of the schema, as PostgreSQL
   reads it (``row_to_json``), to a folder, with a manifest of the row counts and their
   digests, and the coordinator's map-service key beside it (``--secret-key-file``);
3. **import**: on the new setup's database, ``georeg migrate import`` makes the tables
   (the stores' own), refuses one that already holds jobs or an audit log, and loads the
   rows; ``--rename-root old=new`` renames a storage root in the stored paths, for a site
   whose new roots are named otherwise (the roots' folders are each machine's own:
   nothing in the database names one);
4. **verify**: the rows read back as the manifest says (renamed roots allowed for), and
   the audit log's hash chain is whole. Import runs it; ``georeg migrate verify`` again.

Nothing here reaches outside the two databases and the folder: the sites are air-gapped.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import importlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from georeg.jobs.storage import ROOT_NAME, StorageError, split
from georeg.qa.report import atomic_write

if TYPE_CHECKING:
    import pg8000.native

Connect = Callable[[], "pg8000.native.Connection"]

#: The format of an export's folder.
FORMAT: Final = 1
MANIFEST: Final = "manifest.json"
#: The coordinator's map-service key, copied beside the tables when named.
KEY_FILE: Final = "connections.key"
#: Rows read or written at once.
BATCH: Final = 2000
#: The stores whose tables a site keeps, as ``module:class``; each makes its tables.
STORES: Final = (
    "georeg.jobs.postgres:PostgresOrchestrator",
    "georeg.settings:PostgresSettings",
    "georeg.gcp_library:PostgresGcpLibrary",
    "georeg.aoi_library:PostgresAoiLibrary",
    "georeg.audit:PostgresAuditLog",
    "georeg.watch:PostgresWatchStore",
    "georeg.workflow:PostgresWorkflowStore",
    "georeg.coordinator.tokens:PostgresTokenStore",
    "georeg.coordinator.worker_tokens:PostgresWorkerTokenStore",
    "georeg.jobs.nodes:PostgresNodeStore",
    "georeg.connectors.library:PostgresConnectionStore",
    "georeg.coordinator.delivery:PostgresDeliveryStore",
)
#: Tables whose rows are copied exactly as they are: the audit log's hash chain covers
#: its entries' text, so no root is renamed in them (the entries say what happened then).
_AS_THEY_ARE: Final = ("audit",)
#: Columns of people's and the pipeline's own words, never renamed: "data:checked" in a
#: question is prose, whatever root is named data.
_PROSE: Final = {
    "questions": frozenset({"text", "suggestion", "evidence", "answer", "options"}),
    "images": frozenset({"message"}),
}
#: JSON keys of words, not paths, wherever they are.
_PROSE_KEYS: Final = frozenset({"message", "reason", "error", "note", "text", "comment"})
#: JSON keys that may hold a whole storage root ("data:"): a workflow's folder.
_ROOT_KEYS: Final = frozenset({"folder"})
#: A data: URI ("data:image/png;base64,...") is no path on a root named data.
#: A table's or sequence's name as the stores make them.
_SQL_NAME: Final = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_DATA_URI: Final = re.compile(r"data:[\w.+-]+/[\w.+-]+[;,]")


class MigrateError(ValueError):
    """A migration that cannot be done, or a copy that does not match; says why."""


def export(connect: Connect, schema: str, to: Path, *, key_file: Path | None = None,
           now: Callable[[], float] = time.time) -> dict[str, Any]:  # fmt: skip
    """Writes the schema's tables to the new folder ``to`` and returns the manifest.
    Refuses while a worker holds a task: drain the workers first."""
    from georeg.jobs.postgres import close_quietly, quoted_schema  # noqa: PLC0415

    s = quoted_schema(schema)
    if key_file is not None and not key_file.is_file():
        raise MigrateError(f"no key file {key_file}")
    if to.exists():
        raise MigrateError(f"{to} exists: export into a new folder")
    made = False
    conn = connect()
    try:
        conn.run("START TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")  # one snapshot
        tables = _tables(conn, schema)
        if "tasks" in tables:
            sql = f"SELECT count(*) FROM {s}.tasks WHERE state = 'leased'"  # noqa: S608 (checked)
            leased = conn.run(sql)[0][0]
            if leased:
                raise MigrateError(
                    f"{leased} task(s) are running: drain the workers (georeg drain, or stop "
                    "them) and stop the coordinator first"
                )
        # the export holds the site's tokens, audit log and key: its owner's alone
        to.mkdir(parents=True, mode=0o700)
        made = True
        to.chmod(0o700)
        manifest = _export_tables(conn, schema, s, tables, to, key_file=key_file, now=now)
    except BaseException:
        if made:
            shutil.rmtree(to, ignore_errors=True)  # a part export is no export
        raise
    finally:
        close_quietly(conn)
    return manifest


def _export_tables(conn: pg8000.native.Connection, schema: str, s: str, tables: list[str],
                   to: Path, *, key_file: Path | None,
                   now: Callable[[], float]) -> dict[str, Any]:  # fmt: skip
    """Writes each table, the key and the manifest into ``to`` (in the snapshot)."""
    found: dict[str, dict[str, Any]] = {}
    roots: set[str] = set()
    for name in tables:
        digest, n = hashlib.sha256(), 0
        with gzip.open(to / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for line in _rows(conn, s, name, in_transaction=True):
                f.write(line + "\n")
                digest.update(line.encode() + b"\n")
                n += 1
                roots |= _roots(name, line)
        found[name] = {"rows": n, "sha256": digest.hexdigest()}
    sequences = dict(conn.run("SELECT sequencename, last_value FROM pg_sequences WHERE "
                              "schemaname = :s ORDER BY 1", s=schema))  # fmt: skip
    conn.run("COMMIT")
    if key_file is not None:
        fd = os.open(to / KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(key_file.read_bytes())
    manifest = {
        "format": FORMAT,
        "schema": schema,
        "exported_at": now(),
        "tables": found,
        "roots": sorted(roots),
        # where each counter stood (a job's place in the queue, the serial columns)
        "sequences": sequences,
        "key": key_file is not None,
    }
    text = json.dumps(manifest, indent=1)
    atomic_write(to / MANIFEST, lambda p: p.write_text(text, encoding="utf-8"))
    return manifest


def import_(
    connect: Connect,
    schema: str,
    source: Path,
    *,
    rename: Mapping[str, str] | None = None,
    replace: bool = False,
) -> dict[str, Any]:
    """Loads an export into ``schema`` (its tables made first), all in one transaction, then
    verifies it. Refuses a schema that holds jobs or audit entries unless ``replace``."""
    from georeg.jobs.postgres import close_quietly, quoted_schema  # noqa: PLC0415

    manifest = read_manifest(source)
    renames = _check_renames(rename or {}, manifest["roots"])
    make_tables(connect, schema)
    s = quoted_schema(schema)
    conn = connect()
    try:
        here = _tables(conn, schema)
        if missing := sorted(set(manifest["tables"]) - set(here)):
            raise MigrateError(f"this georeg has no table {', '.join(missing)}: install the "
                               "version the export came from, or a later one")  # fmt: skip
        if not replace:
            for name in ("jobs", "audit_log"):
                if name in here and conn.run(f"SELECT 1 FROM {s}.{name} LIMIT 1"):  # noqa: S608
                    raise MigrateError(f"{schema} holds {name} already: import into a new "
                                       "setup's empty database, or give --replace")  # fmt: skip
        conn.run("START TRANSACTION")
        conn.run(f"TRUNCATE {', '.join(f'{s}.{t}' for t in here)} CASCADE")
        for name in _in_order(conn, schema, list(manifest["tables"])):
            columns = _columns(conn, schema, name)
            _load(conn, s, name, columns, _read(source, name, renames))
        for name, value in manifest["sequences"].items():
            if value is not None:  # None: never used
                conn.run("SELECT setval(:q, :v)", q=f"{s}.{_ident(name)}", v=value)
        if differ := _differ(conn, schema, manifest, source, renames, in_transaction=True):
            raise MigrateError(f"these tables do not match the export, so nothing was kept: "
                               f"{'; '.join(differ)}")  # fmt: skip
        conn.run("COMMIT")
    except BaseException:
        with contextlib.suppress(Exception):  # the connection may be gone: the error says why
            conn.run("ROLLBACK")
        raise
    finally:
        close_quietly(conn)
    return _checked(connect, schema, manifest, renames)


def verify(connect: Connect, schema: str, source: Path, *,
           rename: Mapping[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
    """Reads the schema's tables back against the export (with ``rename`` applied to it)
    and checks the audit log's hash chain; raises :class:`MigrateError` at a difference.
    Returns what was checked."""
    from georeg.jobs.postgres import close_quietly  # noqa: PLC0415

    manifest = read_manifest(source)
    renames = _check_renames(rename or {}, manifest["roots"])
    conn = connect()
    try:
        differ = _differ(conn, schema, manifest, source, renames)
    finally:
        close_quietly(conn)
    if differ:
        raise MigrateError(f"these tables do not match the export: {'; '.join(differ)}")
    return _checked(connect, schema, manifest, renames)


def _differ(conn: pg8000.native.Connection, schema: str, manifest: Mapping[str, Any],
            source: Path, renames: Mapping[str, str], *,
            in_transaction: bool = False) -> list[str]:  # fmt: skip
    """The tables whose rows differ from the export's, compared as JSON (renamed rows are
    written anew) in the exported columns (a later georeg's new ones hold defaults)."""
    from georeg.jobs.postgres import quoted_schema  # noqa: PLC0415

    s = quoted_schema(schema)
    if missing := sorted(set(manifest["tables"]) - set(_tables(conn, schema))):
        return [f"{name} (no such table here)" for name in missing]
    differ = []
    for name in manifest["tables"]:
        keys: set[str] = set()
        want = _bag(_read(source, name, renames), keys)
        got = _bag(_rows(conn, s, name, in_transaction=in_transaction, ordered=False), keys)
        if want != got:
            differ.append(f"{name} ({got[1]} rows here, {want[1]} exported)")
    return differ


def _checked(connect: Connect, schema: str, manifest: Mapping[str, Any],
             renames: Mapping[str, str]) -> dict[str, Any]:  # fmt: skip
    """Checks the audit log's hash chain; what was checked."""
    from georeg.audit import PostgresAuditLog  # noqa: PLC0415

    audit = PostgresAuditLog(connect, schema)
    try:
        chain = audit.verify()
    finally:
        audit.close()
    if not chain.intact:
        raise MigrateError(f"the audit log's chain is broken at {chain.broken_at}: "
                           f"{chain.reason}")  # fmt: skip
    return {
        "tables": len(manifest["tables"]),
        "rows": sum(t["rows"] for t in manifest["tables"].values()),
        "audit_entries": chain.entries,
        "roots": sorted(_renamed(manifest["roots"], renames)),
    }


def read_manifest(source: Path) -> dict[str, Any]:
    """The export's manifest, its format checked, and each table's file against it."""
    try:
        manifest: dict[str, Any] = json.loads((source / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MigrateError(f"{source} holds no georeg export ({MANIFEST}): {exc}") from None
    if manifest.get("format") != FORMAT:
        raise MigrateError(f"{source}: an export of format {manifest.get('format')}, not "
                           f"{FORMAT}: use the georeg version that made it")  # fmt: skip
    # names that reach SQL and file names: a folder on a share may have been changed
    if bad := [n for n in (*manifest["tables"], *manifest["sequences"])
               if not _SQL_NAME.fullmatch(n)]:  # fmt: skip
        raise MigrateError(f"{source}: not a table or sequence name: {bad[0]!r}")
    for name, table in manifest["tables"].items():
        if _digest(_read(source, name, {})) != (table["sha256"], table["rows"]):
            raise MigrateError(f"{source}: {name}'s rows are not what was exported (cut "
                               "short or changed on the way)")  # fmt: skip
    return manifest


def make_tables(connect: Connect, schema: str) -> None:
    """The tables of every store a site keeps, as this georeg makes them."""
    for path in STORES:
        module, _, name = path.partition(":")
        store_class = getattr(importlib.import_module(module), name)
        store = (store_class(connect, schema=schema) if name == "PostgresOrchestrator"
                 else store_class(connect, schema))  # fmt: skip
        if close := getattr(store, "close", None):
            close()


def parse_renames(given: Iterable[str]) -> dict[str, str]:
    """``old=new`` items as a mapping, each a root's name."""
    found: dict[str, str] = {}
    for item in given:
        old, sep, new = item.partition("=")
        if not (sep and ROOT_NAME.fullmatch(old) and ROOT_NAME.fullmatch(new)):
            raise MigrateError(f"a renamed root is old=new, two root names, got {item!r}")
        if old in found:
            raise MigrateError(f"root {old} renamed twice")
        found[old] = new
    return found


# ------------------------------------------------------------------ the rows


def _tables(conn: pg8000.native.Connection, schema: str) -> list[str]:
    rows = conn.run("SELECT table_name FROM information_schema.tables WHERE table_schema = "
                    ":s AND table_type = 'BASE TABLE' ORDER BY table_name", s=schema)  # fmt: skip
    return [r[0] for r in rows]


def _columns(conn: pg8000.native.Connection, schema: str, table: str) -> list[str]:
    sql = ("SELECT column_name FROM information_schema.columns WHERE table_schema = :s "
           "AND table_name = :t ORDER BY ordinal_position")  # fmt: skip
    rows = conn.run(sql, s=schema, t=table)
    return [r[0] for r in rows]


def _rows(conn: pg8000.native.Connection, s: str, table: str, *,
          in_transaction: bool = False, ordered: bool = True) -> Iterator[str]:  # fmt: skip
    """The table's rows as PostgreSQL writes them in JSON (each row's JSON text, in one
    order when ``ordered``), a batch at a time (a cursor: in a transaction, its own if
    none)."""
    cursor = "georeg_migrate_rows"  # one at a time
    if not in_transaction:
        conn.run("START TRANSACTION READ ONLY")
    try:
        order = " ORDER BY 1" if ordered else ""
        conn.run(f"DECLARE {cursor} NO SCROLL CURSOR FOR SELECT row_to_json(t)::text AS r "  # noqa: S608
                 f"FROM {s}.{_ident(table)} t{order}")  # fmt: skip
        while batch := conn.run(f"FETCH {BATCH} FROM {cursor}"):
            for (line,) in batch:
                yield line
        conn.run(f"CLOSE {cursor}")
    finally:
        if not in_transaction:
            conn.run("COMMIT")


def _read(source: Path, table: str, renames: Mapping[str, str]) -> Iterator[str]:
    """An exported table's rows, ``renames`` applied (but to the audit log's)."""
    path = source / f"{table}.jsonl.gz"
    if not path.is_file():
        raise MigrateError(f"{source} has no {path.name}")
    prose = _prose(table)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = line.rstrip("\n")
            yield row if not renames or prose is None else _rename_row(row, renames, prose)


def _bag(lines: Iterable[str], keys: set[str]) -> tuple[int, int]:
    """The rows as a bag (their order aside), streamed: the sum of each row's digest (its
    JSON, keys sorted, in ``keys`` only: an empty set is filled from the first row) and
    their count. Equal bags of rows, equal sums."""
    total, n = 0, 0
    for line in lines:
        row = json.loads(line)
        if not keys:
            keys.update(row)
        text = json.dumps({k: v for k, v in row.items() if k in keys}, sort_keys=True)
        total = (total + int.from_bytes(hashlib.sha256(text.encode()).digest())) % (1 << 256)
        n += 1
    return total, n


def _digest(lines: Iterable[str]) -> tuple[str, int]:
    digest, n = hashlib.sha256(), 0
    for line in lines:
        digest.update(line.encode() + b"\n")
        n += 1
    return digest.hexdigest(), n


def _load(conn: pg8000.native.Connection, s: str, table: str, columns: list[str],
          lines: Iterable[str]) -> None:  # fmt: skip
    """Inserts the rows, the columns the export holds (the others take their defaults)."""
    batch: list[str] = []
    sql = ""

    def flush() -> None:
        nonlocal sql
        if not batch:
            return
        if not sql:  # the exported columns, from the first row
            given = [c for c in columns if c in json.loads(batch[0])]
            cols = ", ".join(_ident(c) for c in given)
            t = f"{s}.{_ident(table)}"
            sql = f"INSERT INTO {t} ({cols}) SELECT {cols} FROM json_populate_recordset(NULL::{t}, :rows::json)"  # noqa: S608,E501 (names from the catalogue)
        conn.run(sql, rows="[" + ",".join(batch) + "]")
        batch.clear()

    for line in lines:
        batch.append(line)
        if len(batch) >= BATCH:
            flush()
    flush()


def _in_order(conn: pg8000.native.Connection, schema: str, tables: list[str]) -> list[str]:
    """``tables``, each after the tables its foreign keys name."""
    rows = conn.run(
        "SELECT c.conrelid::regclass::text, c.confrelid::regclass::text FROM pg_constraint c "
        "JOIN pg_namespace n ON n.oid = c.connamespace WHERE c.contype = 'f' AND n.nspname = :s",
        s=schema,
    )
    needs: dict[str, set[str]] = {t: set() for t in tables}
    for child_name, parent_name in rows:
        child, parent = child_name.rpartition(".")[2], parent_name.rpartition(".")[2]
        if child in needs and parent in needs and child != parent:
            needs[child].add(parent)
    ordered: list[str] = []
    while needs:
        ready = sorted(t for t, deps in needs.items() if deps <= set(ordered))
        if not ready:
            raise MigrateError(f"the tables' foreign keys go round: {sorted(needs)}")
        ordered += ready
        for t in ready:
            del needs[t]
    return ordered


def _ident(name: str) -> str:
    """A table's or a column's name, as SQL takes it (the names are the stores' own)."""
    return '"' + name.replace('"', '""') + '"'


# ------------------------------------------------------------------ the roots


def _stored(text: str) -> tuple[str, str] | None:
    """``text``'s root and path when it is a stored path; None otherwise. Text such as
    "inputs: the first day" (a space after the colon) is prose, not a path."""
    try:
        root, rel = split(text)
    except StorageError:
        return None
    return None if rel[:1].isspace() or _DATA_URI.match(text) else (root, rel)


def _whole_root(value: object) -> bool:
    return isinstance(value, str) and value[-1:] == ":" and bool(ROOT_NAME.fullmatch(value[:-1]))


def _prose(table: str) -> frozenset[str] | None:
    """The table's columns of words, not paths; None for a table copied as it is."""
    return None if table.startswith(_AS_THEY_ARE) else _PROSE.get(table, frozenset())


def _roots(table: str, line: str) -> set[str]:
    """The storage roots the stored paths in a row of ``table`` name."""
    found: set[str] = set()

    def note(root: str, rel: str) -> str:
        found.add(root)
        return f"{root}:{rel}"

    if (prose := _prose(table)) is not None:
        for k, v in json.loads(line).items():
            if k not in prose:
                _map_paths(v, note)
    return found


def _check_renames(renames: Mapping[str, str], used: Iterable[str]) -> dict[str, str]:
    if unknown := sorted(set(renames) - set(used)):
        raise MigrateError(f"no stored path names root {', '.join(unknown)} (the export "
                           f"names {', '.join(sorted(used)) or 'none'})")  # fmt: skip
    if len(set(renames.values())) < len(renames):
        raise MigrateError("two roots renamed to one would merge two roots")
    if clash := sorted(set(renames.values()) & (set(used) - set(renames))):
        raise MigrateError(f"root {', '.join(clash)} is named already: renaming onto it "
                           "would merge two roots")  # fmt: skip
    return dict(renames)


def _renamed(roots: Iterable[str], renames: Mapping[str, str]) -> set[str]:
    return {renames.get(r, r) for r in roots}


def _rename_row(line: str, renames: Mapping[str, str],
                prose: frozenset[str] = frozenset()) -> str:  # fmt: skip
    """The row (PostgreSQL's JSON) with each stored path on a renamed root renamed, in
    its values and in the JSON text its text values hold (not in its ``prose`` columns)."""
    if not any(f"{old}:" in line for old in renames):  # nothing to rename (JSON keeps it)
        return line
    row = json.loads(line)

    def rename(root: str, rel: str) -> str:
        return f"{renames.get(root, root)}:{rel}"

    new = {k: v if k in prose else _map_paths(v, rename) for k, v in row.items()}
    return line if new == row else json.dumps(new, ensure_ascii=False, separators=(",", ":"))


def _map_paths(value: Any, fn: Callable[[str, str], str]) -> Any:
    """``value`` with ``fn(root, relative)`` in place of each stored path, in JSON values
    and in the JSON text a text value holds (not under keys of words, _PROSE_KEYS)."""
    if isinstance(value, dict):
        return {k: v if k in _PROSE_KEYS
                else fn(v[:-1], "") if k in _ROOT_KEYS and _whole_root(v)
                else _map_paths(v, fn) for k, v in value.items()}  # fmt: skip
    if isinstance(value, list):
        return [_map_paths(v, fn) for v in value]
    if not isinstance(value, str):
        return value
    if found := _stored(value):
        return fn(*found)
    if (inner := _json_in(value)) is None:
        return value
    changed = _map_paths(inner, fn)
    return value if changed == inner else json.dumps(changed, ensure_ascii=False)


def _json_in(text: str) -> Any:
    """The JSON object or array ``text`` holds; None when it holds none."""
    if text[:1] not in "{[":
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


__all__ = ["MigrateError", "export", "import_", "make_tables", "parse_renames",
           "read_manifest", "verify"]  # fmt: skip
