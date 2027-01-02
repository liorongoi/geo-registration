# Moving a site to another setup

A site can move between setups (the Windows MSI, the Linux containers, OpenShift) without
losing anything it keeps: the queue and its history, the audit log, the settings, the GCP
and AOI libraries, the watch folders, the workflows, the tokens and the saved map-service connections.
All of it is in the site's PostgreSQL schema, and every stored path is `root:relative`, so
the move is four steps: drain, export, import, verify (SRS NFR-OPS-011).

The images, the outputs and the share are not copied: they stay where they are. The new
setup names its storage roots (each machine's own folders) as before, or you rename them
on import.

## 1. Drain

The export refuses while any task is leased, so first let the workers finish:

- **Windows worker**: `georeg drain` (see the Windows operations guide). The service
  finishes its tasks and stops.
- **Linux container or OpenShift worker**: stop its service or scale it to zero. A worker
  finishes its running tasks on SIGINT or SIGTERM before it exits (up to the stop timeout).

Then stop the coordinator, so that nobody submits a job during the export.

## 2. Export

From any machine that reaches the old database:

```sh
georeg migrate export --dsn georeg@old-db:5432/georeg --password-file db.txt \
  --to /share/migration/2026-12-15 --secret-key-file /path/to/connections.key
```

- `--to` must be a new folder. Each table goes into it as `<table>.jsonl.gz`, read in one
  read-only snapshot, with `manifest.json` holding each table's row count and SHA-256.
  The folder is made readable by its owner only, and an export that stops part way is
  removed, so the same command can run again.
- `--secret-key-file` is the old coordinator's map-service key. The saved connections'
  passwords are encrypted with it, so it is copied beside the tables as `connections.key`.
  Keep the folder as you keep that key: it holds the site's tokens and its audit log.

## 3. Install the new setup and import

Install the new setup as usual (the decision guide), but do not start its coordinator.
Then, against the new database:

```sh
georeg migrate import --dsn georeg@new-db:5432/georeg --password-file db.txt \
  --from /share/migration/2026-12-15 --rename-root data=share
```

- The import makes the tables, refuses a schema that already holds jobs or an audit log
  (`--replace` empties it first), loads every table in one transaction, sets the
  sequences, so new job numbers follow the old ones, and compares every table with the
  export before it commits. On any error nothing is kept. A later georeg takes an
  export: columns it added hold their defaults.
- `--rename-root OLD=NEW` (repeatable) renames a storage root in every stored path, for a
  new setup whose roots are named otherwise. It refuses a root no stored path uses, and a
  rename that would merge two roots. The audit log is copied as it is: its hash chain
  covers the entries' text, and the entries say what happened then. Words are not
  renamed either: questions and answers, image messages, and JSON values under keys
  such as `message`, `reason` or `note`, nor `data:` URIs.
- Copy `connections.key` from the export to the new coordinator's `--secret-key-file`
  before it starts. The import's output reminds you.

## 4. Verify

The import verifies before it returns. To check again later, for example after starting
the new coordinator:

```sh
georeg migrate verify --dsn georeg@new-db:5432/georeg --password-file db.txt \
  --from /share/migration/2026-12-15 --rename-root data=share
```

Each table must read back as the manifest says (with the renames applied), and the audit
log's hash chain must be whole. Each step prints JSON and exits 0 when done, 2 when it
stopped (it says why).

Start the new coordinator and its workers. Keep the old setup stopped, not removed, until
the site has run on the new one for a while.

## The drill

The Phase 6 gate asks for the migration both ways. On a test site with some history (a
few jobs, a watch folder, an AOI or two, a saved connection):

1. Windows to Linux: drain, export, install the Linux containers, import with a root
   rename, verify. Open a finished job in the web app, and run a new one.
2. Linux back to Windows: the same, renaming the root back.
3. After each move, record in the gate review: the row counts the import printed, the
   verify result, and `georeg audit-verify` on the new coordinator.
