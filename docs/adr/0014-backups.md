# 14. Backups: base backups and an archived WAL on the share

Date: 2026-12-15 · Status: accepted

## Context

The Phase 5 plan (row 7) asks for backups that lose at most 15 minutes and restore within
an hour (SRS NFR-OPS-004): continuous WAL archiving plus scheduled base backups of the
database, configuration, AOI library and audit log; `georeg backup` and `georeg restore`
with a restore check. Sites are air-gapped with no object storage (Lior, 14 Dec), and the
plan's default for the place is a folder on the share named at install, kept 14 days
(question 4).

Everything a site keeps is in PostgreSQL: the queue, settings, GCP and AOI libraries,
tokens and the audit log. Beside it a coordinator has a few files: the secret key that
seals saved connections, the AD settings and the local administrator's password hash.

## Decision

- **PostgreSQL's own backups**, so one restore brings back every table at one moment:
  - `georeg backup configure --dsn ... --to FOLDER` sets the server (`ALTER SYSTEM`) to
    archive each WAL segment through `georeg backup wal %p %f --to FOLDER`, and to switch
    segments at least every 5 minutes when quiet (`archive_timeout = 300`). PostgreSQL is
    restarted once after.
  - `georeg backup wal` writes the segment gzipped, synced, renamed into place and its folder synced, so
    PostgreSQL recycles nothing that is not safely kept. The same segment sent again is
    accepted. A different file under a kept name is refused (two servers archiving into one
    folder).
  - `georeg backup base --dsn ... --to FOLDER [--file PATH] [--keep-days 14]` takes a base
    backup with `pg_basebackup` (tar, gzipped, its own WAL streamed in), copies the named
    files beside it, and writes `done.json` last. With `--keep-days` it then removes base
    backups older than that (the newest always stays) and the WAL no kept base backup
    needs. A nightly systemd timer runs it on Linux (`deploy/linux/systemd/`); on Windows a
    scheduled task runs the same command.
- **RPO.** A change is in the archive within 5 minutes of its commit, or sooner once a
  segment fills: well under 15 minutes.
- **Restore.** `georeg restore --from FOLDER --data NEWFOLDER [--at TIME]` unpacks the
  newest base backup taken before `TIME` into a new data folder and sets PostgreSQL to
  replay the archived WAL up to `TIME` (default: all of it), then to promote. Starting
  PostgreSQL there does the rest. `TIME` must be within the archive: PostgreSQL refuses a
  target past its end. A base backup counts from the moment it ended (it is consistent
  only then). The kept files are put in `georeg-files` inside the folder, to be copied
  back. The restored server does not archive (`archive_mode = off`) until someone runs
  `georeg backup configure` on it, so a test restore never adds its timeline to the
  production archive. Where the backup has no `postgresql.conf` or `pg_hba.conf` (Debian
  keeps them in `/etc`), minimal ones are written: this machine only, with passwords.
- **Tablespaces are refused** when a base backup is taken: the backups hold the data
  folder only, and a site keeps the database there.
- **The restore check** (`georeg backup check --from FOLDER --dsn USER@...`, run after each
  nightly backup) restores the newest backup into a scratch folder and starts it on a
  private port. The port listens on this machine only and takes the backup's own users and
  passwords, never trust; it reads as the queue's owner, not the replication user. The
  check waits for the replay and reads every table of the
  queue's schema back. It prints how long each step took: that is the RTO measured on the
  site's own data. The drill test (`tests/contract/test_backup.py`) does this against a
  PostgreSQL of its own. A job submitted after the base backup comes back from the archived
  WAL.

## Questions for Lior, settled

- **The secret key with the backups?** Kept beside them (`--file`), a restore brings
  back working saved connections, but whoever can read the backup folder can then unseal
  the connections in it. Kept apart (the default in the templates), the key is backed up
  by the site's own means and a restore needs both. The templates leave it out until you
  choose.
- **The backup folder's place and the 14 days** are the plan's defaults (question 4).

Settled (Lior, 15 Dec, "keep all"): the key stays apart from the backups, backed up by the site's own means; the backups go to the folder on the share and are kept 14 days.

## Consequences

- `georeg backup configure` runs on the database's own machine: the archive command
  names georeg and the folder as that machine sees them, and the account PostgreSQL runs
  as must be able to run georeg and write to the folder.
- A base backup's user needs the REPLICATION right, and `pg_hba.conf` a replication line
  for the host it runs on.
- On OpenShift the database operator's own backups to a volume take this role (PR 10).
