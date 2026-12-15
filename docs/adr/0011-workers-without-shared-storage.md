# 11. Workers without shared storage fetch their files from the coordinator

Date: 2026-12-15 · Status: proposed

## Context

The Phase 5 plan (row 4) asks that a worker which cannot see a storage root fetch the
inputs it needs from the coordinator and send its outputs back, through a per-node cache
with a size limit and least-recently-used eviction (SRS NFR-EFF-007, NFR-EFF-008). Sites are
air-gapped with no object storage (Lior, 14 Dec): the coordinator's own storage roots are
the only place files live. Workers already reach the coordinator over gRPC with a worker
token (Phase 5 PR 1).

## Decision

- **Transport.** The worker gRPC service gains file calls: `Stat`, `List`, `Siblings`,
  `Remove`, a streamed `Read` (1 MiB chunks) and a streamed `Write` (written whole through a
  temporary file and renamed). Every call carries a lease of a task the machine holds now.
- **What a job may touch.** A worker writes, removes and lists only inside its job's
  folder, `<mission output>/<job id>/`, and reads there or the mission's inputs: the files
  the mission names, the files in their folders, and under a VRT's folder at any depth.
  Another job's outputs are refused. Stored paths are checked as everywhere (none leaves
  its root), and where a link leads too, as the MCP reads are. A coordinator started
  without `--root` serves no files.
- **Inputs** are fetched whole into the machine's cache (`georeg worker --cache FOLDER
  --cache-gb N`) on first use and kept while the coordinator's file has the same size and
  modification time; each use checks that with one `Stat`. Past the limit, the least
  recently used files go first, never one a running task uses. The index is a SQLite file
  in the cache folder; on start, files it does not vouch for are removed.
- **Companions.** A shared folder shows a file's neighbours, and the readers look for them
  (`.RPB`, `_RPC.TXT`, `_rpc_org.txt`, `*_MET.TXT`, a licence file). So a file comes with
  every file in its folder named after it of 64 MiB at most (a larger one is another
  image), then up to 64 others of 1 MiB at most; a VRT comes with the files it names
  relative to itself. A companion that cannot be fetched is logged and left out.
- **The job's folder.** Each task runs in a folder of its own that stands for the job's
  folder. Before the handler runs, the files of the job it reads are fetched into it (the
  handler names them: its own work folder, or every image's in a joint mission; its output
  folder; the QA JSON of its image's other areas). After it succeeds, the files it wrote or
  changed are uploaded and those it removed are removed at the coordinator. A failed task
  sends nothing back, as a failed task's files on the share would be retried over. Tasks on
  one machine never see each other's half-written files. A file other machines must see at
  once is sent at once: an area's QA JSON, before the export checks whether it is the
  image's last area out (each of two exports at once sends its own first, so one of them
  sees both).
- **Times.** A fetched file keeps the coordinator's modification time, so what is keyed by
  a file's time (the joint block's cache) agrees on every machine.

## Consequences

- The gate tests run a split mission on three machines and a joint mission on two, with no
  shared root, through the gRPC service: the results equal one machine's on the share.
- A large orthophoto is copied whole to each machine once and then served from its cache.
  `--cache-gb` has no default: the size suits the machine's disk and the site's data, and
  is Lior's to give for the site.
- `jobs.remote_fetch` times a 64 MB fetch and 100 cached uses over gRPC.
- A worker process owns its cache folder; two processes must not share one.
