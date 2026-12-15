# 17. Metrics, logs and dashboards, all on the site

Date: 2026-12-15 · Status: accepted

## Context

The Phase 5 plan (row 13, Lior, 14 Dec) asks for Prometheus metrics from the coordinator
and every worker (queue depth, wait time, tiles per second per matcher, GPU, RAM, disk);
Grafana Loki for central logs, as one binary storing on disk, with no S3 and no MinIO;
Grafana Alloy on Linux and Windows hosts (the Windows Event Log too); JSON log lines with
job and image IDs; Grafana dashboards and alert rules shipped as files; on OpenShift, the
cluster's own monitoring scrapes the metrics (SRS NFR-REL-002, NFR-EFF-009, NFR-OPS-005,
006). The autoscaler (row 10) scales workers on the queue depth, so this comes first.

## Decision

- **Metrics from the coordinator only.** Workers already report their machine's health
  and speed to the coordinator with every heartbeat (row 2), and many sit behind NAT or a
  firewall that Prometheus cannot cross. So `georeg serve --metrics-port 9464` serves one
  `/metrics` for the whole fleet, read at scrape time from the queue and the machines'
  latest reports:
  - `georeg_jobs{state}` (jobs not yet ended: queued, running, paused),
    `georeg_tasks{state,resource}` (ready and leased tasks of running jobs: the queue
    depth; all four series always present, so the autoscaler never loses one),
    `georeg_queue_wait_seconds` (the oldest queued job's wait, by the orchestrator's own
    clock);
  - per machine: `georeg_node_up`, GPU memory, RAM, the workers' RAM budget, free disk by
    storage root, workers busy and idle, and `georeg_task_seconds{kind}` (a matcher's
    tile batches per second are its inverse).
- **A port of its own, no library.** Prometheus scrapes without a session, so the metrics
  are not on the signed-in API: they answer this machine and the `--metrics-allow`
  networks only (the same check as `--trusted-proxy`, `local_or_in`), and show counts and machine names, never a job's files or a user. The
  text format is written by hand (60 lines) rather than adding a dependency. The counts
  are one read: `queue_stats()` on every orchestrator, three small GROUP BY queries on PostgreSQL
  that read only the tasks in play (`jobs.pg_queue_stats`: about 2 ms a scrape for 8,400
  tasks).
- **JSON log lines.** `georeg --log-format json` (or `GEOREG_LOG_FORMAT=json`): one object
  a line with time, level, logger, message and, while a worker runs a task, its job, image
  and task kind (a context variable the worker sets, so every module's lines carry them).
  The web server's lines go through the same handler. The Windows services and the Helm
  chart's pods turn it on; the plain-text default is unchanged elsewhere.
- **Files in `deploy/observability`**: Prometheus' scrape config and alert rules (machine
  silent, queue waiting an hour, GPU work with no GPU worker, disk low); Loki as one
  binary with chunks and index on local disk, 31 days kept, usage reports off; Alloy for
  Linux (the services' journal) and Windows (the services' log files and the Event Log),
  making the level and task labels and the job a structured field; Grafana's data sources
  and an overview dashboard (the queue, the wait, workers, speed, GPU, RAM, disk, and the
  warnings and errors from Loki).
- **On OpenShift** the chart adds the metrics port, a ServiceMonitor for the cluster's
  user-workload monitoring, and a network policy letting only the monitoring namespace
  reach it.
- **Tests**: the metrics text and who may scrape; the counts in the orchestrator contract
  suite (memory, PostgreSQL, remote); JSON lines and their task fields; every dashboard
  and alert query asks only for a metric georeg exports; the dashboard reads the
  provisioned data sources; no file names a host outside the site or any object storage;
  `promtool` accepts the rules and the scrape config.

## Consequences

- A site runs Prometheus, Loki, Alloy and Grafana itself (their images go in the
  air-gapped bundle, row 11). The chart does not install them: OpenShift has its own
  monitoring, and a site may prefer the cluster's logging to Loki.
- `print` messages (start-up lines, warnings to the console) stay plain text; Alloy keeps
  them as they are.
- The dashboard has not been loaded in a running Grafana here (no Grafana image can be
  fetched in this environment); its queries are checked against the metrics georeg
  exports.

## Questions for Lior, settled

- The alert thresholds (a machine silent 10 minutes, a job queued an hour, 20 GB of disk)
  are first guesses.

Settled (Lior, 15 Dec, "keep all"): the alert thresholds stay as they are (no metrics 5 minutes, a machine silent 10 minutes, a job queued an hour, under 20 GB free).
