# Running the Phase 6 gate

Phase 6 (plan, "Hardening and release") is measured on the site's own hardware. Each step
below prints a JSON report. These steps only report: they have no pass mark and no time
limit, and you decide how long each runs. The numbers go into the Phase 6 gate review.

The scripts talk to the coordinator's API, as the Phase 5 gate does. Use each
coordinator's own address (`http://127.0.0.1:8000` on its machine), not the proxy's,
because the scripts do not sign in.

Each job's images come from a folder on the share, given per job as `root:folder`. The
mission's JSON gives everything else: its orthophoto, heights, output and so on. A mission
that `georeg gate make` wrote works, and so does one of the site's own.

## 1. Soak test (plan: load and soak tests)

Keep jobs coming for as long as you like, for example over a night or a weekend:

```sh
georeg soak mission.json --source inputs:site-a --source inputs:site-b --source inputs:site-c \
  --concurrent 2 --delete-done --output /share/outputs/soak \
  --pid "$(systemctl show -p MainPID --value georeg-coordinator)" \
  --report soak.json --samples soak-samples.jsonl
```

- **Jobs.** There is one job per `--source`, in the order given, round after round, with
  `--concurrent` jobs in flight at once. Add `--rounds N` to stop after N rounds.
  Otherwise it runs until Ctrl-C. A first Ctrl-C submits nothing new and waits for the jobs
  in flight to end. A second one stops at the next poll and still writes the report.
- **Disk.** `--delete-done` deletes each job whose images all ended done. `--output` gives
  the mission's output folder as the machine running the soak sees it, so that each
  deleted job's folder is removed too and the share does not fill up. A job with a failed
  image is kept, with its outputs, so you can look at it.
- **Refusals.** A mission the coordinator refuses (an unreadable image, say) is counted in
  `refused` with its reason, and the soak goes on.
- **Samples.** Every `--sample` seconds (60 by default), it records how fast `/health` and
  the job list answer, the jobs by state, and each worker machine's free RAM and GPU
  memory (`/admin/nodes`). `--samples` writes each sample to a file as it is taken, so you
  can watch a long run.
- **Coordinator memory.** With `--pid` on a Linux coordinator, it also records that
  process's memory. Give the Python process's PID, not a wrapper's. On Windows, read the
  coordinator's memory from the Grafana dashboard (windows_exporter) instead.

The report has the totals and the trends:

| Field | What to look for |
|---|---|
| `jobs`, `images_failed` | Every job done. A failed image's reason is in its job, which is kept. |
| `images_per_hour` | The site's sustained throughput: images that ended done, per hour. |
| `seconds_per_image` | Its first and last quarter. A later quarter much slower than the first means something builds up. |
| `api.jobs_ms`, `api.health_ms` | Percentiles, and the first and last quarter. The job list slowing over a run means the queue's history weighs on it. |
| `free_ram_mb_per_hour` | Per machine. A steady fall, run after run, is a leak. The value is None for runs under a minute or with fewer than three samples. |
| `coordinator_rss_mb.per_hour` | The same, for the coordinator. |
| `unreachable_polls` | Polls the coordinator did not answer. |

`--report` writes the whole report to a file and prints its totals as a Markdown table for
the gate review.

The plan names three soaks:
- **The mixed fleet:** a Windows coordinator, the CPU VMs, and the GPU node when there is
  one.
- **A CPU-only soak on OpenShift Local.** Use `oc port-forward` to reach a coordinator pod.
- **A soak on a real cluster with GPUs**, once one exists.

## 2. Load test (plan: load and soak tests)

Many callers read the API at once, as many browsers on the review screens would:

```sh
georeg load --clients 32 --seconds 600
```

The callers read, in turn, the calls the web app makes most: `/health`, the job list, the
newest job, the storage roots, the AOI library and the questions. Use `--path` to choose
others. The run stops after `--requests` calls or `--seconds`, or at Ctrl-C. The report
gives each call's latency (p50, p95, p99, largest), calls per second, and the errors by
kind.

Run it once while the site is idle, and once during a soak to see how answers hold up
while jobs run.

## 3. Migration drills (plan: setup migration tool)

Move a test site from Windows to the Linux containers and back, as
[migration.md](migration.md) describes under "The drill". Each import prints its row
counts and verification as JSON; keep both, with `georeg audit-verify` from the new
coordinator, for the gate review.

## 4. Pen test (plan: pen test)

The independent pen test runs at the site, on the pilot install. Give the tester
[security/pen-test.md](security/pen-test.md) (scope and rules) and
[security/threat-model.md](security/threat-model.md). The gate needs no open high or
critical finding: list each finding, its severity and its state in the gate review.
