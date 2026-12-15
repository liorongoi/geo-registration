# The pilot at one site

The plan's Phase 6 ends with a pilot at one site and a release candidate. This runbook is
for the site's team, which runs every step on its own hardware, inside its own network.
Each step prints a report. None has a pass mark or a time limit: the team reads the
reports and decides. The results go into the Phase 6 gate review, with the team's sign-off.

## 0. Before the pilot

- The release candidate's air-gapped bundle and build kit, checked with
  `sha256sum -c SHA256SUMS` when they arrive (deploy/airgap/README.md).
- The [decision guide](decision-guide.md) answered for the site: where the coordinator
  runs and which machines are workers.
- A test plan of the site's own: which images, which missions, which users take part.

## 1. Install from the decision guide alone

The plan's gate: a first-time administrator sets up each of the three packages from the
decision guide alone. For each package the site uses (the Windows MSI, the Linux
containers, the OpenShift chart):

1. Someone who has not installed georeg before follows the decision guide and the install
   guide it points to.
2. Note every place they had to ask a question or guess. Each is a gap in the guide.
3. Break each install check once on purpose, and see that it names the cause:
   - a wrong coordinator address on a worker;
   - a worker on a GPU machine without its NVIDIA driver (or with the driver stopped);
   - a share the worker cannot reach (a wrong path, or the share offline).

   `georeg check --json ...` gives each finding as JSON for the record.

## 2. Accuracy on the site's own images (3 m CE90)

The development benchmark uses public imagery. The plan's accuracy gate is measured on
the site's own images, inside the site's network:

1. Pick images from each sensor the site uses, with surveyed points (GNSS) on the ground
   in each image.
2. Write each image's points into the mission's GCP file with `use` set to `check`, and
   `source` set to `gnss` with the survey's `accuracy_m`. Check points are held out of
   the fit; they only measure the result. Give at least 3 per image, so the grade takes
   their CE90 (more points give a steadier figure).
3. Submit the missions as the operators will, with the site's orthophoto and heights.
4. Each image's JSON report gives the check points' CE90 as `gcps.check_ce90_m`, beside the grade
   and the independent check (`verifier`). Collect every image's figure, per sensor.

The check points' CE90 is the measure for the gate. The independent check against the
orthophoto is not, because the orthophoto has its own error.

## 3. Soak, load, failover and restore

Run these as [phase6-gate.md](phase6-gate.md) and the install guide describe:

- a soak on the site's fleet, for as long as the team chooses (over a night or a weekend);
- a load test, once while the site is idle and once during the soak;
- the failover drills: a coordinator stopped during a job, and the database's primary
  stopped during a job (the install guide's section for the setup);
- a restore drill from the newest backup into a scratch database, with the time it took
  (the site's RTO).

## 4. Migration drills, both ways

The plan's gate names two moves: a Windows coordinator to a Linux coordinator, and plain
containers to OpenShift Local. Run each with [migration.md](migration.md): drain, export,
import, verify. `georeg migrate verify` reports any table that differs, and the audit
chain's check. Then open a finished job on the new setup and run one new job.

## 5. Speed

On the benchmark machine, with the release candidate:

```sh
uv run georeg-bench check
```

It reports each benchmark against the machine's best. The gate is within 10% of the
baseline ([performance.md](performance.md)).

## 6. Security

- The independent pen test, by the tester the site chooses, with
  [security/pen-test.md](security/pen-test.md) as the brief. It covers the Windows hosts
  and, where the site runs it, the OpenShift deployment.
- The gate: no open high or critical findings. Each finding is fixed, or the site accepts
  it in writing.

## 7. Sign-off

The record for the gate review:

| Item | Where it comes from |
|---|---|
| Installs from the decision guide, and the gaps found | step 1 |
| Install checks: wrong address, missing GPU driver, unreachable share | step 1 |
| CE90 at the check points, per sensor | step 2 |
| Soak and load reports | step 3 |
| Failover and restore drills, and the RTO | step 3 |
| Migration drills, both ways | step 4 |
| `georeg-bench check` | step 5 |
| Pen test findings and their status | step 6 |
| The site's sign-off | the site's team |
