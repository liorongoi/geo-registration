# Running the Phase 5 gate

The Phase 5 gate (plan, row 12) is measured on the site's own hardware: GPUs, several
machines, standby coordinators, OpenShift. Each step below is a command that prints a
JSON report and exits 0 when the step passes. All of them talk to the coordinator's API.
The `--url` addresses are each coordinator's own (`http://127.0.0.1:8000` on its machine),
not the proxy's: sign-in is not supported by the gate scripts.

Make the missions first, on the share every coordinator and worker sees under the root
names `inputs`, `refs`, `height` and `outputs`:

```sh
georeg gate make /share/gate-small --images 2 --side 1000   # for the order gate
georeg gate make /share/gate                                # 50 images, 4000 px
```

## 1. Ten jobs, job-first order (FR-JOB-003)

Each job takes its images from a source folder on the share that you name. Give a mission
JSON for the rest (orthophoto, output, target), then one `--source` per job, in the order
to submit them:

```sh
georeg gate order site-mission.json --url http://coord1:8000 \
  --source inputs:area-01 --source inputs:area-02 ... --source inputs:area-10
```

Every image in each folder goes into its job (the folder browser's raw and image files).
Without `--source`, the mission is submitted `--jobs` times (10 by default), as with a
folder `gate make` wrote. The step passes when every job ends done, and no job starts or
ends more than one poll before a job submitted earlier.
`most_running` shows how many jobs ran at once.

## 2. Many machines give one machine's result (plan, row 3)

Run the same mission once with one worker machine, and once with all of them (stop the
other machines' `georeg-worker` services, or scale the pools to one pod, for the first):

```sh
georeg gate run /share/gate --url http://coord1:8000 --report one.json
georeg gate run /share/gate --url http://coord1:8000 --report many.json
georeg gate compare /share/gate/outputs/gate/<job id in one.json> \
                    /share/gate/outputs/gate/<job id in many.json>
```

The step passes when every image's corrected RPC agrees between the runs to within
0.05 px, everywhere on the image.

## 3. Scaling

Run the mission with 1, 2, 4 ... workers (each `gate run` records the most workers on
line, from `/admin/nodes` before and after the run), then:

```sh
georeg gate scale one.json two.json four.json
```

It prints images per hour, the speed-up and the efficiency against the smallest run.
Every run must have passed, and all runs must use the same kinds of worker (GPU only, or
CPU only, or both). Paste the table into the Phase 5 gate review. No number is set to pass
or fail.

## 4. Failover drill (NFR-OPS-002, 003; ADR 0013)

With two coordinators or more, stop the leading one a minute into a mission:

```sh
georeg gate failover /share/gate --url http://coord1:8000 --url http://coord2:8000 \
  --after 60 --stop "ssh coord1 sudo systemctl stop georeg-coordinator"
```

On OpenShift, stop it with `--stop "oc delete pod -n georeg <leader pod>"`, and use each
pod's address through `oc port-forward`.

The step passes when:
- the stop command works and runs while the mission is still running (pick `--after`
  shorter than the mission);
- a standby takes over;
- the mission ends done and passes the usual checks;
- no job the site knew before the stop is lost.

`takeover_s` is how long the site had no leader, for the review: there is no time limit,
only that a standby leads before the mission ends. It counts from just before the stop
command, so the command's own time is in it. ADR 0013 expects about 11 s.

## What only the site's hardware proves

These stay open until they run on Lior's hardware (plan, "What only your hardware can
prove"):
- on OpenShift Local: Helm install, upgrade and rollback, `helm test`, KEDA scaling to
  and from zero, CloudNativePG failover, the NGINX ingress, and a Windows VM as an
  external worker;
- mirroring the air-gapped bundle (ADR 0019);
- the Windows coordinator failover drill;
- storage throughput with all 20 VMs reading the share;
- scaling across several GPUs and machines.

The steps above are the measurements; the gate review records their reports.
