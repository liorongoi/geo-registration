# 18. OpenShift: workers scaled on the queue, and Windows workers through NGINX

Date: 2026-12-15 · Status: accepted (Kueue optional, Lior, 15 Dec)

## Context

The Phase 5 plan (row 10) asks for an OpenShift layer (SRS NFR-OPS-010) with three parts.
Jobs are admitted by Kueue in strict submission order. Worker pods scale on a Prometheus
queue-depth metric through the Custom Metrics Autoscaler (Red Hat's build of KEDA), down
to zero. Windows VMs join through the same NGINX as external workers.

What exists already: the orchestrator admits jobs in strict submission order, and the
contract suite tests that on every store. The coordinators publish
`georeg_tasks{state,resource}` (ADR 0017). Worker pods are StatefulSets, because a pod's
name is its machine name and its worker token is issued for that name (ADR 0016).

Kueue's own documentation (`site/content/en/docs/tasks/run/statefulset.md` in
kubernetes-sigs/kueue) says that scaling a StatefulSet it manages is not supported. Only
its Deployment integration admits pods one by one as they scale. Deployment pods have
random names, so a pod could no longer hold a token of its own.

## Decision

- **KEDA scales each worker pool on its own queue.** With `autoscaling.enabled`, the chart
  makes one `ScaledObject` for each worker StatefulSet.
  - The trigger is Prometheus: `sum(max by (state, resource) (georeg_tasks{namespace,
    job, resource=~...}))`, the ready and leased tasks of running jobs that the pool will
    run. The GPU pool counts `gpu` and `gpu-preferred`. The CPU pool counts `cpu`, and
    `gpu-preferred` too when the chart has no GPU pool, since those tasks then go to CPU
    workers. Every coordinator reports the same counts from the one database, so the
    query takes the highest report of each series and then adds them.
  - `tasksPerPod` tasks go to each pod. Pools go down to `minReplicas` (0 by default)
    `cooldownSeconds` after their queue is empty, and come back on the first task
    (activation above 0).
  - The StatefulSet then carries no `replicas`, so an upgrade does not undo KEDA's choice.
- **OpenShift's monitoring is read the way Red Hat documents.** KEDA reads the Thanos
  Querier's tenancy port (9092), scoped to the release's namespace. With `authentication:
  openshift`, the chart makes these objects:
  - a service account (its token not mounted in any pod);
  - its token Secret;
  - a Role that may read pods and pod metrics in this namespace only;
  - the `TriggerAuthentication` with the bearer token and CA.

  `none`, or the name of a site's own `TriggerAuthentication` with its `authModes`
  (bearer, basic or tls), replaces them.
- **The chart refuses scaling it cannot do.** Autoscaling fails at install, with a
  message that names what is missing, in these cases:
  - the metrics are off;
  - there is no ServiceMonitor, or the cluster lacks the Prometheus operator's API, which
    gives the query its `job` label;
  - the cluster lacks KEDA's API.

  The pools are not left at zero with nobody told.
- **Tokens for every pod scaling can reach.** NOTES lists the pod names up to
  `maxReplicas`, since a pod without a token cannot join (ADR 0016).
- **Windows workers through NGINX.** The MSI's worker role takes `COORDINATOR` (the
  site's `https://` address, several separated by `;` for standbys), `WORKERTOKENFILE`
  (the token an administrator issued for the machine), and optionally `CAFILE`.
  - Set-up copies the token and the CA into the closed secrets folder. The token is
    rewritten as plain UTF-8 whatever Notepad or PowerShell saved, and the CA must be PEM.
    `none` clears a choice the last install made (`CAFILE=none` goes back to Windows'
    trust store). The service runs
    `georeg worker --coordinator ... --token-file ...` with no database login.
  - Without `ROOTS`, the worker keeps a cache of `CACHEGB` GB in the data folder
    (ADR 0011).
  - This is how a Windows VM joins an OpenShift site, whose NGINX or Route serves the
    workers' gRPC (ADR 0016). `DSN` stays for sites where the coordinator's database is
    reachable.
- **Job order stays in georeg; Kueue is optional** (Lior, 15 Dec). Where the cluster
  already runs Kueue, `kueue.enabled` with `kueue.queueName` labels the worker
  StatefulSets for that LocalQueue, so Kueue admits each pool within the cluster's quota.
  Kueue cannot scale a StatefulSet it admits, so the chart refuses Kueue with
  autoscaling. Elsewhere georeg's own scheduler admits the jobs, as before.

## Consequences

- Scaling down removes the highest-numbered pod. A pod in the middle of a tile batch hands
  its lease back when stopped (the pod has 120 s to stop), and another worker runs the
  task again. This costs at most one batch's time, never a result.
- Turning scaling on for pools that are already running drops each StatefulSet's
  `replicas`, which Kubernetes then resets to 1 until KEDA acts (one polling interval).
  The pods stopped hand their tasks back, as above.
- A pool at zero waits up to one polling interval (30 s) plus a pod's start for its first
  task.
- The trigger checks the Thanos Querier's certificate against OpenShift's service CA
  (`service-ca.crt` in the token Secret). Red Hat's example names `ca.crt`, the API
  server's CA, which does not sign that certificate.
- The query, the tenancy port and the Role follow Red Hat's documentation but have not
  run on a cluster here. Scaling on OpenShift Local is one of the gate items that only
  Lior's hardware can prove.
- `read_token` now reads a token file saved by Notepad (BOM) or Windows PowerShell 5.1
  (UTF-16), as the database password file already did. The decoding is shared
  (`georeg.textfile.first_line`).

## Questions for Lior, settled

- Where `gpu-preferred` tasks count. The chart decides from whether it has a GPU pool,
  but the scheduler decides at run time: such a task goes to a CPU worker while no GPU
  worker is on line. Two cases go wrong. If the GPU pool's pods cannot be placed (no free
  GPU node), those tasks wait, while the CPU pool stays at zero. If the GPU workers are
  outside the cluster (Windows), the CPU pool scales up for nothing. The deeper fix is
  for the coordinator to report each pool's demand by the scheduler's own rule. Should a
  `gpu-preferred` task with no GPU worker on line count toward both pools, or only the
  CPU pool?
- `tasksPerPod` (2 for GPU, 4 for CPU), `maxReplicas` 4 and the 10-minute cooldown are
  defaults, to be measured on the site's machines.

Settled (Lior, 15 Dec, "keep all"): `gpu-preferred` tasks count toward the GPU pool where there is one; `tasksPerPod` 2 and 4, `maxReplicas` 4 and the 10-minute cooldown stay as the defaults.
