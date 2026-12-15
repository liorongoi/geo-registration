# Running georeg on OpenShift

The runbook for a site whose DevOps team hosts georeg on OpenShift, deployed by its own
pipeline: CI builds the images, Git holds the site's values, Argo CD syncs the cluster.
Everything comes from the air-gapped bundle and the build kit (deploy/airgap/README.md);
nothing reaches the internet.

## Before the first install

1. **Mirror the bundle** into the site's registry: georeg's images (or build them inside
   from the build kit), the third-party images, the operator catalogs and the chart.
2. **Install the operators** from the mirrored catalogs: CloudNativePG (the database, unless
   the site uses its own PostgreSQL), and the Custom Metrics Autoscaler if workers should
   scale on the queue.
3. **Make the storage roots' claims**: one PersistentVolumeClaim per root
   (ReadWriteMany, usually an NFS PersistentVolume), in the namespace. OpenShift's
   restricted policy allows no NFS mount in the pod itself.
4. **Create the Secrets** with the site's secret tooling, in the namespace:

   | Secret | Key | What |
   |---|---|---|
   | `tls.secretName` | `tls.crt`, `tls.key` | the certificate for `host` |
   | `tls.caSecretName` | `ca.crt` | the site's CA, when the workers do not trust it already |
   | `secretKeySecret` | `secret.key` | 64 hex digits; seals saved map-service passwords. Keep a copy outside the cluster |
   | `signIn.adConfigSecret` | `ad.json` | the AD settings |
   | `signIn.adminPasswordSecret` | `admin-password` | the hash `georeg admin-password` writes |
   | `workers.tokensSecret` | one key per worker pod name | issued after the first install (below) |
   | `database.external.passwordSecret` | `password` | only with a PostgreSQL outside the cluster |

5. **Write the site's values** in Git: everything `values.yaml` marks "required"
   (`image.registry`, `host`, `tls.secretName`, `trustedProxies`, `secretKeySecret`,
   `roots`, and `metrics.allow` with the metrics on). `deploy/helm/georeg/ci/*.yaml` are
   two complete examples.

Then add the Argo CD Application (deploy/argocd/README.md) and let it sync.

## First install

1. Argo CD syncs: the database cluster, two coordinators, and the worker StatefulSets.
   The workers wait for their tokens: their install check fails until the Secret holds
   them (`oc logs <pod> -c check`).
2. Sign in as the local administrator (or an AD administrator) at `https://<host>` and
   issue one worker token per pod name that NOTES lists
   (`POST /admin/worker-tokens {"machine": "<pod name>"}`). Put each in
   `workers.tokensSecret` under the pod's name. With autoscaling, issue one for every pod
   up to `maxReplicas`.
3. The workers' checks pass and they start. Check `/health` through the site's proxy
   (Argo CD skips `helm test`), and run a small job end to end.

## Day to day

| Task | How |
|---|---|
| **Upgrade** | build or mirror the new images, change `image.tag` in Git; Argo CD rolls the coordinators one at a time and the workers pod by pod |
| **Roll back** | set `image.tag` back in Git (or roll back the Application to its previous revision). Take a database snapshot before each upgrade: if the release notes say the database changed, restore it with the old version |
| **Scale workers** | `workers.gpu.replicas` and `workers.cpu.replicas` in Git; with autoscaling, KEDA does it from the queue |
| **Take a worker out** | scale its pool down: a stopping worker finishes its running tasks (up to 120 s, `terminationGracePeriodSeconds`) and hands back what it cannot finish |
| **Remove a worker for good** | delete its token (`DELETE /admin/worker-tokens/<id>`); it is refused within 30 seconds |
| **Logs** | `oc logs` (JSON lines, each task's job and image); the dashboards and alerts in the bundle's `observability/` |
| **Audit** | `georeg audit-verify` from a coordinator pod (`oc exec deploy/<release>-coordinator -- georeg audit-verify --dsn ... --password-file ...`) |

## Failover and restore

- **A coordinator pod goes down**: the other one serves, and takes over the watch and
  delivery loops within seconds (ADR 0013). Drill: `oc delete pod` the leading
  coordinator during a job; the job goes on and the web app reconnects.
- **The database's primary goes down**: CloudNativePG promotes a replica; the
  coordinators reconnect. Drill: `oc delete pod <release>-db-1` (the primary, as
  `oc get cluster <release>-db` shows it) during a job; no task is lost.
- **Backups**: with `database.cloudnativepg.snapshots.enabled`, nightly volume snapshots
  (no object storage). Keep the `secretKeySecret` value outside the cluster too.
- **Restore drill**: create a new CloudNativePG Cluster in a scratch namespace,
  bootstrapped from the newest snapshot (`bootstrap.recovery.volumeSnapshots`), and a
  second release of the chart pointing at it with `database.external`. Sign in, open a
  finished job, run `georeg audit-verify`, and note how long the restore took: that is the
  site's RTO. Delete the scratch namespace after.

## Moving a site to or from OpenShift

`georeg migrate` (docs/migration.md) runs from any machine that reaches both databases.
On OpenShift, reach the cluster's database with
`oc port-forward svc/<release>-db-rw 5432:5432`, or run the commands in a pod from the
coordinator image. Drain first: scale the worker pools to 0 and the coordinators to 0.

## When something is wrong

| What you see | Look at |
|---|---|
| A worker pod stays in `Init` | `oc logs <pod> -c check`: the coordinator address, the token, the GPU driver or a root |
| The web app answers 403 "reach georeg through its proxy" | `trustedProxies` does not hold the proxy's pods' addresses |
| Workers cannot reach the queue | the gRPC path through NGINX (or `route.grpcHost`), and `tls.caSecretName` |
| The chart will not render | a "required" value is empty, or an operator it needs is missing: the message says which |
| Jobs wait with idle workers | the workers' resource (GPU or CPU) and the job's stages; `/admin/nodes` |
