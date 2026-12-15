# 16. Helm chart: coordinators, workers and their database on Kubernetes and OpenShift

Date: 2026-12-15 · Status: accepted

## Context

The Phase 5 plan (row 9) asks for a Helm chart: values for the roles, GPU and CPU workers,
storage, the database (an operator in the cluster, or external), the site's TLS secret, a
namespace given at install, an NGINX Ingress with gRPC, WebSocket, long timeouts and large
uploads, a Route only as fallback, Helm tests, and lint and chart tests in CI (SRS
NFR-OPS-010, 012). Sites are air-gapped with no object storage (Lior, 14 Dec). The images
are ADR 0015's.

## Decision

- **One chart** (`deploy/helm/georeg`), installed in the namespace given to `helm install
  -n`. Every site setting without a safe default (host, certificate, proxies, sign-in,
  secret key, worker tokens) is required: the chart refuses to render without it and names
  it.
- **Coordinators**: a Deployment of 2 (ADR 0013: all serve, one leads). They listen on all
  addresses with sign-in on and `--trusted-proxy` naming the proxy's network, so the API
  refuses any other address; a NetworkPolicy lets only the NGINX controller's namespace (or
  the OpenShift router's) reach them. Their health is checked inside the pod (the API
  answers only its own address and the proxy, so a kubelet probe from the node would be
  refused).
- **Workers**: one StatefulSet per pool (GPU, CPU). A pod's name is its machine name, which
  its worker token names, so each pod reads its own token from one Secret. Workers reach the
  coordinators through the site's NGINX with a token, as remote workers do, never with a
  database login. A GPU pod asks for the GPUs its `nvidia.com/gpu` limit names and runs a
  worker on each (ADR 0012).
- **Storage**: each storage root is an existing claim (an NFS share's PersistentVolume),
  mounted at `/mnt/NAME` in the coordinators, and in the workers too unless they fetch:
  with `workers.cacheGB` set, workers mount no share and fetch inputs through the
  coordinators into a size-limited cache (ADR 0011). OpenShift's restricted policy allows
  no NFS mount in a pod, so the chart takes claims only.
- **Database**: the queue's schema defaults to `georeg_jobs`, as the CLI's does, so an
  existing database is found as it is. By default a CloudNativePG `Cluster` of 3 (the plan's default, question 1),
  with backups as volume snapshots when the site has a CSI snapshot class (no object
  storage); or an external PostgreSQL such as the Linux Patroni cluster (ADR 0013).
- **NGINX Ingress**: one host; the web app with WebSockets, 24 h timeouts, no body-size
  limit and no request buffering; the workers' gRPC on the same host under
  `/georeg.WorkerQueue/` with `backend-protocol: GRPC`.
- **Route fallback** (`expose: route`), where the site has no NGINX Ingress:
  an edge Route for the web app with the certificate read from its Secret
  (`externalCertificate`, OpenShift 4.16+, so the private key is never copied into the
  Route), and a passthrough Route on its own host for gRPC, where the coordinators serve
  TLS themselves with that host's certificate.
- **Restricted policy**: no user or group ID set (OpenShift gives them), non-root,
  `RuntimeDefault` seccomp, no privilege escalation, all capabilities dropped, a read-only
  root filesystem with home, caches and `/tmp` on emptyDirs, only the volume types the
  restricted policy allows.
- **Tests**: `helm test` fetches `/health` through the proxy, as users and workers reach
  it. CI's `chart` job lints the chart strictly, renders it for an NGINX site and an
  OpenShift Route site, checks the restricted policy, the required settings and that no
  address is outside the site, and validates every resource against Kubernetes' schemas.

## Consequences

- An administrator issues a worker token for each worker pod's name before scaling up
  (NOTES lists the names); KEDA's scaling (row 10) can only add pods whose tokens exist.
- Each pod compiles its Numba kernels once at start (the cache is on an emptyDir, since
  the image's filesystem is read-only); measured on the site's machines at the gate.
- The chart has not run on a cluster here: install, upgrade, rollback and `helm test` on
  OpenShift Local are among the gate items only Lior's hardware can prove.

## Questions for Lior, settled

- Should worker pods get their tokens some other way (one token per pool, or mutual TLS,
  plan question 3), so scaling needs no token issued per pod name? Today every worker pod
  mounts the whole token Secret, so a worker taken over through a hostile input could act
  as another worker machine (it could already claim tasks as itself).
- The coordinators' health probes start Python in the pod, because the API refuses every
  address but its own and the proxy's, `/health` included. Letting `/health` through from
  any address (it says only `ok` and the role) would allow plain HTTP probes: a change to
  the app, so left for Lior.

Settled (Lior, 15 Dec, "keep all"): one token per worker pod, as built; `/health` stays behind the same address check as the rest of the API, with the probes run inside the pod.
