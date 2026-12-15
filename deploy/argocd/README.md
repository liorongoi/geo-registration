# Deploying georeg with Argo CD

A site that deploys through a pipeline (a CI server builds and pushes the images, a Git
repository holds the site's values, Argo CD syncs the cluster) needs no install-time
step by hand: everything the chart needs comes from values and from Secrets the site's
own secret tooling creates.

## What the pipeline does

1. Build both images from this repository and push them to the site's registry:

   ```sh
   docker build -f packaging/container/Containerfile --target coordinator -t $REGISTRY/georeg-coordinator:$TAG .
   docker build -f packaging/container/Containerfile --target worker      -t $REGISTRY/georeg-worker:$TAG .
   ```

2. Write `image.registry` (`$REGISTRY`, required: the chart refuses to render without it)
   and `image.tag` (`$TAG`; empty means the chart's appVersion) into the site's values in
   Git. Argo CD then rolls the pods to the new images.

## The Application

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: georeg
  namespace: openshift-gitops          # where the site's Argo CD runs
spec:
  project: default
  destination:
    server: https://kubernetes.default.svc
    namespace: georeg
  sources:
    - repoURL: https://git.site.example/geo/georeg.git    # this repository, mirrored
      targetRevision: v0.0.1
      path: deploy/helm/georeg
      helm:
        releaseName: georeg
        valueFiles: [$values/sites/site-a/values.yaml]
    - repoURL: https://git.site.example/geo/georeg-sites.git  # the site's values
      targetRevision: main
      ref: values
  syncPolicy:
    automated: {prune: true, selfHeal: true}
    syncOptions: [CreateNamespace=true]
```

The values file sets what `values.yaml` marks "required"; `deploy/helm/georeg/ci/*.yaml`
are two complete examples.

## Things to know

- **Secrets.** The chart creates none of the site's secrets; it names them (TLS
  certificates, `secretKeySecret`, the database password, `workers.tokensSecret`, the
  sign-in settings). Create them with the site's secret tooling (External Secrets, Sealed
  Secrets, Vault) in the same namespace, before or in an earlier sync wave than the chart.
  With autoscaling, `workers.tokensSecret` holds a token for every pod name up to
  `maxReplicas` (`NOTES.txt` lists them).
- **Operators first.** The CloudNativePG operator (when `database.cloudnativepg` is on),
  the Custom Metrics Autoscaler (KEDA, when `autoscaling` is on) and the Prometheus
  operator's ServiceMonitor come from the site's own operator installs. Argo CD renders
  the chart with the cluster's API versions, so the chart sees whether they are there; a
  chart that needs one that is missing refuses to render rather than half-deploying.
- **Scaling.** With autoscaling on, the worker StatefulSets leave `replicas` to KEDA, so
  Argo CD and KEDA do not fight over it.
- **`helm test`.** Argo CD skips Helm test hooks, so the chart's health-check pod is not
  created there; check `/health` through the site's proxy instead.
- **Air-gapped clusters.** Images and operator catalogs come from the site's mirror
  registry (`deploy/airgap/README.md`).
