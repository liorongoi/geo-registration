# 19. The air-gapped bundle

Date: 2026-12-15 · Status: proposed

## Context

The Phase 5 plan (row 11) asks for the images and the chart packed for a mirror registry,
with the image list, and a bundle check in CI (NFR-OPS-010). Lior, 14 Dec: every
component runs with no internet and no S3. Every image, chart, dashboard and model
weight ships in the bundle, and CI checks that no default setting points at S3 or the
internet.

OpenShift's own tool for this is oc-mirror (v2). It reads an `ImageSetConfiguration` and
mirrors to disk on a connected machine, then from disk into the site's registry. It
writes the `ImageDigestMirrorSet` and catalog sources that send the cluster's pulls to
that registry. Operators bring the images they run with them, as their bundles' related
images.

## Decision

- **One list, pinned.** `deploy/airgap/images.toml` names the third-party images, each a
  `registry/name:tag@sha256:` reference:
  - Prometheus v3.17.0, Loki 3.7.11, Alloy v1.23.0 and Grafana 13.4.0, the latest
    releases on 15 Dec, digests read from their registries.
  - The OpenShift operators the chart relies on, each with the Red Hat catalog it comes
    from: the Custom Metrics Autoscaler (KEDA, ADR 0018) from `redhat-operator-index`,
    and CloudNativePG (ADR 0016) from `certified-operator-index`. The PostgreSQL images
    come with CloudNativePG, as its related images.
- **`tools/airgap.py`**:
  - `images` prints the full list, georeg's own images from the registry CI pushed them
    to included.
  - `imageset` writes oc-mirror's configuration: the operators from the catalogs of the
    cluster's version (`--ocp 4.18`), every image, and the packaged chart.
  - `bundle OUT` writes the packaged chart, `images.txt`, `imageset-config.yaml`, the
    observability files and `SHA256SUMS`. The images themselves are mirrored with
    oc-mirror, or with `skopeo copy` where there is no OpenShift. The tool does not pull
    them: it stays a small, offline step whose output can be reviewed before anything is
    downloaded.
- **The check in CI** (the `chart` job runs `tools/airgap.py check`) fails in these cases:
  - a listed image is not pinned, or is listed twice;
  - an operator lacks its catalog;
  - the chart, rendered for each CI site (between them, every optional part is on), runs
    an image the bundle does not carry;
  - the rendered chart or an observability file names a host outside the site in any `scheme://` address (only
    `*.site.example` examples, `*.svc.cluster.local`, localhost and placeholders pass);
  - a shipped file names any object storage (S3, MinIO, Google's, Azure's).

  Comments are not counted, since they may say what is not there ("no S3"); the chart is
  checked rendered, so its values are filled in and Helm's comments gone. The rendered
  chart is read as YAML, so every `image` and `imageName` is found however it is
  written. georeg's own image names and tag are read from the chart's values and
  `appVersion`, as the chart names them.
- **Grafana off the internet.** `observability/grafana/grafana.ini` turns off Grafana's
  update checks, usage reports, news feed, external snapshots, Gravatar avatars and the
  plugin signing key fetched from grafana.com. The README starts
  Alloy with `--disable-reporting`. Loki's reporting was already off (ADR 0017).

## Consequences

- A new image anywhere in the chart fails CI until it is in the list with its digest.
- Updating a third-party image is one line in `images.toml`, with its new digest.
- georeg's own images are listed by the chart's `appVersion`, from the registry given to
  `--georeg-registry`. CI builds them (ADR 0015) but pushes them nowhere yet.
- An address with no scheme (a bare `host:port`) is not recognised as an address. Such a
  setting needs a reviewer's eye.
- oc-mirror has not run here. Mirroring into OpenShift Local is a gate item for Lior's
  hardware.

## Open questions for Lior

- Where CI should push georeg's images for the bundle to take them from (the registry's
  name, already open from ADR 0015). Until then, `--georeg-registry` names the site's
  mirror registry.

Settled: sites run OpenShift 4.18 or later (Lior, 10 Dec, implementation plan), so the
bundle is made with `--ocp 4.18` or the site's newer version, which names the catalogs.
Settled: the bundle carries the CloudNativePG operator (Lior, 15 Dec), so the cluster
installs it from the mirror. A Red Hat bug report (OCPBUGS-52871) shows `cloudnative-pg`
subscribed from `certified-operators`, which the list follows; the site can check with
`oc get packagemanifests -n openshift-marketplace`.

Settled: georeg's registry is set per site by its deploy pipeline (Lior, 15 Dec):
`image.registry` is required and has no default (`deploy/argocd/README.md`).
