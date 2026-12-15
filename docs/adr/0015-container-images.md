# 15. Container images: one build, a coordinator and a worker, any user in group 0

Date: 2026-12-15 · Status: accepted

## Context

The Phase 5 plan (row 8) asks for coordinator and worker images, CPU and GPU, that run as a
random non-root user, as OpenShift's restricted policy requires (SRS NFR-OPS-010), checked
in CI on every PR. Sites are air-gapped: an image must download nothing when it runs.

## Decision

- **One Containerfile, two targets** (`packaging/container/Containerfile`): `coordinator`
  (`georeg serve`) and `worker` (`georeg worker`). Both share one runtime stage, so a site
  mirrors one set of layers. The locked dependencies (several GB, with PyTorch) are one
  layer that changes only with `uv.lock`; georeg itself is a small layer above it, so a
  release that changes only georeg sends a site only that.
- **One worker image for GPU and CPU nodes.** The locked PyTorch wheel carries its own CUDA
  libraries, so a GPU node needs only its NVIDIA driver and the container toolkit. The
  image names no GPUs: Kubernetes' device plugin gives a pod the GPUs it requests, so a
  CPU pod placed on a GPU node sees none, even where NVIDIA's runtime is the default. A smaller CPU-only
  image would need a second lock with PyTorch's CPU wheels: left for Lior (below).
- **Built from the locks only.** Python packages come from `uv.lock` with their hashes
  checked, and the build tools (uv, hatchling) from the hashed
  `packaging/container/build-requirements.txt`; the matcher weights from `weights.toml`, SHA-256 checked, into
  `/opt/georeg-data`; the web app from `package-lock.json`. Only `libexpat1` comes from
  Debian (GDAL's wheels need it from the system).
- **Any user ID in group 0.** The image's user is `1001:0`. Home and the Numba cache are
  under `/var/lib/georeg`, owned by group 0 with the owner's rights; no file and no
  directory in the image is world-writable, save the sticky `/tmp` and `/var/tmp`. A build behind a TLS-inspecting proxy takes its CA as a build secret,
  which is not kept in the image.
- **No default listen address.** `georeg serve` listens beyond its own machine only with
  sign-in on and `--trusted-proxy` naming the ingress, so the coordinator image has no
  `CMD`: the deployment (the Helm chart, next) gives the arguments.
- **CI checks it** (`images` job): builds both targets, then `tools/check_image.py` runs
  each as user 1000680000 in group 0 with no network and fails on a root or non-numeric
  user, a group other than 0, an unwritable home or cache, any world-writable file or
  non-sticky directory (searched as root), a failed import (torch, OpenCV and
  rasterio in the worker), or missing matcher weights.

## Consequences

- The worker image is large (about 3.4 GB compressed, 10 GB unpacked) because of PyTorch
  with CUDA; the coordinator shares those layers.
- Debian packages and the base image move with their tags; pinning the base by digest is
  left to the air-gapped bundle (row 11), which lists every image it mirrors.

## Questions for Lior, settled

- Is a separate, smaller CPU-only worker image (PyTorch CPU wheels, a second lock) worth
  its upkeep for the CPU node pool?

Settled: each site's deploy pipeline sets the registry and tag (Lior, 15 Dec): the
chart's `image.registry` is required, `image.tag` defaults to the chart's appVersion
(`deploy/argocd/README.md`).

Settled (Lior, 15 Dec, "keep all"): one worker image for GPU and CPU nodes; no separate CPU-only image.
