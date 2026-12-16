# The air-gapped bundle (ADR 0019)

A site with no internet and no object storage gets everything it runs from this bundle:
georeg's two images, the third-party images and OpenShift operators in
[`images.toml`](images.toml) (pinned by digest), the Helm chart, and the observability
files (Prometheus, Loki, Alloy and Grafana settings, dashboards and alert rules). The
matcher weights are inside the worker image.

## On a connected machine

```sh
# georeg's images, built by CI's "images" job, pushed where the bundle is made from
python tools/airgap.py bundle bundle/ --georeg-registry registry.example/georeg --ocp 4.18
cd bundle
# every image and operator, to disk (oc-mirror v2)
oc-mirror -c imageset-config.yaml file://mirror --v2
```

Without oc-mirror (a site without OpenShift), copy each image in `images.txt` instead:

```sh
mkdir -p images
while read -r ref; do
  skopeo copy --all "docker://$ref" "oci-archive:images/$(basename "${ref%%@*}" | tr : _).tar"
done < images.txt
```

Carry the `bundle/` folder in. `sha256sum -c SHA256SUMS` checks it arrived whole.

## On the site

```sh
# into the site's registry; oc-mirror also writes the ImageDigestMirrorSet and catalog
# sources that send the cluster's pulls there
oc-mirror -c imageset-config.yaml --from file://mirror docker://registry.site.example --v2
# then install the operators (the Custom Metrics Autoscaler, CloudNativePG) from the
# mirrored catalogs (OperatorHub, or a Subscription each), before the chart
helm install georeg georeg-*.tgz -n georeg -f site-values.yaml \
  --set image.registry=registry.site.example/georeg
```

Start Grafana with `observability/grafana/grafana.ini`
and Alloy with `--disable-reporting`, so neither reaches for the internet.

## Building the images inside (the site's own CI)

A site whose own CI builds georeg has no internet either. The build kit carries what the
images' build fetches. Make it on a connected Linux x86-64 machine (the packages are
picked for the images' platform), from the commit to build, with uv.lock, the web app's
package-lock.json and weights.toml committed:

```sh
uv sync --frozen
uv run python tools/airgap.py buildkit buildkit/
```

| In the kit           | What it is                                                     |
|----------------------|----------------------------------------------------------------|
| `georeg.bundle`      | the source at this commit (`git clone georeg.bundle`, or push it to the site's GitLab) |
| `wheels/`            | every locked Python package, and the build tools, for the images' base (CPython 3.12, x86-64) |
| `npm-cache/`         | the web app's packages, as package-lock.json gives them |
| `data/`              | the matcher weights, as weights.toml gives them |
| `base-images.txt`    | the base images to mirror into the site's registry (the skopeo loop above) |
| `SHA256SUMS`         | `sha256sum -c SHA256SUMS` checks the kit arrived whole |

The images' runtime takes one system package (expat) and the base image's Debian
security fixes from apt, which a site does not have. So on the same connected machine,
build that one stage and mirror it with the base images (the skopeo loop above):

```sh
podman build -f packaging/container/Containerfile --target runtime-base \
  -t georeg-runtime-base:$(date +%Y%m%d) .
```

### With no connected Linux machine

CI makes the same for each release tag (`v*`), or by hand (Actions, "Air-gapped release
kit", Run workflow, with the tag to make it for): the build kit, the runtime base, the base images,
and georeg's coordinator and worker images built from them, as one tar in parts. On any connected machine (a Mac will do), download the run's artifact
`georeg-<version>-airgap` and unzip it, then:

```sh
sha256sum -c SHA256SUMS                       # the parts arrived whole (shasum -a 256 -c on a Mac)
cat georeg-*-airgap.tar.part-* | tar -xf -    # buildkit/ and images/
(cd buildkit && sha256sum -c SHA256SUMS)
(cd images && sha256sum -c SHA256SUMS)
```

Inside, either use georeg's images as CI built them, or build your own as below.

- **Ready made**: `podman load -i images/georeg-<version>.tar` loads
  `georeg-coordinator:<version>` and `georeg-worker:<version>` (one archive: they share
  their layers). Tag and push both to the registry the chart's `image.registry` names.
- **Built at the site**: load the other archives (the runtime base and the base images),
  tag and push them to the site's registry, and build as below with the kit as the
  `offline` context.

The artifact is kept for 30 days.

Inside, give the kit to the build as its `offline` context, and the base images and the
runtime base from the site's registry (Podman 4.3 or later, Buildah, or Docker with
BuildKit):

```sh
podman build --build-context offline=buildkit/ \
  --build-arg PYTHON_IMAGE=registry.site.example/library/python:3.12-slim-bookworm \
  --build-arg NODE_IMAGE=registry.site.example/library/node:22-bookworm-slim \
  --build-arg RUNTIME_BASE=registry.site.example/georeg/georeg-runtime-base:TAG \
  -f packaging/container/Containerfile --target worker -t registry.site.example/georeg/georeg-worker:TAG .
```

The same for `--target coordinator`. Nothing in the build runs apt: the images get the
runtime base's Debian packages as it was built, so build it when you make the kit, not
from an old copy, and scan the built images (Trivy, with its database carried in) as CI
scans its own. With the kit, pip, uv and npm use no index, and each
package is still checked against its hash; the weights are checked against their
checksums; nothing is fetched. Push both images to the registry the chart's
`image.registry` names. A kit is for one commit: make a new one when uv.lock,
package-lock.json or weights.toml change.

## In CI

The `chart` job runs `python tools/airgap.py check`. It holds every listed image to a
digest, and renders the chart for each CI site (between them, every optional part is on).
It fails if the chart runs an image the bundle does not carry, or if the rendered chart or
an observability file names a host outside the site or any object storage.

`release-kit.yml` makes the kit and images for a release (above). The `offline-build` job makes a build kit and the runtime base, and builds the coordinator
image from them with no network at all (`docker buildx build --network=none`), so a kit that misses anything
fails there first.
