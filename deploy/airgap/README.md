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

## In CI

The `chart` job runs `python tools/airgap.py check`. It holds every listed image to a
digest, and renders the chart for each CI site (between them, every optional part is on).
It fails if the chart runs an image the bundle does not carry, or if the rendered chart or
an observability file names a host outside the site or any object storage.
