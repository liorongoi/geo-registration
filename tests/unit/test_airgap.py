"""The air-gapped bundle's tool (tools/airgap.py, ADR 0019)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

import pytest
import yaml

TOOL = Path(__file__).parents[2] / "tools" / "airgap.py"
HELM = shutil.which("helm")
needs_helm = pytest.mark.skipif(HELM is None, reason="helm is not installed")

GOOD = "registry.example.test/team/thing:1.2@sha256:" + "a" * 64


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("airgap", TOOL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


airgap = _tool()


def test_the_list_is_pinned_and_lists_georegs_own_images_first() -> None:
    listed = airgap.load()
    refs = airgap.images("registry.site.example/georeg/", listed)
    version = airgap.app_version()
    assert refs[:2] == [f"registry.site.example/georeg/georeg-coordinator:{version}",
                        f"registry.site.example/georeg/georeg-worker:{version}"]  # fmt: skip
    assert len(refs) == 2 + len(listed["image"])
    assert all(airgap.PINNED.match(r) for r in refs[2:])


def test_oc_mirror_gets_the_operators_from_the_clusters_catalogs() -> None:
    listed = {"image": [{"name": "x", "ref": GOOD}],
              "operator": [{"package": "a", "catalog": "redhat-operator-index"},
                           {"package": "b", "catalog": "redhat-operator-index"},
                           {"package": "c", "catalog": "certified-operator-index"}]}  # fmt: skip
    config = airgap.imageset("r.example.test/g", "4.18", Path("georeg-0.1.0.tgz"), listed)
    assert config["apiVersion"] == "mirror.openshift.io/v2alpha1"
    mirror = config["mirror"]
    assert mirror["operators"] == [
        {"catalog": "registry.redhat.io/redhat/redhat-operator-index:v4.18",
         "packages": [{"name": "a"}, {"name": "b"}]},
        {"catalog": "registry.redhat.io/redhat/certified-operator-index:v4.18",
         "packages": [{"name": "c"}]},
    ]  # fmt: skip
    assert mirror["additionalImages"][-1] == {"name": GOOD}
    assert mirror["helm"] == {"local": [{"name": "georeg", "path": "georeg-0.1.0.tgz"}]}
    with pytest.raises(ValueError, match=r"4\.18"):
        airgap.imageset("r.example.test/g", "latest", None, listed)


def test_an_unpinned_or_doubled_image_and_a_lone_operator_are_named() -> None:
    listed = {"image": [{"name": "a", "ref": "docker.io/x/y:latest"},
                        {"name": "b", "ref": GOOD}, {"name": "b", "ref": GOOD}],
              "operator": [{"package": "p"}]}  # fmt: skip
    found = airgap.problems(listed, [])
    assert any(line.startswith("a: ") and "sha256" in line for line in found)
    assert "b: name listed twice" in found
    assert "registry.example.test/team/thing: image listed twice" in found
    assert any("needs a package and a catalog" in line for line in found)


def test_a_shipped_file_that_points_outside_the_site_is_named(tmp_path: Path) -> None:
    bad = tmp_path / "loki.yml"
    bad.write_text("# no S3 here, a comment\n{{- /* nor MinIO,\n over two lines */}}\n"
                   "url: https://grafana.com/api  # nor azure\n"
                   "endpoint: grpc://otel.vendor.test:4317\nstorage: gcs\n"
                   "store: s3://bucket\nok: http://loki.site.example:3100 {{ .x }}\n")  # fmt: skip
    assert airgap.outside([bad]) == [f"{bad}: names grafana.com, outside the site",
                                     f"{bad}: names otel.vendor.test, outside the site",
                                     f"{bad}: names bucket, outside the site",
                                     f"{bad}: names gcs, object storage",
                                     f"{bad}: names s3, object storage"]  # fmt: skip


@needs_helm
def test_an_image_the_bundle_lists_may_run(tmp_path: Path) -> None:
    site = tmp_path / "site.yaml"
    values = yaml.safe_load((airgap.CHART / "ci" / "ingress-values.yaml").read_text())
    values.setdefault("database", {})["cloudnativepg"] = {"imageName": GOOD}
    site.write_text(yaml.safe_dump(values))
    assert airgap.problems({"image": [{"name": "pg", "ref": GOOD}], "operator": []}, [site]) == []


def test_the_repository_passes_its_own_check() -> None:
    sites = sorted((airgap.CHART / "ci").glob("*.yaml"))
    assert airgap.problems(airgap.load(), sites) == []


@needs_helm
def test_an_image_the_chart_runs_but_the_bundle_lacks_is_named(tmp_path: Path) -> None:
    site = tmp_path / "site.yaml"
    values = yaml.safe_load((airgap.CHART / "ci" / "ingress-values.yaml").read_text())
    values.setdefault("database", {})["cloudnativepg"] = {"imageName": "other.example.test/pg:17"}
    site.write_text(yaml.safe_dump(values))
    found = airgap.problems({"image": [], "operator": []}, [site])
    assert found == ["site.yaml: the chart runs other.example.test/pg:17, which the bundle "
                     "does not carry"]  # fmt: skip


@needs_helm
def test_a_bundle_holds_the_chart_the_lists_and_their_sums(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    written = airgap.bundle(out, "registry.site.example/georeg", "4.18")
    names = {p.relative_to(out).as_posix() for p in written}
    assert {"images.txt", "imageset-config.yaml", "SHA256SUMS",
            "observability/grafana/grafana.ini"} <= names  # fmt: skip
    assert any(n.startswith("georeg-") and n.endswith(".tgz") for n in names)
    config = json.loads((out / "imageset-config.yaml").read_text())
    assert config["mirror"]["helm"]["local"][0]["path"].startswith("georeg-")
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
    assert len((out / "SHA256SUMS").read_text().splitlines()) == len(written) - 1
    with pytest.raises(FileExistsError):
        airgap.bundle(out, "registry.site.example/georeg", "4.18")
