"""The air-gapped bundle's tool (tools/airgap.py, ADR 0019)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
from pathlib import Path
from types import ModuleType

import pytest
import yaml

TOOL = Path(__file__).parents[2] / "tools" / "airgap.py"
# CI's chart job sets GEOREG_CHART_TESTS=1, so there a missing Helm fails rather than skips.
needs_helm = pytest.mark.skipif(
    shutil.which("helm") is None and not os.environ.get("GEOREG_CHART_TESTS"),
    reason="helm is not installed",
)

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
    assert airgap.list_problems(listed) == []
    refs = airgap.images("registry.site.example/georeg/", listed)
    version = yaml.safe_load((airgap.CHART / "Chart.yaml").read_text())["appVersion"]
    assert refs[:2] == [f"registry.site.example/georeg/georeg-coordinator:{version}",
                        f"registry.site.example/georeg/georeg-worker:{version}"]  # fmt: skip
    assert refs[2:] == [entry["ref"] for entry in listed["image"]]


def test_oc_mirror_gets_the_operators_from_the_clusters_catalogs() -> None:
    listed = {"image": [{"name": "x", "ref": GOOD}],
              "operator": [{"package": "a", "catalog": "redhat-operator-index"},
                           {"package": "b", "catalog": "redhat-operator-index"},
                           {"package": "c", "catalog": "certified-operator-index"}]}  # fmt: skip
    config = airgap.imageset("r.example.test/g", "4.18", listed, Path("georeg-0.1.0.tgz"))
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
        airgap.imageset("r.example.test/g", "latest", listed)


def test_an_unpinned_or_doubled_image_and_a_lone_operator_are_named() -> None:
    listed = {"image": [{"name": "a", "ref": "docker.io/x/y:latest"},
                        {"name": "b", "ref": GOOD}, {"name": "b", "ref": GOOD}],
              "operator": [{"package": "p"}]}  # fmt: skip
    found = airgap.list_problems(listed)
    assert any(line.startswith("a: ") and "sha256" in line for line in found)
    assert "b: name listed twice" in found
    assert "registry.example.test/team/thing: image listed twice" in found
    assert any("needs a package and a catalog" in line for line in found)


def test_what_points_outside_the_site_is_named() -> None:
    text = ("# no S3 here, a comment\nurl: https://grafana.com/api  # nor azure\n"
            "endpoint: grpc://otel.vendor.test:4317\nstorage: gcs\n"
            "store: s3://bucket\nok: http://loki.site.example:3100 {{ .x }}\n")  # fmt: skip
    assert airgap.outside("f", text) == ["f: names grafana.com, outside the site",
                                         "f: names otel.vendor.test, outside the site",
                                         "f: names bucket, outside the site",
                                         "f: names gcs, object storage",
                                         "f: names s3, object storage"]  # fmt: skip


@needs_helm
def test_the_repository_passes_its_own_check() -> None:
    sites = sorted((airgap.CHART / "ci").glob("*.yaml"))
    assert airgap.problems(airgap.load(), sites) == []


@needs_helm
@pytest.mark.parametrize(("listed", "expected"), [
    ([], ["site.yaml: the chart runs " + GOOD + ", which the bundle does not carry"]),
    ([{"name": "pg", "ref": GOOD}], []),
])  # fmt: skip
def test_the_chart_runs_only_images_the_bundle_carries(
    tmp_path: Path, listed: list[dict[str, str]], expected: list[str]
) -> None:
    values = yaml.safe_load((airgap.CHART / "ci" / "ingress-values.yaml").read_text())
    values.setdefault("database", {})["cloudnativepg"] = {"imageName": GOOD}
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump(values))
    found = airgap.problems({"image": listed, "operator": []}, [site])
    assert [line for line in found if line.startswith("site.yaml")] == expected


@needs_helm
def test_a_bundle_holds_the_chart_the_lists_and_their_sums(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    written = airgap.bundle(out, "registry.site.example/georeg", "4.18", airgap.load())
    names = {p.relative_to(out).as_posix() for p in written}
    assert {"images.txt", "imageset-config.yaml", "SHA256SUMS",
            "observability/grafana/grafana.ini", "linux/georeg-setup-linux.py",
            "linux/patroni/patroni.yml"} <= names  # fmt: skip
    assert any(n.startswith("georeg-") and n.endswith(".tgz") for n in names)
    config = yaml.safe_load((out / "imageset-config.yaml").read_text())
    assert config["mirror"]["helm"]["local"][0]["path"].startswith("georeg-")
    sums = (out / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == len(written) - 1
    for line in sums:
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name
    with pytest.raises(FileExistsError):
        airgap.bundle(out, "registry.site.example/georeg", "4.18", airgap.load())


@pytest.fixture
def kit_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Linux x86-64 machine whose kit inputs are committed."""
    monkeypatch.setattr(airgap.platform, "system", lambda: "Linux")
    monkeypatch.setattr(airgap.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(airgap, "_changed", lambda paths: [])


@pytest.mark.usefixtures("kit_machine")
def test_a_build_kit_holds_what_the_images_build_fetches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "kit"
    ran: list[list[str]] = []

    def run(argv: list[str], cwd: Path | None) -> None:
        ran.append(argv)
        if argv[:2] == ["git", "bundle"]:
            Path(argv[3]).write_text("bundle")

    written = airgap.buildkit(Path("kit"), run)  # relative, as CI gives it: each step
    names = {p.relative_to(out).as_posix() for p in written}  # runs in its own folder
    assert {"georeg.bundle", "base-images.txt", "SHA256SUMS"} <= names
    downloads = [argv for argv in ran if "download" in argv]
    (download,) = downloads  # the locked wheels, and the build tools
    assert download.count("-r") == 2
    assert "--require-hashes" in download
    assert "--only-binary=:all:" in download
    assert download[download.index("-d") + 1] == str(out / "wheels")
    (npm,) = [argv for argv in ran if argv[0] == "npm"]
    assert npm[npm.index("--cache") + 1] == str(out / "npm-cache")
    assert {"--os=linux", "--cpu=x64", "--libc=glibc"} <= set(npm)  # the image's packages
    (fetch,) = [argv for argv in ran if "fetch" in argv]
    assert fetch[fetch.index("--root") + 1] == str(out / "data")
    assert airgap.base_images() == (out / "base-images.txt").read_text().split()
    with pytest.raises(FileExistsError):
        airgap.buildkit(out, run)


def test_every_download_in_the_image_build_takes_the_kit_when_given() -> None:
    """Each RUN that may reach the internet (it takes the site's CA) also mounts the
    "offline" context, so a build with the kit needs no network; apt runs only in the
    runtime base, which an air-gapped build is given ready made (RUNTIME_BASE)."""
    text = airgap.CONTAINERFILE.read_text()
    steps = text.split("\nRUN ")[1:]
    reaching = [step for step in steps if "id=ca" in step]
    assert len(reaching) >= 4
    (base,) = [stage for stage in text.split("\nFROM ") if "apt-get" in stage]
    assert base.startswith("${PYTHON_IMAGE} AS runtime-base\n")
    assert "\nARG RUNTIME_BASE=runtime-base\n" in text
    assert "\nFROM ${RUNTIME_BASE} AS runtime\n" in text
    for step in reaching:
        assert "from=offline" in step.splitlines()[0], step.splitlines()[0]
        assert "if [ -f /offline/SHA256SUMS ]" in step
    assert airgap.base_images() == ["python:3.12-slim-bookworm", "node:22-bookworm-slim"]


@pytest.mark.usefixtures("kit_machine")
def test_a_kit_is_made_where_the_images_are_built_and_from_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(argv: list[str], cwd: Path | None) -> None:
        raise AssertionError("nothing runs")

    monkeypatch.setattr(airgap.platform, "machine", lambda: "arm64")
    with pytest.raises(airgap.BuildKitError, match="Linux x86-64"):
        airgap.buildkit(tmp_path / "kit", run)
    monkeypatch.setattr(airgap.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(airgap, "_changed", lambda paths: ["uv.lock"])
    with pytest.raises(airgap.BuildKitError, match=r"commit uv\.lock first"):
        airgap.buildkit(tmp_path / "kit", run)
    assert not (tmp_path / "kit").exists()


def test_the_offline_settings_keep_pip_uv_and_npm_off_the_network() -> None:
    """uv pip takes no UV_NO_INDEX (it went to PyPI with it): UV_OFFLINE is what keeps it
    to the kit."""
    text = (airgap.REPO / "packaging/container/offline.env").read_text()
    for setting in ("PIP_NO_INDEX=1", "UV_OFFLINE=1", "npm_config_offline=true"):
        assert setting in text
    assert "UV_NO_INDEX=" not in text
