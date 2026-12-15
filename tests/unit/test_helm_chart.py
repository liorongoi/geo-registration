"""The Helm chart (ADR 0016): what it renders for an NGINX site and an OpenShift Route site.

Rendered with ``helm template`` (skipped where Helm is not installed; CI's chart job has it).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

CHART = Path(__file__).parents[2] / "deploy" / "helm" / "georeg"
HELM = shutil.which("helm")

# CI's chart job sets GEOREG_CHART_TESTS=1, so there a missing Helm fails rather than skips.
pytestmark = pytest.mark.skipif(
    HELM is None and not os.environ.get("GEOREG_CHART_TESTS"), reason="helm is not installed"
)

#: The volume types OpenShift's restricted-v2 policy lets a pod use.
RESTRICTED_VOLUMES = {"configMap", "downwardAPI", "emptyDir", "ephemeral",
                      "persistentVolumeClaim", "projected", "secret"}  # fmt: skip


def _render(values: str, *sets: str) -> subprocess.CompletedProcess[str]:
    assert HELM is not None
    command = [HELM, "template", "georeg", str(CHART), "-n", "georeg", "--kube-version", "1.30.0",
               "--api-versions", "monitoring.coreos.com/v1/ServiceMonitor",
               "-f", str(CHART / "ci" / values)]  # fmt: skip
    for s in sets:  # a --set, or other arguments as given ("-f", "file")
        command += ["--set", s] if "=" in s else [s]
    return subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603


def render(values: str, *sets: str) -> list[dict[str, Any]]:
    done = _render(values, *sets)
    assert done.returncode == 0, done.stderr
    return [d for d in yaml.safe_load_all(done.stdout) if d]


def kind(docs: list[dict[str, Any]], k: str, name: str) -> dict[str, Any]:
    return next(d for d in docs if d["kind"] == k and d["metadata"]["name"] == name)


def pods(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    specs = [
        d["spec"]["template"]["spec"] for d in docs if d["kind"] in {"Deployment", "StatefulSet"}
    ]
    return specs + [d["spec"] for d in docs if d["kind"] == "Pod"]


def pod(docs: list[dict[str, Any]], k: str, name: str) -> dict[str, Any]:
    spec: dict[str, Any] = kind(docs, k, name)["spec"]["template"]["spec"]
    return spec


def container(docs: list[dict[str, Any]], k: str, name: str) -> dict[str, Any]:
    first: dict[str, Any] = pod(docs, k, name)["containers"][0]
    return first


def args(docs: list[dict[str, Any]], k: str, name: str) -> list[str]:
    return [str(a) for a in container(docs, k, name)["args"]]


def flag(argv: list[str], name: str) -> str:
    """The value after ``name`` in ``argv``."""
    return argv[argv.index(name) + 1]


SITES = ["ingress-values.yaml", "route-values.yaml"]


@pytest.mark.parametrize("site", SITES)
def test_every_pod_meets_openshifts_restricted_policy(site: str) -> None:
    for pod in pods(render(site)):
        assert pod["securityContext"]["runAsNonRoot"] is True
        assert pod["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
        # OpenShift gives the user and group: the chart names neither.
        assert not {"runAsUser", "runAsGroup", "fsGroup"} & set(pod["securityContext"])
        assert not pod.get("hostNetwork")
        assert not pod.get("hostPID")
        for c in pod["containers"]:
            sc = c["securityContext"]
            assert sc["allowPrivilegeEscalation"] is False
            assert sc["capabilities"] == {"drop": ["ALL"]}
            assert sc["readOnlyRootFilesystem"] is True
            assert "runAsUser" not in sc
        for v in pod.get("volumes", []):
            assert set(v) - {"name"} <= RESTRICTED_VOLUMES, v


@pytest.mark.parametrize("site", SITES)
def test_nothing_points_at_the_internet_or_object_storage(site: str) -> None:
    text = _render(site).stdout.lower()
    for word in ("s3", "amazonaws", "minio", "docker.io", "ghcr.io", "quay.io"):
        assert word not in text, word
    # Every address is the pod's own or the site's.
    for host in re.findall(r"https?://([^/:'\"\s]+)", text):
        assert host == "127.0.0.1" or host.endswith("site.example"), host


def test_an_nginx_site_sends_users_and_workers_through_its_ingress() -> None:
    docs = render("ingress-values.yaml")
    web = kind(docs, "Ingress", "georeg-web")
    grpc = kind(docs, "Ingress", "georeg-grpc")
    assert grpc["metadata"]["annotations"]["nginx.ingress.kubernetes.io/backend-protocol"] == "GRPC"
    assert grpc["spec"]["rules"][0]["http"]["paths"][0]["path"] == "/georeg.WorkerQueue/"
    for ingress in (web, grpc):
        notes = ingress["metadata"]["annotations"]
        assert notes["nginx.ingress.kubernetes.io/proxy-read-timeout"] == "86400"
        assert notes["nginx.ingress.kubernetes.io/proxy-body-size"] == "0"
        assert ingress["spec"]["tls"][0]["secretName"] == "georeg-tls"
    assert not [d for d in docs if d["kind"] == "Route"]

    serve = args(docs, "Deployment", "georeg-coordinator")
    assert flag(serve, "--trusted-proxy") == "10.128.0.0/14"
    assert flag(serve, "--public-host") == "georeg.site.example"
    assert flag(serve, "--dsn") == "georeg@georeg-db-rw:5432/georeg"
    assert "--worker-tls-cert" not in serve  # NGINX ends TLS
    assert {"--root", "inputs=/mnt/inputs", "height=/mnt/height"} <= set(serve)
    assert flag(serve, "--metrics-allow") == "10.128.0.0/14"
    monitor = kind(docs, "ServiceMonitor", "georeg-coordinator")
    assert monitor["spec"]["endpoints"][0]["port"] == "metrics"
    for name, k in (("georeg-coordinator", "Deployment"), ("georeg-worker-gpu", "StatefulSet")):
        env = {e["name"]: e.get("value") for e in container(docs, k, name)["env"]}
        assert env["GEOREG_LOG_FORMAT"] == "json"

    gpu = args(docs, "StatefulSet", "georeg-worker-gpu")
    assert flag(gpu, "--coordinator") == "https://georeg.site.example"
    assert flag(gpu, "--token-file") == "/var/run/georeg/tokens/$(POD_NAME)"
    assert flag(gpu, "--resource") == "gpu"
    assert "--dsn" not in gpu  # a worker has no database login
    worker = container(docs, "StatefulSet", "georeg-worker-gpu")
    assert worker["resources"]["limits"]["nvidia.com/gpu"] == 2
    assert worker["image"] == "registry.site.example:5000/georeg/georeg-worker:0.0.1"


def test_an_openshift_site_without_nginx_uses_routes_and_the_coordinators_own_tls() -> None:
    docs = render("route-values.yaml")
    assert not [d for d in docs if d["kind"] == "Ingress"]
    web, grpc = kind(docs, "Route", "georeg-web"), kind(docs, "Route", "georeg-grpc")
    assert web["spec"]["tls"]["termination"] == "edge"
    assert web["spec"]["tls"]["externalCertificate"] == {"name": "georeg-tls"}
    assert "key" not in web["spec"]["tls"]  # the private key stays in its Secret
    assert grpc["spec"]["tls"] == {"termination": "passthrough"}
    serve = args(docs, "Deployment", "georeg-coordinator")
    assert flag(serve, "--worker-tls-cert") == "/var/run/georeg/tls/tls.crt"
    volumes = pod(docs, "Deployment", "georeg-coordinator")["volumes"]
    tls = next(v for v in volumes if v["name"] == "tls")
    assert tls["secret"]["secretName"] == "georeg-workers-tls"  # the gRPC host's own
    assert "inputs=/mnt/inputs" in serve  # the coordinators serve the files the workers fetch
    assert flag(serve, "--dsn") == "georeg@pg.site.example:5432/georeg"
    assert not [d for d in docs if d["kind"] == "Cluster"]
    cpu = args(docs, "StatefulSet", "georeg-worker-cpu")
    assert flag(cpu, "--coordinator") == "https://georeg-workers.apps.site.example"
    assert flag(cpu, "--cache-gb") == "200"
    assert "--root" not in cpu
    assert not [d for d in docs if d["kind"] == "StatefulSet" and "gpu" in d["metadata"]["name"]]


@pytest.mark.parametrize(
    ("values", "sets", "message"),
    [
        ("ingress-values.yaml", ["host="], "host is required"),
        ("ingress-values.yaml", ["trustedProxies=null"], "trustedProxies is required"),
        (
            "ingress-values.yaml",
            ["signIn.adConfigSecret=", "signIn.adminPasswordSecret="],
            "signIn",
        ),
        ("ingress-values.yaml", ["secretKeySecret="], "secretKeySecret is required"),
        ("ingress-values.yaml", ["workers.tokensSecret="], "workers.tokensSecret is required"),
        ("route-values.yaml", ["roots=null"], "roots is required"),
        ("route-values.yaml", ["route.grpcTlsSecretName="], "route.grpcTlsSecretName"),
        ("route-values.yaml", ["expose=both"], "expose is ingress"),
        ("ingress-values.yaml", ["trustedProxies[0]=proxy.site.example"], "not an address"),
        ("route-values.yaml", ["database.external.host="], "database.external.host"),
        ("route-values.yaml", ["route.grpcHost="], "route.grpcHost is required"),
        ("route-values.yaml", ["metrics.allow=null"], "metrics.allow is required"),
        ("route-values.yaml", ["metrics.allow={}"], 'metrics.allow: "" is not an address'),
    ],
)
def test_a_missing_site_setting_is_named(values: str, sets: list[str], message: str) -> None:
    done = _render(values, *sets)
    assert done.returncode != 0
    assert message in done.stderr


def test_an_empty_list_of_scrapers_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "no-scrapers.yaml"
    empty.write_text("metrics: {allow: []}\n")
    done = _render("route-values.yaml", "-f", str(empty))
    assert done.returncode != 0
    assert "metrics.allow is required" in done.stderr


def test_the_chart_lints_strictly() -> None:
    assert HELM is not None
    for site in SITES:
        command = [HELM, "lint", str(CHART), "--strict", "-f", str(CHART / "ci" / site)]
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
        assert done.returncode == 0, done.stdout + done.stderr


def test_a_sites_own_annotations_win_and_a_proxy_on_another_port_is_reached() -> None:
    docs = render(
        "ingress-values.yaml",
        "ingress.annotations.nginx\\.ingress\\.kubernetes\\.io/proxy-body-size=10g",
        "workers.coordinatorUrl=https://georeg.site.example:8443",
    )
    for name in ("georeg-web", "georeg-grpc"):
        notes = kind(docs, "Ingress", name)["metadata"]["annotations"]
        assert notes["nginx.ingress.kubernetes.io/proxy-body-size"] == "10g"
    cpu = args(docs, "StatefulSet", "georeg-worker-cpu")
    assert flag(cpu, "--coordinator") == "https://georeg.site.example:8443"
    serve = args(docs, "Deployment", "georeg-coordinator")
    assert flag(serve, "--schema") == "georeg_jobs"  # the CLI's own default
