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
               "-f", str(CHART / "ci" / values)]  # fmt: skip
    for s in sets:
        command += ["--set", s]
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


def args(docs: list[dict[str, Any]], k: str, name: str) -> list[str]:
    return [
        str(a) for a in kind(docs, k, name)["spec"]["template"]["spec"]["containers"][0]["args"]
    ]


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
    assert serve[serve.index("--trusted-proxy") + 1] == "10.128.0.0/14"
    assert serve[serve.index("--public-host") + 1] == "georeg.site.example"
    assert serve[serve.index("--dsn") + 1] == "georeg@georeg-db-rw:5432/georeg"
    assert "--worker-tls-cert" not in serve  # NGINX ends TLS
    assert {"--root", "inputs=/mnt/inputs", "height=/mnt/height"} <= set(serve)

    gpu = args(docs, "StatefulSet", "georeg-worker-gpu")
    assert gpu[gpu.index("--coordinator") + 1] == "https://georeg.site.example"
    assert gpu[gpu.index("--token-file") + 1] == "/var/run/georeg/tokens/$(POD_NAME)"
    assert gpu[gpu.index("--resource") + 1] == "gpu"
    assert "--dsn" not in gpu  # a worker has no database login
    limits = kind(docs, "StatefulSet", "georeg-worker-gpu")["spec"]["template"]["spec"][
        "containers"][0]["resources"]["limits"]  # fmt: skip
    assert limits["nvidia.com/gpu"] == 2
    image = kind(docs, "StatefulSet", "georeg-worker-gpu")["spec"]["template"]["spec"][
        "containers"][0]["image"]  # fmt: skip
    assert image == "registry.site.example:5000/georeg/georeg-worker:0.0.1"


def test_an_openshift_site_without_nginx_uses_routes_and_the_coordinators_own_tls() -> None:
    docs = render("route-values.yaml")
    assert not [d for d in docs if d["kind"] == "Ingress"]
    web, grpc = kind(docs, "Route", "georeg-web"), kind(docs, "Route", "georeg-grpc")
    assert web["spec"]["tls"]["termination"] == "edge"
    assert web["spec"]["tls"]["externalCertificate"] == {"name": "georeg-tls"}
    assert "key" not in web["spec"]["tls"]  # the private key stays in its Secret
    assert grpc["spec"]["tls"] == {"termination": "passthrough"}
    serve = args(docs, "Deployment", "georeg-coordinator")
    assert serve[serve.index("--worker-tls-cert") + 1] == "/var/run/georeg/tls/tls.crt"
    tls = next(v for v in kind(docs, "Deployment", "georeg-coordinator")["spec"]["template"][
        "spec"]["volumes"] if v["name"] == "tls")  # fmt: skip
    assert tls["secret"]["secretName"] == "georeg-workers-tls"  # the gRPC host's own
    assert "inputs=/mnt/inputs" in serve  # the coordinators serve the files the workers fetch
    assert serve[serve.index("--dsn") + 1] == "georeg@pg.site.example:5432/georeg"
    assert not [d for d in docs if d["kind"] == "Cluster"]
    cpu = args(docs, "StatefulSet", "georeg-worker-cpu")
    assert cpu[cpu.index("--coordinator") + 1] == "https://georeg-workers.apps.site.example"
    assert cpu[cpu.index("--cache-gb") + 1] == "200"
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
        ("route-values.yaml", ["ingress.enabled=true"], "turn on one of"),
        ("ingress-values.yaml", ["trustedProxies[0]=proxy.site.example"], "not an address"),
        ("route-values.yaml", ["database.external.host="], "database.external.host"),
        ("route-values.yaml", ["route.grpcHost="], "route.grpcHost is required"),
    ],
)
def test_a_missing_site_setting_is_named(values: str, sets: list[str], message: str) -> None:
    done = _render(values, *sets)
    assert done.returncode != 0
    assert message in done.stderr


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
    assert cpu[cpu.index("--coordinator") + 1] == "https://georeg.site.example:8443"
    serve = args(docs, "Deployment", "georeg-coordinator")
    assert serve[serve.index("--schema") + 1] == "georeg_jobs"  # the CLI's own default
