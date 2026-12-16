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


#: The cluster's APIs beyond Kubernetes' own: the Prometheus operator's and KEDA's.
APIS = ("monitoring.coreos.com/v1/ServiceMonitor", "keda.sh/v1alpha1/ScaledObject")


def _render(
    values: str, *sets: str, apis: tuple[str, ...] = APIS
) -> subprocess.CompletedProcess[str]:
    assert HELM is not None
    command = [HELM, "template", "georeg", str(CHART), "-n", "georeg", "--kube-version", "1.30.0",
               "-f", str(CHART / "ci" / values)]  # fmt: skip
    for api in apis:
        command += ["--api-versions", api]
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
        for c in pod["containers"] + pod.get("initContainers", []):
            sc = c["securityContext"]
            assert sc["allowPrivilegeEscalation"] is False
            assert sc["capabilities"] == {"drop": ["ALL"]}
            assert sc["readOnlyRootFilesystem"] is True
            assert "runAsUser" not in sc
        for v in pod.get("volumes", []):
            assert set(v) - {"name"} <= RESTRICTED_VOLUMES, v


@pytest.mark.parametrize("site", SITES)
def test_every_pod_declares_its_memory(site: str) -> None:
    """Clusters whose quota or LimitRange asks every pod for a memory limit take each
    one: the chart's own containers, the helm test, and the database's (the operator
    gives the Cluster's resources to its instances and jobs)."""
    docs = render(site)
    for pod in pods(docs):
        for c in pod["containers"] + pod.get("initContainers", []):
            assert c["resources"]["limits"]["memory"], c["name"]
            assert c["resources"]["requests"]["memory"], c["name"]
    clusters = [d["spec"]["resources"] for d in docs if d["kind"] == "Cluster"]
    assert len(clusters) == (site == "ingress-values.yaml")  # the route site's is outside
    for database in clusters:
        assert database["limits"]["memory"]
        assert database["requests"]["memory"]
    assert all("cpu" not in r["resources"].get("limits", {})
               for pod in pods(docs) for r in pod["containers"])  # fmt: skip


@pytest.mark.parametrize("site", SITES)
def test_nothing_points_at_the_internet_or_object_storage(site: str) -> None:
    text = _render(site).stdout.lower()
    for word in ("s3", "amazonaws", "minio", "docker.io", "ghcr.io", "quay.io"):
        assert word not in text, word
    # Every address is the pod's own or the site's.
    for host in re.findall(r"https?://([^/:'\"\s]+)", text):
        assert host == "127.0.0.1" or host.endswith((".site.example", ".svc.cluster.local")), host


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
    tag = yaml.safe_load((CHART / "Chart.yaml").read_text())["appVersion"]  # image.tag unset
    assert worker["image"] == f"registry.site.example:5000/georeg/georeg-worker:{tag}"


@pytest.mark.parametrize("site", SITES)
def test_each_worker_pod_runs_the_install_checks_first(site: str) -> None:
    docs = render(site)
    pools = [d["metadata"]["name"] for d in docs
             if d["kind"] == "StatefulSet" and "-worker-" in d["metadata"]["name"]]  # fmt: skip
    assert pools
    for pool in pools:
        spec = pod(docs, "StatefulSet", pool)
        (check,) = spec["initContainers"]
        worker = spec["containers"][0]
        assert check["command"] == ["georeg", "check", "worker"]
        assert check["args"] == worker["args"]  # what the worker will use, checked
        assert check["volumeMounts"] == worker["volumeMounts"]
        assert check["resources"] == worker["resources"]  # the GPU too, to find its driver
        assert check["image"] == worker["image"]
        assert {"name": "POD_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}} in (
            check["env"])  # fmt: skip
    off = render(site, "workers.checkAtStart=false")
    assert "initContainers" not in pod(off, "StatefulSet", pools[0])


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
        ("route-values.yaml", ["metrics.enabled=false"], "autoscaling needs metrics.enabled"),
        ("route-values.yaml", ["metrics.serviceMonitor=false"], "metrics.serviceMonitor"),
        ("route-values.yaml", ["autoscaling.cpu.minReplicas=7"], "minReplicas <= maxReplicas"),
        ("route-values.yaml", ["autoscaling.cpu.maxReplicas=0"], "maxReplicas >= 1"),
        ("route-values.yaml", ["autoscaling.cpu.tasksPerPod=0"], "tasksPerPod must be 1"),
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


def test_the_registry_is_the_sites_own_and_required() -> None:
    done = _render("ingress-values.yaml", "image.registry=")
    assert done.returncode != 0
    assert "image.registry is required" in done.stderr
    docs = render("route-values.yaml", "image.registry=mirror.example/team/georeg/")
    assert {c["image"].rsplit(":", 1)[0] for p in pods(docs) for c in p["containers"]} == {
        "mirror.example/team/georeg/georeg-coordinator",
        "mirror.example/team/georeg/georeg-worker",
    }


def test_kueue_admits_the_worker_pools_where_the_site_runs_it() -> None:
    docs = render("ingress-values.yaml", "kueue.enabled=true", "kueue.queueName=georeg-gpu")
    sets = [d for d in docs if d["kind"] == "StatefulSet"]
    assert sets
    assert {d["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] for d in sets} == {"georeg-gpu"}
    plain = render("ingress-values.yaml")
    assert not any("kueue.x-k8s.io/queue-name" in d["metadata"]["labels"]
                   for d in plain if d["kind"] == "StatefulSet")  # fmt: skip
    done = _render("ingress-values.yaml", "kueue.enabled=true")
    assert "kueue.queueName is required" in done.stderr
    done = _render("route-values.yaml", "kueue.enabled=true", "kueue.queueName=q")
    assert done.returncode != 0
    assert "Kueue and autoscaling together" in done.stderr


def test_the_chart_lints_strictly() -> None:
    assert HELM is not None
    for site in SITES:
        # Lint has no --api-versions, so no cluster has KEDA there: the scaling is rendered
        # by the other tests.
        command = [HELM, "lint", str(CHART), "--strict", "-f", str(CHART / "ci" / site),
                   "--set", "autoscaling.enabled=false"]  # fmt: skip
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


def test_keda_scales_each_pool_on_its_own_queue_down_to_no_pods() -> None:
    docs = render("route-values.yaml", "workers.gpu.enabled=true")
    for pool, most, per_pod, counted in (("cpu", 6, "4", "cpu"),
                                         ("gpu", 4, "2", "gpu|gpu-preferred")):  # fmt: skip
        scaled = kind(docs, "ScaledObject", f"georeg-worker-{pool}")["spec"]
        assert scaled["scaleTargetRef"] == {"apiVersion": "apps/v1", "kind": "StatefulSet",
                                            "name": f"georeg-worker-{pool}"}  # fmt: skip
        assert (scaled["minReplicaCount"], scaled["maxReplicaCount"]) == (0, most)
        (trigger,) = scaled["triggers"]
        meta = trigger["metadata"]
        assert meta["namespace"] == "georeg"  # Thanos' tenancy port needs it
        # Each coordinator reports the same counts: the highest of each series, summed.
        assert meta["query"] == (
            f'sum(max by (state, resource) (georeg_tasks{{namespace="georeg",'
            f'job="georeg-coordinator",resource=~"{counted}"}}))'
        )
        assert (meta["threshold"], meta["activationThreshold"]) == (per_pod, "0")
        assert meta["authModes"] == "bearer"
        assert trigger["authenticationRef"] == {"name": "georeg-metrics-reader"}
        # KEDA owns the replicas: an upgrade does not set them back.
        assert "replicas" not in kind(docs, "StatefulSet", f"georeg-worker-{pool}")["spec"]
    auth = kind(docs, "TriggerAuthentication", "georeg-metrics-reader")["spec"]
    assert {r["parameter"] for r in auth["secretTargetRef"]} == {"bearerToken", "ca"}
    token = kind(docs, "Secret", "georeg-metrics-reader-token")
    assert token["type"] == "kubernetes.io/service-account-token"
    binding = kind(docs, "RoleBinding", "georeg-metrics-reader")
    assert binding["subjects"][0]["name"] == "georeg-metrics-reader"
    assert kind(docs, "ServiceAccount", "georeg-metrics-reader")[
        "automountServiceAccountToken"] is False  # fmt: skip


def test_without_gpu_workers_the_cpu_pool_scales_for_gpu_preferred_tasks() -> None:
    (trigger,) = kind(render("route-values.yaml"), "ScaledObject", "georeg-worker-cpu")[
        "spec"]["triggers"]  # fmt: skip
    assert 'resource=~"cpu|gpu-preferred"' in trigger["metadata"]["query"]


def test_keda_can_read_a_prometheus_of_the_sites_own() -> None:
    docs = render("route-values.yaml", "autoscaling.prometheus.authentication=none")
    (trigger,) = kind(docs, "ScaledObject", "georeg-worker-cpu")["spec"]["triggers"]
    assert "authModes" not in trigger["metadata"]
    assert "authenticationRef" not in trigger
    assert not [d for d in docs if d["kind"] in {"TriggerAuthentication", "ServiceAccount"}]
    docs = render("route-values.yaml", "autoscaling.prometheus.authentication=site-thanos",
                  "autoscaling.prometheus.authModes=basic")  # fmt: skip
    (trigger,) = kind(docs, "ScaledObject", "georeg-worker-cpu")["spec"]["triggers"]
    assert trigger["authenticationRef"] == {"name": "site-thanos"}
    assert trigger["metadata"]["authModes"] == "basic"
    assert not [d for d in docs if d["kind"] == "TriggerAuthentication"]


def test_without_keda_the_workers_keep_their_replicas() -> None:
    docs = render("ingress-values.yaml")
    assert not [d for d in docs if d["kind"] == "ScaledObject"]
    assert kind(docs, "StatefulSet", "georeg-worker-cpu")["spec"]["replicas"] == 2


def test_scaling_where_the_cluster_has_no_keda_is_refused() -> None:
    done = _render("route-values.yaml", apis=APIS[:1])
    assert done.returncode != 0
    assert "autoscaling needs KEDA" in done.stderr
