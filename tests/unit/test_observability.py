"""The site's metrics, logs and dashboards files (ADR 0017): they ask only for what georeg
exports, name only the site's own hosts, and keep everything on disk."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from georeg.coordinator.metrics import render
from georeg.jobs.model import QueueStats
from georeg.jobs.nodes import Node, NodeReport, WorkerState

HERE = Path(__file__).parents[2] / "deploy" / "observability"
DASHBOARD = HERE / "grafana" / "dashboards" / "georeg.json"
RULES = HERE / "prometheus" / "georeg-alerts.yml"


def exported() -> set[str]:
    """Every metric family georeg writes, from a scrape with all of them present."""
    report = NodeReport("m", "1", "cpu", 1, gpu="g", gpu_total_mb=1, gpu_used_mb=1,
                        ram_total_mb=1, ram_available_mb=1, ram_budget_mb=1,
                        disk_free_mb={"r": 1}, workers=(WorkerState("m/cpu", "cpu"),),
                        seconds_per_task={"k": 1.0})  # fmt: skip
    text = render(QueueStats({"running": 1}, {}, 0.0), [Node(report, 0.0)], wall=0, clock=0)
    return set(re.findall(r"^# TYPE (\S+) ", text, re.MULTILINE))


def expressions() -> list[str]:
    dashboard = json.loads(DASHBOARD.read_text())
    found = [t["expr"] for p in dashboard["panels"] for t in p["targets"]
             if p["datasource"]["type"] == "prometheus"]  # fmt: skip
    rules = yaml.safe_load(RULES.read_text())
    return found + [r["expr"] for g in rules["groups"] for r in g["rules"]]


def test_every_query_asks_for_a_metric_georeg_exports() -> None:
    names = exported()
    asked = {m for e in expressions() for m in re.findall(r"\bgeoreg_[a-z_]+\b", e)}
    assert asked
    assert asked <= names, asked - names


def test_the_dashboard_reads_the_provisioned_data_sources() -> None:
    sources = yaml.safe_load((HERE / "grafana/provisioning/datasources/georeg.yml").read_text())
    uids = {d["uid"] for d in sources["datasources"]}
    dashboard: dict[str, Any] = json.loads(DASHBOARD.read_text())
    used = {p["datasource"]["uid"] for p in dashboard["panels"]}
    used |= {t["datasource"]["uid"] for p in dashboard["panels"] for t in p["targets"]}
    assert used <= uids
    assert len({p["id"] for p in dashboard["panels"]}) == len(dashboard["panels"])


def test_every_alert_waits_and_says_what_is_wrong() -> None:
    for group in yaml.safe_load(RULES.read_text())["groups"]:
        for rule in group["rules"]:
            assert rule["alert"].startswith("Georeg")
            assert re.fullmatch(r"\d+m", rule["for"])
            assert rule["annotations"]["summary"]


def test_nothing_leaves_the_site_or_needs_object_storage() -> None:
    for path in sorted(p for p in HERE.rglob("*") if p.is_file()):
        text = path.read_text().lower()
        for word in ("s3", "minio", "amazonaws", "gcs", "azure", "grafana.com", "grafana.net"):
            assert not re.search(rf"\b{word}\b", text), (path.name, word)
        for host in re.findall(r"https?://([^/:\s\"']+)", text):
            assert host.endswith("site.example"), (path.name, host)
    loki = yaml.safe_load((HERE / "loki" / "loki.yml").read_text())
    assert {c["object_store"] for c in loki["schema_config"]["configs"]} == {"filesystem"}
    assert loki["analytics"]["reporting_enabled"] is False


@pytest.mark.skipif(shutil.which("promtool") is None, reason="promtool is not installed")
def test_prometheus_accepts_the_rules_and_the_config() -> None:
    promtool = shutil.which("promtool")
    assert promtool is not None
    config = str(HERE / "prometheus" / "prometheus.yml")
    for args in (["check", "rules", str(RULES)], ["check", "config", "--syntax-only", config]):
        command = [promtool, *args]
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
        assert done.returncode == 0, done.stdout + done.stderr
