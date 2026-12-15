# Metrics, logs and dashboards (ADR 0017)

Everything here runs on the site, with no internet and no object storage: Prometheus and
Loki keep their data on local disk, Grafana reads both. The images and these files ship in
the air-gapped bundle (`deploy/airgap`); start Alloy with `--disable-reporting`.

| File | What it is |
|---|---|
| `prometheus/prometheus.yml` | Scrapes each coordinator's `/metrics` (`georeg serve --metrics-port 9464 --metrics-allow <Prometheus' address>`) |
| `prometheus/georeg-alerts.yml` | Alert rules: a machine silent, a queue that waits, GPU work with no GPU worker, a full disk |
| `loki/loki.yml` | Loki as one binary, its chunks and index on local disk, 31 days kept |
| `alloy/linux.alloy` | Grafana Alloy on Linux: the georeg services' journal into Loki |
| `alloy/windows.alloy` | Grafana Alloy on Windows: the georeg services' log files and the Windows Event Log into Loki |
| `grafana/grafana.ini` | Grafana with no update checks, usage reports or news (air-gapped) |
| `grafana/provisioning/` | Grafana's data sources (Prometheus, Loki) and the dashboards folder |
| `grafana/dashboards/georeg.json` | The overview: the queue, the wait, each machine's GPU, RAM, disk and speed, and the logs |

georeg writes JSON log lines with `--log-format json` (or `GEOREG_LOG_FORMAT=json`): each
names the job, image and task it was logged in, which Alloy turns into Loki labels and
fields. The Windows services, the backup unit and the Helm chart's pods set it; set
`Environment=GEOREG_LOG_FORMAT=json` in a Linux site's own `georeg-coordinator` and
`georeg-worker` units, the names `alloy/linux.alloy` reads. Replace `prometheus.site.example`, `loki.site.example` and the coordinator
addresses with the site's own; nothing in these files names a real host.
