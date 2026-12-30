# georeg

Geo-registration of Level-1 satellite images (WorldView, Pléiades Neo, EROS C) against a
trusted orthophoto: the app refines each image's RPC model until it meets the
mission's CE90 target (`--target-ce90`: 3, 5 or 10 m; 3 m by default).

This repository is in **Phase 0 (foundations)** of the implementation plan: tooling, quality
gates, the performance benchmark and the development benchmark data. The engine starts in
Phase 1.

## Quick start

```bash
# Python 3.12+ and uv (https://docs.astral.sh/uv/)
uv sync                       # creates .venv with the locked dependencies
uv run pre-commit install     # format, lint, type-check and data guards on commit
uv run pytest                 # unit tests
```

Installing on your own Windows PC, with no administrator: `georeg-<version>-user-setup.exe`
([what it does](docs/decision-guide.md#one-windows-pc-with-no-administrator)).
Installing on one Linux machine, with no internet: `georeg-<version>-linux-x86_64.tar`
([how](docs/linux-offline.md)).
Installing at a site: start with the one-page [decision guide](docs/decision-guide.md).
Running Windows machines (updates, the Event Log, antivirus): [Windows operations](docs/windows-operations.md).
Moving a site to another setup: [docs/migration.md](docs/migration.md).

## Web app

The coordinator serves the web app at `http://127.0.0.1:8000/` (`georeg serve`). It is a
React and TypeScript app in `web/`, built into the coordinator's package:

```bash
cd web
npm ci
npm run build      # into src/georeg/coordinator/static, served under /app/
npm run dev        # or: a live-reloading copy on :5173, using the coordinator on :8000
npm test && npm run lint && npm run typecheck && npm run format:check
```

The browser loads nothing from the internet but the map's online basemap tiles (for now);
`georeg serve --no-basemap` turns those off for an air-gapped site. An administrator adds the
site's own WMS or WMTS under **Map services**: the map can show it, and missions can take their
orthophoto from it. There an administrator can also turn on online heights: a mission that
names no DEM tiles then gets the Copernicus GLO-30 tiles under its images and the EGM2008
geoid, downloaded by the server (from AWS and cdn.proj.org) and kept. The server remembers
the services, with their passwords encrypted; without a database it keeps them in this
account's data folder (`georeg serve --state` names another).

## Performance benchmark and speed gate

```bash
uv run georeg-bench list                 # what is measured
uv run georeg-bench check                # run and compare with this machine's best; exit 1 if >10% slower
uv run georeg-bench check --update       # same, then record any new best as the baseline
```

The device is picked automatically (CUDA, then Apple MPS, then CPU) or set with
`--device` / `GEOREG_DEVICE`. See [docs/performance.md](docs/performance.md).

## Development benchmark data

Imagery is never committed. Manifests in `benchmarks/datasets/` list each file's public URL,
licence, size and SHA-256; the tool downloads in parallel, resumes, and verifies.

```bash
uv run georeg-data fetch benchmarks/datasets/devbench.toml --root ~/georeg-data
```

See [docs/benchmark-data.md](docs/benchmark-data.md).

## Layout

| Path | What |
|---|---|
| `src/georeg/compute/` | Device selection and precision policy (CUDA, MPS, CPU) |
| `src/georeg/matching/` | Matching kernels (batched phase correlation so far) |
| `src/georeg/bench/` | Benchmark harness, baselines, 10% gate, CLI |
| `src/georeg/data/` | Dataset manifests and verified downloads |
| `src/georeg/connectors/` | External sources (generic STAC API so far) |
| `src/georeg/coordinator/` | The job API, and the web app's server side |
| `web/` | The web app (React, TypeScript) |
| `benchmarks/` | Baselines per machine and dataset manifests |
| `tools/` | CI gate scripts (coverage per path, licences) |
| `docs/adr/` | Architecture decision records |

## Quality gates

Every pull request needs Lior's approval plus: ruff, mypy (strict), tests on Linux, Windows
and macOS, coverage (80% overall, 95% per file on the geometry core and parsers), gitleaks,
Semgrep, pip-audit, a licence gate and an SBOM. Engine changes also need the speed gate.
See [CONTRIBUTING.md](CONTRIBUTING.md).
