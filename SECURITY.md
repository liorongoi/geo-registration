# Security

This repository is **public**. Never commit:

- imagery, height models, lidar or any data file (dataset manifests list public URLs and checksums instead);
- credentials, API keys, tokens, service-account passwords or `.env` files;
- names, addresses or details of in-house networks, Active Directory, file shares or map services.

Every pull request and every push to `main` runs gitleaks, Semgrep, pip-audit and a licence
gate (`.github/workflows/security.yml`), and CI scans both container images and the Helm
chart with Trivy (`ci.yml`). High and critical findings block the merge.

Every parser of untrusted input (vendor files, service answers, operator files, worker
reports) is a fuzz target in `tools/fuzz.py`. Each runs under Atheris every night
(`fuzz.yml`), and each PR runs a short random pass and replays every fixed crash in
`tests/fuzz-regressions/`. A new parser gets a target in the same PR.

To report a vulnerability, contact the repository owner privately rather than opening a public issue.
