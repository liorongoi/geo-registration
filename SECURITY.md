# Security

This repository is **public**. Never commit:

- imagery, height models, lidar or any data file (dataset manifests list public URLs and checksums instead);
- credentials, API keys, tokens, service-account passwords or `.env` files;
- names, addresses or details of in-house networks, Active Directory, file shares or map services.

Every pull request and every push to `main` runs gitleaks, Semgrep, pip-audit and a licence
gate (`.github/workflows/security.yml`). High and critical findings block the merge.

To report a vulnerability, contact the repository owner privately rather than opening a public issue.
