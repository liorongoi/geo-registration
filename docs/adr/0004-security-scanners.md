# 4. Security scanners in CI

Date: 2026-12-09 · Status: accepted

## Context

SRS NFR-AUD-001/002 require dependency scanning, SAST, secret scanning and an SBOM on every
build, with high and critical findings blocking. The plan named Trivy. In March 2026 the
`aquasecurity/trivy-action` tags were hijacked to steal CI secrets (CVE-2026-33634).

## Decision

- Secrets: gitleaks over the full history.
- SAST: Semgrep (`p/python`, `p/security-audit`, `p/secrets`); ERROR severity blocks, the rest
  is not run, to keep the scan to one pass.
- Dependencies: pip-audit against OSV on the exported runtime requirements. It blocks on any
  known vulnerability, which is stricter than the SRS.
- Licences: `tools/check_licenses.py` allow-lists runtime licences and blocks GPL, AGPL and
  non-commercial terms.
- SBOM: CycloneDX from Syft, kept as a build artifact.
- Trivy is left out until there are container images to scan (Phase 6). It will then run as a
  pinned binary with a verified checksum, not through the GitHub action.
- Third-party actions are referenced by major tag and kept current by Dependabot. Pinning
  them to commit SHAs is a follow-up.

## Consequences

pip-audit can block a merge on a low-severity advisory; the fix is to upgrade or to record an
ignore with a reason and a due date in the workflow.
