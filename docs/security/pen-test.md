# Pen test: scope and rules

The Phase 6 gate needs an independent pen test with no open high or critical findings.
It runs at the site, on the site's hardware, by a tester the site chooses. This page is
the brief to hand them, with the [threat model](threat-model.md).

## The system under test

One site install as the pilot will run it, at the release candidate's version:

- the coordinator, behind the site's NGINX, with AD sign-in and the restricted mode if
  the site uses it;
- at least one worker through the coordinator (gRPC, worker token) and one through the
  database, if the site uses both;
- the setup the site will run: the Windows MSI, the Linux containers or OpenShift.

## In scope

| Area | What to try |
|---|---|
| Sign-in and sessions | AD and local administrator sign-in, throttling, session fixation, expiry, cookie flags, logout |
| Authorisation | one user reaching another's jobs, results, questions, AOIs; a user doing an administrator's actions (connectors, nodes, tokens, settings history); IDs guessed or swapped |
| Web app | XSS (job names, AOI names, GCP labels, messages, map-service answers), CSRF, CSP, clickjacking |
| Files | path traversal through storage roots, mission files, downloads, browse; symlinks inside a root |
| Parsers | vendor metadata, RPC files, GCP files, rasters (GDAL), map-service answers: malformed and oversized input |
| MCP | token theft or reuse, access from outside `--mcp-allow`, going beyond the token's user |
| Workers | a worker token used for another machine's tasks or other jobs; gRPC without TLS where TLS is expected |
| Outbound | SSRF through saved connections or delivery targets; restricted mode's network limits |
| Hosts | secrets' file permissions; a non-administrator planting files in the data folders; the services' accounts |
| OpenShift | the chart's pods as the restricted SCC runs them; network policies; secrets |

## Out of scope

- Denial of service and load (the soak and load tests cover capacity).
- The site's AD, NGINX, shares, network and OpenShift platform themselves.
- Social engineering and physical access.

## Rules of engagement

- Test on the pilot install before it takes real work, or on a copy of it. Never against
  production data. Take a backup first (`georeg backup`).
- The site is air-gapped: the tester's tools come in through the site's own process.
- Accounts: two ordinary AD users and one AD administrator for the test, removed after.
  The local administrator's password stays with the site.
- Report findings with a severity (CVSS 3.1 or 4.0), steps to reproduce, and the
  affected version. Send them privately (SECURITY.md), not in a public issue.

## Our own pass before the test

What the project checks itself, so the tester's time goes to what tools cannot find:

- Every PR: gitleaks, Semgrep, pip-audit, the licence gate, Trivy on both images and the
  chart (high and critical block the merge); every parser fuzzed briefly, and nightly.
- A sweep of every API route without a session (`tests/unit/test_auth.py`): each answers
  401 but the sign-in's few. It found that the open paths were matched by prefix, so a
  route added later under `/me…`, `/login…` or `/health…` would have been open; they are
  now whole paths.
- `/code-review` and `/security-review` on every PR.

## After the test

Each high or critical finding gets a fix in a PR with a test that reproduces it, then a
retest. The gate review lists every finding, its severity and its state.
