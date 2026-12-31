# Threat model

What georeg protects, from whom, where its trust boundaries are, and what holds each one.
The independent pen test ([pen-test.md](pen-test.md)) tests these claims; each line names
the code or ADR that makes it, so a finding can be traced to the control that failed.

## What is protected

| Asset | Where | Why it matters |
|---|---|---|
| Imagery, heights, orthophotos and products | the sites' shares, under storage roots | the site's data; often sensitive |
| Jobs, results and their history | PostgreSQL (the queue's schema) | who did what, on which data |
| The audit log | PostgreSQL, hash-chained (`georeg.audit`) | evidence; tampering must show |
| Map-service credentials | PostgreSQL, sealed with AES-256-GCM, key in a file (ADR 0008) | reach into other systems |
| Sessions, MCP tokens, worker tokens | in memory / PostgreSQL as SHA-256 only | each acts as a user or a machine |
| The local administrator's password | a scrypt hash in a file | full control of the coordinator |
| The database password, the key file | the coordinator's secrets folder (0600 / admin-only ACL) | everything above |

## Who might attack

- **A user on the site network** with no georeg account, or with an ordinary one, trying
  to read others' jobs, results or files, or to act as an administrator.
- **A malicious or broken input file** (vendor metadata, RPCs, a raster, a GCP file) or a
  map service's answer, aimed at the parsers.
- **A compromised worker machine**, holding a worker token, trying to reach more than its
  own tasks.
- **An agent with an MCP token**, trying to go beyond its user's rights.
- **A local user on a coordinator or worker host**, trying to read secrets or plant files.
- **The supply chain**: a changed package, image or weight file on the way in.

Out of scope: an attacker who is already an administrator of the host, the database or the
cluster, and the site's own network, AD and share permissions.

## Trust boundaries and what holds them

| Boundary | Control | Where |
|---|---|---|
| Browser to coordinator | AD (LDAPS bind) or the local administrator (scrypt); session cookie (HttpOnly, random, kept as SHA-256), idle 30 min, max 12 h; failed sign-ins throttled | `coordinator/auth.py`, `coordinator/ldap.py` |
| | every route needs a session except the sign-in's few, matched as whole paths; a test sweeps every route | `api._SignedIn`, `tests/unit/test_auth.py` |
| | cross-site requests refused (Origin), Host checked, CSP on the web app | `api._LocalOrigin`, `TrustedHostMiddleware`, `coordinator/web.py` |
| | only the named proxies may connect when the coordinator listens beyond localhost | `api._FromProxies`, `georeg serve --trusted-proxy` |
| User to user | a user sees and acts on their own jobs, questions and results; others' jobs show anonymised; administrators alone manage connectors, nodes, tokens and settings history | `coordinator/api.py`, `tests/unit/test_auth.py` |
| Agent (MCP) to coordinator | bearer token per user (SHA-256 kept), only from `--mcp-allow` networks, the user's rights only | ADR 0009, `coordinator/mcp_server.py` |
| Worker machine to queue | gRPC with a per-machine token; a worker claims, renews and reports only its own tasks and reads only their jobs | ADR 0018, `coordinator/worker_tokens.py`, `jobs/remote.py` |
| Files named in a job | `root:relative` paths, no `..`, absolute paths or drives; resolved under the root | `jobs/storage.py` |
| Map services (outbound) | credentials sealed (ADR 0008), never sent back; restricted mode allows only the site's networks; MCP delivery only to `--mcc-allow` networks | `connectors/`, `api.Restricted`, `coordinator/delivery.py` |
| Online heights (outbound) | off until an administrator turns them on, never in restricted mode; two fixed HTTPS sites, no credentials; the geoid's SHA-256 checked, each tile opened as GeoTIFF only and checked against its square; the tile site sees which one-degree squares are asked for | `connectors/online_heights.py`, `coordinator/height_source.py` |
| Untrusted file and service parsers | every one is a fuzz target, nightly and per PR | `tools/fuzz.py`, `SECURITY.md` |
| Host secrets | Windows: admin-only ACLs, data folder ownership checked; Linux: rootless Podman, secrets 0600 under the service account; OpenShift: Kubernetes secrets, random UID | `deploy/windows.py`, `deploy/linux.py`, the chart |
| Supply chain | uv.lock and package-lock.json hashes, weights' SHA-256, images pinned by digest; Trivy, pip-audit, gitleaks, Semgrep on every PR | ADR 0004, ADR 0019, `deploy/airgap/` |
| georeg's own accounts (no AD) | scrypt hashes, 0600; administrators alone add, change and remove them; a change or removal ends the user's sessions, a new password or a removal also their MCP tokens; failed tries held up as at sign-in; beyond localhost only with TLS | ADR 0022, `coordinator/accounts.py`, `tests/unit/test_accounts.py` |
| Audit | every change and every refusal logged; hash chain verifiable (`georeg audit-verify`); migration keeps it intact | `georeg/audit.py`, `georeg/migrate.py` |

## Known gaps and accepted risks

- An air-gapped image build takes the base image's Debian packages as mirrored (no apt):
  mirror fresh base images with each build kit and scan the images (`deploy/airgap/README.md`).
- The coordinator trusts the site's NGINX for TLS. Traffic between NGINX and the
  coordinator is plain HTTP on the site network, limited to the named proxies.
- Network Service (the Windows default account) can write the data folders, as can other
  services running as Network Service. Sites that need separation give `SERVICEACCOUNT`.
- The per-user Windows install (ADR 0020) has no sign-in: any user signed in to the same PC
  can reach its page on localhost and act as its owner. It is for one person's own PC. Its
  programs are in the user's profile, so what runs as that user can change them; another
  install folder has whatever access its place gives (`C:\georeg`: every user's).
  They can also make its file window open on the owner's screen, but only the owner's pick
  there adds a folder (`own_folders.py`), and only one window opens at a time.
- The offline Linux package (ADR 0021), when it is for one machine only, has no sign-in
  either: anyone with an account on the machine can reach its page on localhost and act
  through its service account. Opened to other computers (ADR 0022), it has sign-in and TLS,
  with no proxy in front: a flood of requests is the site's network's to hold off. With its
  own self-signed certificate, users who click past the browser's warning without comparing
  the fingerprint can be deceived by a machine in between. Its
  PostgreSQL carries OpenSSL 1.1 (out of support), with TLS off and on no port: only a Unix
  socket in the data folder, which no other account may enter.
- The storage roots' own share permissions are the site's: georeg reads and writes what
  its service account can.
