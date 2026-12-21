# 8. Map-service credentials sealed with a key kept outside the database

Date: 2026-12-14 · Status: proposed

## Context

SRS FR-CON-006 says connector credentials are stored encrypted at rest, never shown after
entry, and never written to logs, reports, MCP answers or exported URLs. Saved connections
live in the queue's PostgreSQL database, beside the AOI and GCP libraries. That database is
backed up and, from Phase 5, replicated. A copy of it must not be enough to read a password.

## Decision

- Every secret in a saved connection is sealed with AES-256-GCM (`cryptography`, Apache-2.0
  or BSD). Secrets are the password, the token, the OAuth client secret and every add-on
  value, since add-ons often carry an API key.
- Each sealed value is bound to its connection and field as associated data. A value
  copied to another row or field does not open.
- The 32-byte key is kept in its own file, readable by the coordinator's account only.
  `georeg serve --secret-key-file` names it, and the file is created on first use.
  - The Windows MSI creates the key at set-up in `secrets\`, beside the database password.
  - On OpenShift (Phase 5) the key will come from a Kubernetes secret.
- Secrets are never sent back. The API shows each one as `**********`, and sending that
  value back on a change keeps the stored secret, so a connection can be edited without
  typing its password again.

## Consequences

- Losing the key loses the stored secrets, but not the connections. An administrator then
  enters the passwords again; the API says so in plain words.
- The key must be backed up apart from the database.
- Without `--secret-key-file`, a coordinator on PostgreSQL keeps connections in memory and
  warns at start-up. Existing installs keep working until the key file is given.
- A coordinator without a database keeps the connections and the settings in a small file
  of its own (`--state`; Lior, 22 Dec: map services are remembered). Their secrets are
  sealed the same way, with a key that is by default in the same folder, readable by that
  account only (on Windows as the folder's permissions say; the default one is private): a copy of the whole folder can read them, a copy of the file alone cannot.
