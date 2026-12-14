# 7. The Windows MSI: an offline bundle, services registered by Windows Installer

Date: 2026-12-13 · Status: proposed

## Context

The plan's Phase 2 asks for Windows server packaging: the API, the scheduler and the workers
run as native Windows services, with PostgreSQL as a Windows service, in a signed installer,
and no containers on Windows. Sites may be air-gapped, so a site downloads nothing. Lior
chose (13 Dec) an MSI, so IT can push it by Group Policy or SCCM and upgrade it in place, and
services that run under an AD service account given at install (for Kerberos access to the
NFS share), with Network Service when none is given.

## Decision

- **WiX v6** builds one MSI from a staged folder (`packaging/windows/build.ps1`):
  - a relocatable CPython 3.12 (python-build-standalone, through `uv python install`);
  - the packages in `uv.lock`, installed with `--require-hashes`;
  - georeg's wheel with the built web app;
  - the matcher weights (`weights.toml`);
  - PostgreSQL 16 and WinSW 2.12 (`packaging/windows/downloads.toml`).
  Every download is checked against a pinned SHA-256.
- **Windows Installer registers the services** (`ServiceInstall`), with the account and its
  password as MSI properties. The password property is hidden: it is not logged and goes
  to Windows only. `georeg-postgres` is `pg_ctl runservice` on `127.0.0.1:55433`.
  `georeg-coordinator` (`georeg serve --workers auto`) and `georeg-worker` are WinSW
  wrappers, chosen by `ROLE=coordinator|worker`.
- **A set-up step** (`georeg setup-windows`, a deferred custom action run as SYSTEM before
  the services start) does what an MSI cannot:
  - gives an AD account the right to log on as a service;
  - makes a random database password in `%ProgramData%\georeg\secrets\db.txt`, readable
    only by SYSTEM, Administrators and the service account;
  - initialises PostgreSQL's data folder with SCRAM authentication;
  - writes the services' WinSW configurations.
  A rerun keeps the data and the password, so an upgrade is the same command.
- **Uninstall keeps the site's data** (`%ProgramData%\georeg`): the queue, the audit log and
  the libraries are records the site keeps.
- **Signing** happens when a certificate is given (`-CertFile`, with the password in an
  environment variable, imported to the store so that it is never on a command line). CI
  signs when the repository holds the secrets; otherwise it builds unsigned and says so.
- **CI** (`windows-package.yml`) builds, installs with `msiexec /qn`, checks that the
  services and the API come up, checks that the audit log in the installed database
  verifies and that the secrets folder is closed, then uninstalls.

## Consequences

- The MSI is large, about 1 GB, mostly PyTorch. It is CPU PyTorch: the Windows VMs have no
  GPU. A CUDA build waits for a Windows GPU node.
- PostGIS is not bundled: nothing uses it yet. It is added when the AOI library moves to
  geometry in the database.
- WinSW 2.12 is the last stable release. Version 3 is still in alpha.
- The API listens on 127.0.0.1 until AD sign-in (Phase 3). Other machines then reach it
  through the organisation's own NGINX: the MSI installs no web server, and none is to be
  bundled (Lior, 13 Dec: sites may not install their own).
- `ROLE=worker` is ready, but a worker on another machine needs the coordinator's PostgreSQL
  opened to it, with TLS and a firewall rule. That comes with the multi-node work in Phase 5.
  Until then, one machine runs the coordinator and its workers.
