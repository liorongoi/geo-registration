# 21. An offline package for one Linux machine

Date: 2026-12-29 · Status: proposed

## Context

On Linux georeg came only as containers (`georeg-setup-linux.py`): they need Podman, an
image registry, a PostgreSQL of the site's own and an NGINX. Lior asked (29 Dec) for a full
Linux installation script with a prerequisites check, a full offline install and an
uninstall, of the newest version, to download.

## Decision

- **A native package, not containers**, read from "full": one tar that needs nothing on the
  machine but systemd and libraries every server has. It is the Linux counterpart of the
  Windows installers (ADR 0007, 0020). The containers stay the way for sites.
- **Three scripts** in `packaging/linux`: `check.sh` changes nothing and says what to fix;
  `install.sh` runs it first; `uninstall.sh` keeps the data unless `--purge`.
- **`build.sh` does the downloading**, on a connected machine: CPython 3.12
  (python-build-standalone), the packages of `uv.lock` by hash, the web app, the matcher
  weights and PostgreSQL 16 by SHA-256. CI runs it and keeps the tar as an artifact.
- **CUDA is included**: the locked Linux PyTorch carries it, so one package serves machines
  with and without a GPU. That is most of its size.
- **glibc 2.28 or later** (Red Hat 8): uv picks wheels for that platform, and the build fails
  if anything in the bundle needs a newer symbol.
- **As root or not, by who runs it.** Root: `/opt/georeg`, `/var/lib/georeg`, system services
  under a `georeg` account. Anyone else: folders under `~/.local`, the user's own systemd.
- **The units hold no settings.** They start `georeg.deploy.linux_native`, which reads the
  port and folders from `server.json` and becomes PostgreSQL or `georeg serve`.
- **An upgrade is unpacked beside the old programs** and swapped in only after it has been
  tested as the service's account. A failure before the services start puts the old ones back.
- **PostgreSQL is Zonky's build** from Maven Central: one pinned file that runs on glibc 2.25.
  The fuller build we tried (theseus-rs) needs glibc 2.36, which Red Hat 9 lacks.
- **Only 127.0.0.1**, with no sign-in, as on Windows (threat model). ADR 0022 adds a choice.
- **The database is on a Unix socket** in the closed data folder, on no port. On a port, another
  local account could listen in its place while it is stopped, ask for the password in clear
  text and be sent it (pg8000 answers such a request).
- **The port is asked for** (Lior, 30 Dec): `install.sh` lists the free ones of the Windows
  setup's list, and another can be typed. `--port` or `--yes` skips the question.
- **Never the processor alone beside an NVIDIA GPU** (Lior, 30 Dec: the server has an L40S).
  Without a working driver it does not install. Before each start the service makes the
  driver's device files, as root, and tests CUDA: if that fails it does not start and tries
  again. This is a drop-in beside the unit, `georeg.service.d/gpu.conf`.

## Consequences

- The tar is over 3 GB, and about 6.5 GB installed. A GitHub release takes 2 GB a file, so it
  is an Actions artifact, kept 30 days.
- Other computers reach it only through an SSH tunnel. Worker machines need the containers.
  (Several users with sign-in: ADR 0022.)
- Zonky's PostgreSQL has only `initdb`, `pg_ctl` and `postgres`: `georeg backup` needs
  `pg_basebackup`, which it lacks. A backup is a copy of the data folder while georeg is stopped.
- It carries OpenSSL 1.1, which gets no more fixes. PostgreSQL listens on no port and
  TLS is off, but a site's scanner will name it.
- SELinux has not been tried: the installer runs `restorecon`, and CI's containers have no
  SELinux. Nor has a real NVIDIA GPU: only the refusal, with a made-up PCI device.
