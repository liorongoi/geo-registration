# Which georeg package to install: the one-page decision guide

The runbook starts here (plan, Phase 6; SRS NFR-OPS-012). Answer three questions, install
what they point to, and let the install checks tell you whether it is ready.

## 1. Where does the coordinator run?

```
Does the site run OpenShift, and will its DevOps team host georeg there?
├── yes → the Helm chart (deploy/helm/georeg), through the site's Argo CD
│         (the runbook: install-openshift.md).
│         The coordinators, the database and the worker pools all run in the cluster.
└── no  → Is the coordinator's machine Windows or Linux?
          ├── Windows → the MSI, ROLE=coordinator (PostgreSQL comes with it)
          └── Linux   → the containers: georeg-setup-linux.py, role coordinator
                        (with a PostgreSQL or Patroni cluster of the site's own)
```

**One person, one Windows PC, no administrator?** Then skip the rest of this page: run
`georeg-<version>-user-setup.exe` ([below](#one-windows-pc-with-no-administrator)).

**One Linux machine that does everything**, for you or for several people who sign in from
their own computers? Skip it too: the offline package brings its own database, accounts and
encryption, and needs no containers or NGINX ([georeg on one Linux machine](linux-offline.md)).

There is one coordinator per site, with standbys if you want them (ADR 0013).

## 2. Which machines process images?

Each machine that processes images is a **worker**. A machine can be both: a coordinator
that also processes (one workstation, a small site) runs its workers in the same service.

How a worker reaches the queue depends on where the coordinator runs:

- **OpenShift coordinator**: through the site's NGINX (or the chart's Route), with a
  worker token. This is the only way in from outside the cluster.
- **Linux coordinator**: through the site's NGINX, with a worker token, as for OpenShift
  (NGINX passes gRPC to the coordinator's port 50051), or through its database.
- **Windows coordinator**: through its database (`DSN`, with the coordinator's
  `secrets\db.txt`). The MSI's coordinator does not serve workers through NGINX.

| The machine                    | Install                                                    |
|--------------------------------|------------------------------------------------------------|
| The coordinator itself         | nothing more on Windows (the MSI's coordinator runs workers too); on Linux, role `both` |
| A Windows machine              | the MSI with `ROLE=worker`, and `COORDINATOR=https://<georeg's host>` (OpenShift) or `DSN=georeg@<coordinator>:55433/postgres` (Windows coordinator) |
| A Linux machine                | `georeg-setup-linux.py`, role `worker`, with `--coordinator https://<georeg's host>` or `--dsn` ([Linux install](install-linux.md)) |
| OpenShift nodes                | nothing: the chart's GPU and CPU pools (`workers.gpu`, `workers.cpu`) |

A worker that goes through NGINX needs:

- **the coordinator's address**: the `https://` name users open georeg at, through the
  site's NGINX (which must pass gRPC for that name);
- **its worker token**: an administrator issues one per machine, named for the machine
  (`POST /admin/worker-tokens`);
- **the site's CA certificate**, if the machine does not trust it already.

Either way, a worker needs **the shares** (`ROOTS`). A machine that cannot see them
gives a cache size (`CACHEGB`) instead and fetches its inputs from the coordinator
(through NGINX only).

## 3. GPU or CPU?

A machine with an NVIDIA GPU runs GPU and CPU tasks; one without runs CPU tasks. A GPU
needs only its NVIDIA driver (in a container, the NVIDIA container toolkit too): the
CUDA libraries come with georeg.

## One Windows PC, with no administrator

`georeg-<version>-user-setup.exe` installs everything on one PC, for the user who runs it:
the web app, the database and the processing. It asks for a work folder, and it needs no
administrator, no service account and no internet. georeg then opens from an icon on the desktop or in the Start
menu, in a window that must stay open (minimised is fine) while it works.

It is not for a site: it serves only this PC, with no sign-in, runs only while the user is
signed in, and has no backups of its own. It processes on the CPU, as the MSI does. It
needs 64-bit Windows 10 or later and about 3 GB of disk.
[Windows operations](windows-operations.md#the-per-user-install) has the rest.

## The install checks

Each package checks, before it finishes, what the service it set up will use:

| Check            | What fails it                                                   |
|------------------|-----------------------------------------------------------------|
| The coordinator  | a malformed or unknown address; nothing answering; a certificate the machine does not trust; a server there that is not georeg; NGINX not passing gRPC; a token refused or issued for another machine |
| The GPU          | an NVIDIA GPU that CUDA cannot use (no driver, or one too old); GPU tasks asked for with no GPU |
| Each share       | a folder that is missing, not mounted, not readable, or does not answer in 10 s |
| AD (coordinator) | settings that cannot be used; the directory out of reach over LDAPS; its certificate not trusted |

Each failure says what to do. Where they run:

- **MSI**: before it changes anything. A failed check stops the install, which leaves the
  machine as it was (the reasons are in the MSI log, `msiexec /l*v`); `CHECKS=warn`
  installs anyway. Once installed, the findings are kept in
  `<data>\logs\install-check.txt`. They run as SYSTEM, so a share only the service
  account may read is checked as the computer's account. With several `COORDINATOR`s
  (standbys), one that does not answer while another does is a warning.
- **Helm chart**: each worker pod's `check` init container, before the worker starts.
  `oc logs <pod> -c check` shows the findings; `workers.checkAtStart: false` turns it off.
- **Linux containers**: `georeg-setup-linux.py` runs them in the service's own image, with
  its mounts and GPUs, before it changes anything; `--checks warn` installs anyway. The
  outcome is kept in the account's `~/.config/georeg/install-check.txt`; it runs rootless, as a site service account.
- **By hand**: give `georeg check` the service's own command and arguments:

  ```
  podman run --rm --entrypoint georeg <registry>/georeg/georeg-worker:<version> \
      check worker --coordinator https://<georeg's host> --token-file /run/secrets/token \
      --root inputs=/mnt/inputs
  georeg check serve --root inputs=/mnt/inputs --ad-config ad.json
  ```

  It exits 0 when every check passed and 2 when one failed. `georeg check --json worker
  ...` gives the findings as JSON (`--json` goes before the service's name).

Handing georeg over to the site's team: [the handover pack](handover.md).
