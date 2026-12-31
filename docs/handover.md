# Handover pack

What a site's team gets when georeg is handed over to them, and where each part is. Every
document here is in the release's source (the git bundle in the air-gapped bundle), so the
pack needs no internet.

## Start here

1. [The decision guide](decision-guide.md): which package to install, for the coordinator
   and for each machine that processes images.
2. The install guide for that setup:
   - OpenShift: [install-openshift.md](install-openshift.md), with the chart
     (deploy/helm/georeg) and Argo CD (deploy/argocd/README.md);
   - Windows: the MSI, and [windows-operations.md](windows-operations.md);
   - Linux: [install-linux.md](install-linux.md), or [linux-offline.md](linux-offline.md) for
     one machine that does everything, with no containers.
3. The install checks (`georeg check`): they name what to fix (the coordinator's address,
   the GPU driver, a share).

## The air-gapped release

- [deploy/airgap/README.md](../deploy/airgap/README.md): what the bundle carries, how to
  mirror it into the site's registry, and how to build the images inside from the build
  kit.
- Check the bundle and the kit with `sha256sum -c SHA256SUMS` when they arrive.

## Running it

| Need | Where |
|---|---|
| Day-to-day tasks, failover and restore drills | the install guide for the setup (above) |
| Windows updates, drain, Event Log, Defender exclusions | [windows-operations.md](windows-operations.md) |
| Moving the site to another setup | [migration.md](migration.md) (`georeg migrate`) |
| Dashboards, alerts and log collection | deploy/observability/README.md |
| Linux database high availability | deploy/linux/patroni |
| Performance figures and the benchmark | [performance.md](performance.md) |
| Why it is built the way it is | [the ADRs](adr/) |

## Security

- [SECURITY.md](../SECURITY.md): what the project's CI scans on every change, and the
  fuzzing.
- [security/threat-model.md](security/threat-model.md): the trust boundaries and the
  accepted risks.
- [security/pen-test.md](security/pen-test.md): the brief for the site's independent pen
  test.
- The audit log is a hash chain: `georeg audit-verify` checks it.

## What the site keeps outside georeg

- **The secret key** (`secret.key`, 64 hex digits). It seals the saved map-service
  passwords. Without it, a restored database cannot open them. Keep a copy apart from the
  database's backups.
- **The local administrator's password**, and who may sign in as an AD administrator.
- **The worker tokens' list**: which machine holds which token. Remove a machine's token
  when the machine leaves (`DELETE /admin/worker-tokens/<id>`).
- **The backups**, and the date of the last restore drill.

## Acceptance

[phase6-gate.md](phase6-gate.md) says how to run the Phase 6 gate on the site's own
hardware. Each step prints a report, and the site's numbers from those runs are the
acceptance record. [pilot.md](pilot.md) is the pilot's runbook, step by step, with the
sign-off table. The drills in the install guides (failover, restore) and in
[migration.md](migration.md) (both ways) go with them.
