# 13. Standby coordinators, and failover of the coordinator and its database

Date: 2026-12-15 · Status: proposed

## Context

The Phase 5 plan (row 6) asks for several coordinators, one leading through a PostgreSQL
lock and the others taking over within seconds, with no lost queued or running jobs
(SRS NFR-OPS-002, NFR-OPS-003); database failover on Linux with Patroni (the plan's
default, Lior's question 2); on Windows, a method chosen by a one-week spike and written up
as an ADR.

A coordinator holds almost nothing of its own. The queue, leases, settings, libraries,
tokens, worker machines and audit log are in PostgreSQL; a worker's lease is renewed by
whichever coordinator it reaches. Only two loops must run in one place: the watch-folder
scans and the deliveries to MCP targets.

## Decision

- **Every coordinator serves.** All of a site's coordinators serve the web app, the API and
  the workers' gRPC calls; the site's NGINX sends users to any that is up (`/health` says
  `leader` or `standby`, both able to serve).
- **One leads the background work.** The coordinator holding a session-level advisory lock
  (class 7313, keyed by the queue's schema) runs the watch-folder scans and the MCP
  deliveries (`georeg.coordinator.leader`). The others try for the lock every second; the
  first to get it once the leader is gone starts them. The lock is held by a database
  session of its own, with the server's TCP keepalives set to give up on a silent leader
  after about 11 s. The leader checks that it still holds the lock every second, with a
  5 s limit on each call, so a leader cut off from the database steps down before the
  server lets the lock go. A round already under way stops at its next item: a
  watch scan at its next file, and a delivery is claimed in its store before it is sent,
  so two senders never send one. A new leader's first scan of a folder takes nothing (a
  file must look the same in two scans), which gives the old leader's last file time. A leader that stops or
  crashes closes its session, and a standby leads within a second or two (the drill: well
  under 5 s).
- **Workers know every coordinator.** `georeg worker --coordinator URL` is repeatable. A
  call that finds its coordinator unreachable goes to the next, and the worker stays
  there. A call that ran out of time (a coordinator gone silent) is not repeated, since it
  may have been carried out, but the worker's next call goes to the next coordinator. A
  coordinator that goes between taking a call and answering makes the worker repeat it on
  the next: a second claim leaves the first task until its lease runs out (then it is
  queued again), and a repeated report or file write changes nothing. Behind one NGINX address with several coordinators upstream,
  one `--coordinator` is enough.
- **Nothing about a job is lost.** Queued jobs are rows; a running task's lease is renewed
  through the standby, and the task completes there. The drill test
  (`tests/contract/test_failover.py`) runs it: two coordinators on one database, a worker
  holding a task through the leader, the leader crashing (its service and its session cut),
  the standby taking the lead, and the worker renewing, completing and running the job's
  other tasks through it, to a job that is done.
- **Database failover on Linux: Patroni**, with its own etcd (3 hosts) and HAProxy on each
  coordinator host sending `127.0.0.1:5000` to the current primary
  (`deploy/linux/patroni/`). Synchronous replication, so a committed change is on two hosts
  and a failover loses none. A coordinator's connections to the old primary are cut;
  each store opens a new connection at its next call, so a request in flight at that
  moment fails once and the next succeeds. Workers retry their next call anyway.
- **Database failover on Windows: open.** The plan's one-week spike needs Windows hosts,
  which this container does not have. The options it would compare, for Lior:
  1. A PostgreSQL streaming replica on a second Windows host, promoted by a georeg command
     an operator runs (`pg_ctl promote`), with the coordinators' DSN on a DNS name moved
     to it. Simple, no extra software; failover is manual (minutes, not seconds).
  2. Windows Server Failover Clustering with PostgreSQL as a clustered service on shared
     storage (a cluster disk). Automatic, but needs WSFC and shared storage, and a site's
     IT to run it.
  3. Patroni on Windows. Patroni runs there but is not supported there, and etcd needs
     three hosts.
  4. The database on two or three small Linux VMs with Patroni, while the coordinators
     and workers stay on Windows. Automatic and the same as Linux sites, at the cost of
     Linux VMs on a Windows site.

## Consequences

- Sign-in sessions are kept in each coordinator's memory: a user whose coordinator goes
  signs in again on the next one. Their jobs are not affected.
- The image-search downloads a coordinator is running when it goes are not resumed
  elsewhere; the user starts them again.
- The node report and audit log name no coordinator, so they read the same after a
  failover.
- The Windows database failover stays open until Lior chooses, or the spike runs on the
  site's Windows hosts.
