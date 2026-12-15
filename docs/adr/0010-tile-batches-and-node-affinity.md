# 10. Tile batches any worker runs, and an image's tasks kept to one machine

Date: 2026-12-15 · Status: accepted

## Context

The Phase 5 plan (row 3, accepted by Lior on 14 Dec 2026) asks for each image's matching to
be split into tile-batch tasks that any worker can run, sized by that worker's measured
speed, then joined for one adjustment per image. It also asks that an image's tiles prefer
one node, and that a task running far longer than expected be run again on a faster free
worker.

## Decision

- **Batches.** The coordinator splits each image's tiles into `--match-batches` contiguous,
  nearly equal batches (`match` stage). A fast worker finishes its batch sooner and claims
  the next, so the work each worker does follows its speed without a claim of several tasks.
  The coordinator recommended this on 15 Dec, and it stands until Lior answers otherwise.
  `register` joins the batches in tile order: the same tie points, so the same fit, as one
  task over every tile.
- **Affinity.** Within a job, and never ahead of an earlier job, a worker claims first from
  an image its machine started, then from an image no machine has started, then from the
  others. A machine is the worker name's part before `/`. The machine is noted on the
  image's first claim and forgotten when a task it held there is queued again (its lease
  ran out, or the task failed: the machine may be gone or unfit) or the job is re-run. So each machine works through its own images, and a machine with
  nothing of its own left helps the others.
- **Stragglers.** A stage may allow its tasks to run twice (`StageSpec.spare`), when
  either copy's output is the same: the `match` stage does, since a batch's tie points are
  written whole under one name. Once two of an image's tasks in such a stage have finished,
  a task that has run 3 times their median, and at least 30 s, is given to a worker on
  another machine that has nothing ready to claim. Both copies run; the first to report
  completes the task, and the other learns at its next renewal that the task is no longer
  its own, and stops. A copy that fails or asks a question is dropped without costing the
  task a try, even when it fails for good; a first copy that fails or loses its lease
  hands the task to its copy. Only the first copy's status message is shown, and the
  task's progress only goes forward, whichever copy reports it. The numbers (3 times, 30 s,
  2 finished) are defaults to be confirmed with Lior, not yet measured on the site's
  machines. An idle worker's claim looks for a straggler only after finding nothing ready:
  `jobs.pg_claim_idle` times it.

## Consequences

- Images of one job may finish in a different order than their place in the job, since
  machines start fresh images before helping with others'. Job order is unchanged.
- A worker of the version before PR 3 cannot run a mission split into batches. Missions
  that are not split carry no new field.
- The orchestrator contract tests hold the rule for memory, PostgreSQL and the gRPC
  service; `jobs.claim_complete_machines` times the claims of 8 machines.

Settled (Lior, 15 Dec, "keep all"): a tile batch running 3 times its stage's median is run again on another machine.
