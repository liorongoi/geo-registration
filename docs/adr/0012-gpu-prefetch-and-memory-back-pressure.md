# 12. GPU prefetch, one worker per GPU, and memory back-pressure

Date: 2026-12-15 · Status: accepted

## Context

The Phase 5 plan (row 5) asks for a bounded CPU prefetch pipeline that prepares tiles ahead
of the GPU; on a multi-GPU machine one worker per GPU, each pinned to it, sharing a node
prefetch pool; and a worker near its RAM or GPU-memory budget holding back new claims (SRS
NFR-EFF-001, NFR-EFF-002, NFR-EFF-006).

Before this change the matcher already prepared the next tile (orthorectify, mask, crop) on
a helper thread while the GPU matched the current one: a prefetch of one tile, through a
one-thread executor. A machine ran one GPU worker whatever its GPU count, on the best GPU.

## Decision

- **Prefetch depth.** Tile preparation runs on one thread per matcher, up to
  `PREFETCH_TILES = 2` tiles ahead of the GPU: at most 2 prepared tiles wait in memory, so the memory a matcher takes is the GPU's tile and 2 more.
  Errors in preparation come out at the tile they belong to, and the producer stops when
  the matcher stops early. On a load where preparation and matching take about as long,
  but either can be slow for a tile (cloud, steep terrain), depth 2 is 13% faster than 1
  and depth 4 no faster than 2 (`pipeline.prefetch_tiles`: 388 ms with none, 299 ms at 1,
  261 ms at 2, 258 ms at 4). A CPU route matches on the CPU, so it does not prefetch.
- **One worker per GPU.** A machine with several CUDA GPUs runs one GPU worker per GPU,
  named `<machine>/gpu0`, `<machine>/gpu1`, ..., each pinned to its GPU (`cuda:N`, passed to
  every task it runs). A machine with one GPU keeps `<machine>/gpu`. `CUDA_VISIBLE_DEVICES`
  decides which GPUs count; `GEOREG_DEVICE=cuda:N` still keeps the machine to that one
  GPU. The audit log names each `worker/gpu`, as before (which GPU is not the log's
  concern), so coordinators and workers of either version keep working together.
- **No shared node prefetch pool.** Each GPU worker has its own producer thread rather than
  one pool for the machine. The preparation kernels (Numba, OpenCV, PyTorch on the CPU)
  already use every core the worker may use, so a pool of several threads would only
  queue them against each other; one producer per GPU keeps each GPU fed and the memory of
  waiting tiles bounded per GPU. This departs from the plan's wording, not its aim.
- **Back-pressure.** Before each claim a worker checks its machine (`Headroom`): it holds
  back while the machine has less than 10% of its RAM available, while the worker process
  uses more than 90% of its RAM budget (`GEOREG_MEMORY_MB` or the cgroup; the first time
  over, the C allocator gives back what it kept from earlier tasks before the size counts), or while its GPU
  has more than 90% of its memory in use (not counting memory PyTorch keeps cached but
  free, which it reuses first). A held worker claims nothing and tries again at its next
  poll; the hold's start and end are logged once. A machine's workers check one at a time,
  each counting the others that are claiming or running, so idle workers short of memory
  start one task between them, not one each. A worker is never held while no task runs
  in its process: then nothing it could wait for would free memory (the memory is another
  program's, or kept by the allocator), and it would wait for ever. The check reads
  `/proc/meminfo` and the process's resident size each time: 23 µs (`jobs.headroom`).
- **Numbers to confirm.** 2 tiles ahead was measured on a stand-in GPU here. The 10% and 90%
  thresholds are defaults to be confirmed with Lior, not measured on the site's machines.

## Consequences

- A machine with 4 GPUs takes 4 tile batches at once and keeps all 4 GPUs busy.
- The machine's report still shows the first GPU's memory; a later change can
  show each GPU. A hold's reason is in the worker's log.
- A machine whose process stays near its budget between tasks (a cached model, say) runs
  one task at a time until memory frees: that is the point, but a budget set too low shows
  as a slow machine, and the log says why.
- On Windows and macOS the process's resident size is not read, so only the machine's RAM
  and the GPU are checked there (Windows enforces the budget with a Job Object instead).
- An Apple GPU (MPS) worker is not held by GPU memory: PyTorch's MPS figures are the
  driver's allocation, not the device's use.

Settled (Lior, 15 Dec, "keep all"): new tasks wait while the machine has under 10% of its RAM free, or the process or GPU is over 90% in use.
