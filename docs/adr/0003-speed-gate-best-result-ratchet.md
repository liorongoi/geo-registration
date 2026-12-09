# 3. Speed gate: best result per machine, 10% tolerance, ratchet

Date: 2026-12-09 · Status: accepted

## Context

Lior: speed is crucial; there are no fixed time targets; the best performance reached is the
baseline and later changes must not regress it. The SRS sets a 10% release gate
(NFR-EFF-010). Timings only compare on the same hardware.

## Decision

- Baselines are stored per machine in `benchmarks/baselines/<machine-key>.json`. The key is
  OS, architecture, device kind and device (or CPU) model. Library versions are not part of
  the key, so a slower dependency upgrade shows up as a regression.
- The gating statistic is the median of adaptive repetitions after warm-up, with a device
  synchronize after each call and the Python garbage collector paused while timing.
- A benchmark fails if its median is more than 10% above the baseline. A suspected regression
  is re-run once and the faster run kept, so a one-off stall does not fail the gate.
- `--update` ratchets: each benchmark keeps the best median ever recorded. Accepting a
  slowdown needs `update-baseline --force`, used only with Lior's approval.
- A changed problem size is reported as "size changed" and replaces the entry, instead of
  being compared.
- Shared CI runners run a quick smoke pass only; the gate runs on the benchmark machine.

## Consequences

The bar only moves down. A noisy benchmark can fail spuriously; fix the benchmark (larger
work per call, longer `--min-time`) rather than raising the tolerance.
