# Performance

Speed is a release requirement. The rules are in
[ADR 3](adr/0003-speed-gate-best-result-ratchet.md); this page is the how-to.

## Running the gate on the benchmark machine

Today the benchmark machine is Lior's Apple Silicon Mac (PyTorch MPS backend); the L40S
joins when it is available and gets its own baseline.

```bash
uv sync
uv run georeg-bench check            # exit 1 if any benchmark is >10% slower than this machine's best
uv run georeg-bench check --update   # also record new bests in benchmarks/baselines/
```

For stable numbers on a Mac: plug in the power, close heavy apps, and let it idle for a
minute before running. Commit the updated baseline file in the same PR as the change that
made things faster.

## What is measured (Phase 0 canaries)

| Benchmark | Measures | Why it matters |
|---|---|---|
| `compute.matmul` | Dense matmul in the matcher precision | GPU health and FP16/BF16 throughput |
| `io.h2d_tiles` | 64 FP16 512 x 512 tiles from pinned host memory to GPU | Cost of feeding the GPU (prefetch pipeline) |
| `match.phasecorr_256` | Batched sub-pixel phase correlation, 64 tiles of 256 x 256 | The refinement step after the matchers |
| `io.cog_window_read` | Random 512 x 512 windows from a tiled, compressed GeoTIFF, block cache off | Windowed reads (NFR-EFF-004) |

Phase 1 adds per-matcher tiles per second, RPC evaluation, orthorectification and the
end-to-end per-image time.

Each result records the median, p10 and p90, throughput, peak device memory and the problem
size. Results go to `bench-results/latest.json`.

## Profiling

- CPU and Python: `uv run --with py-spy py-spy record -o profile.svg -- python -m georeg.bench.cli run --filter <name>`
- PyTorch: `torch.profiler` around the code under study; open the trace in Perfetto.
- CUDA (L40S only): Nsight Systems, `nsys profile`.

## Mac versus L40S

The Mac proves the code runs on a GPU and compares one change against another on the same
machine. Its timings say nothing about L40S speed: MPS lacks some operators (they fall back to
the CPU), and FP16 behaviour differs from BF16 on CUDA.
