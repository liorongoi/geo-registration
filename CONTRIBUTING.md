# Contributing

## Workflow

1. Branch from `main`; one focused change per pull request.
2. Before opening the PR: `uv run pre-commit run --all-files` and `uv run pytest`.
3. If the change touches `src/`, run `uv run georeg-bench check` on the benchmark machine and
   paste the comparison table into the PR.
4. The PR gets an automated AI review (`/code-review`, `/simplify`, `/security-review`); every
   finding is fixed or answered in the PR.
5. Lior approves; all CI checks must pass; squash-merge.

## Coding standards

- Python 3.12+, fully typed; `mypy --strict` must pass. No `Any` without a reason.
- `ruff format` and `ruff check` with the rule set in `pyproject.toml`. Line length 100.
- Absolute imports only (`from georeg.x import y`).
- Public functions get a docstring that states units, shapes and conventions
  (for example "shift is (dy, dx) in pixels, such that mov[y, x] ~= ref[y - dy, x - dx]").
- Errors: raise specific exceptions with a message a user can act on. Never swallow errors.
- No hard-coded devices: take a `ComputeDevice` from `georeg.compute.select_device()`.
- GPU code is batched: no Python loop over tiles or points inside a hot path.
- Learned models run in `device.half_dtype` (FP16/BF16). Least squares, RANSAC and anything
  that needs FP64 run on the CPU.
- Read only the pixels you need: windowed reads from tiled files, never whole images.
- Every new hot path gets a benchmark in `src/georeg/bench/suites/`.
- Tests: pytest, deterministic seeds, property tests (Hypothesis) for numerical code.
  GPU-only tests carry `@pytest.mark.gpu`; tests that reach the internet carry
  `@pytest.mark.network`.

## Security rules

The repository is public. Read [SECURITY.md](SECURITY.md) before adding data, configuration
or examples.

## Decisions

Significant choices are recorded in `docs/adr/` (one file per decision, numbered).
