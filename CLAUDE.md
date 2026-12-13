# Working on georeg

Read CONTRIBUTING.md (standards) and SECURITY.md (the repository is public: no data, no
secrets, no in-house details).

Commands:

- `uv sync` · `uv run pytest` · `uv run ruff format . && uv run ruff check . && uv run mypy`
- Coverage gate: `NUMBA_DISABLE_JIT=1 uv run pytest -n auto -m "not e2e" --cov && uv run pytest -n auto -m e2e --cov --cov-append --cov-report=json && uv run python tools/check_coverage.py`
- Speed gate: `uv run georeg-bench check` (benchmark machine only; CI runs `run --quick`)

Rules that matter most:

- Speed is a release requirement: no merge that makes a benchmark >10% slower on the
  benchmark machine; new hot paths get a benchmark.
- Ask, don't guess: open questions go to Lior, not into code as assumptions.
- Every PR gets /code-review, /simplify and /security-review before review.
