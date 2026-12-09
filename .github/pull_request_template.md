## What and why

<!-- One paragraph: what this changes and the reason. Link the plan phase or SRS ID. -->

## Evidence

- [ ] Tests added or updated; `uv run pytest` passes
- [ ] Coverage gate passes (80% overall, 95% on geometry core and parsers)
- [ ] `ruff`, `mypy` clean
- [ ] Speed: `georeg-bench check` on the benchmark machine shows no benchmark more than 10% slower (paste the table, or "no engine code touched")
- [ ] Accuracy: geometric regression set unchanged or better (from Phase 1)

## Review

- [ ] `/code-review` findings answered
- [ ] `/simplify` applied
- [ ] `/security-review` findings answered
