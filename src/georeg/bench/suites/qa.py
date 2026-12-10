"""QA benchmarks: metrics and grade for one scene.

The grade runs after the solve and again after every fallback rung, on tens of thousands
of tie points, so it must stay a small fraction of the solve.
"""

from __future__ import annotations

import numpy as np

from georeg.bench.registry import BenchContext, Workload, register
from georeg.qa.grade import GradeInputs, grade
from georeg.qa.metrics import check_error, coverage, residual_pattern


@register("qa.grade_scene", "Check error, coverage, residual pattern and grade for a scene.")
def grade_scene(ctx: BenchContext) -> Workload:
    n = 2_000 if ctx.quick else 20_000
    shape = (30_000, 30_000)
    rng = np.random.default_rng(9)
    line, samp = rng.uniform(0, 30_000, (2, n))
    dx, dy = rng.normal(0.0, 0.6, (2, n))
    check = rng.normal(0.0, 1.0, (2, 400))

    def run() -> object:
        err = check_error(check[0], check[1])
        cov = coverage(line, samp, shape)
        pat = residual_pattern(line, samp, dx, dy, shape)
        return grade(
            GradeInputs(
                solved=True,
                verifier_ce90_m=err.ce90,
                estimated_ce90_m=err.ce90,
                coverage_cells=cov.cells,
                shift_only=False,
                correction_m=6.0,
                vendor_ce90_m=5.0,
                pattern_z=pat.z,
            )
        )

    return Workload(run, items=n / 1e3, unit="kpts", params={"points": n})
