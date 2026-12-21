# Phase 9 - lock condition 4: independent re-derivation

Headline numbers recomputed from results/residuals/ by src/nulls/rederive_headlines.py,
which imports nothing from src/conformal/. The rank k = ceil((n+1)(1-alpha)) is
written longhand, the order statistic taken with np.sort and an integer index
(never np.quantile, which interpolates and would hide an off-by-one), and the
slope fitted by a weighted least squares written in that module.

This substitutes for a second reader. The finite-sample rank has been wrong three
times in this project - the base implementation, the weighted quantile's tie
handling, and an off-by-one from cumulative-sum drift - and each was caught by an
independent recomputation rather than by review.

## Result

| quantity | re-derived | locked | agreement |
|---|---|---|---|
| marginal coverage, 8,370 cells | - | - | max abs difference 0.000e+00 |
| mean coverage, alpha 0.20 | 0.777075 | 0.777075 | exact |
| mean coverage, alpha 0.10 | 0.881690 | 0.881690 | exact |
| mean coverage, alpha 0.05 | 0.936835 | 0.936835 | exact |
| coverage-vs-shift slope | -0.015114 | -0.015114 | 1.77e-07 |
| runs contributing | 2,790 | 2,790 | exact |
| conditional spread, pooled | +0.1656 | +0.1656 | exact |

Decile 0 coverage 0.9461 (n=249,795); decile 9 coverage 0.7804 (n=249,630).

VERDICT: PASS. The conformal arithmetic in the locked results is correct.

## Two differences that were NOT errors

Both were mine, and both were conventions rather than mistakes. Recording them
because each took a run to find and a reader of the code would hit the same ones.

1. CENSORED ROWS. The first attempt disagreed on 360 of 8,370 cells, max 0.1175.
   All 360 fell in the only two endpoints with censoring (clearance_hepatocyte_az,
   clearance_microsome_az; 28.8% censored on average). src/conformal/core.py:86
   drops censored rows from calibration and test alike - "a censored label is not
   a prediction error", a Phase 2 decision. Applying the same rule: exact agreement
   everywhere.

2. THE SPREAD ESTIMATOR. h3.py:114-120 pools n and n_covered across every run and
   split per decile, then takes decile 0 minus decile 9 - molecule-weighted. The
   mean of per-run differences is a different statistic (+0.1569), not a failed
   check on the same one. Both are reported above.

The same distinction caught fig04 earlier in Phase 9, in the opposite direction:
there the locked slope was a mean of per-run fits and the first draft pooled.
A figure or check that aggregates differently from the analysis does not disagree
with it - it measures something else, and says so quietly.
