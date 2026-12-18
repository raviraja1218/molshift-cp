
## D40 - 2026-12-19: the Phase 8 float32 "defect" does not exist

Phase 8.3 reported that 23 of 922 near-duplicate flags reverse under exact
arithmetic, concluding the leakage audit under-reports leakage by 2.5%.
That conclusion is withdrawn.

Measured over the same 30 pairs (src/splits/leakage_audit_exact.py):
  exact  >  0.9   922
  exact  >= 0.9   945
  float32 >= 0.9  945      <- identical to exact
  Tanimoto exactly 0.9      23      <- 945 - 922
  exact>= minus float32>=    0

And over all 234 pairs, using the audit's own `>` convention:
  flagged float32 4,086 | flagged exact 4,086 | reversals 0
  largest |difference| 2.954e-08

null_float32_boundary.csv compared flag_f32 (computed with `>`, matching
shift.py:48) against flag_exact (computed with `>=`). It varied dtype AND
comparison operator together and attributed the whole difference to dtype.
The 23 molecules are those whose Tanimoto is exactly 9/10: under `>=` both
dtypes flag them, under `>` neither does.

CONSEQUENCES
  - results/metrics/leakage_audit.csv is correct as published. No regeneration.
  - Figure 2 needs no redraw on these grounds.
  - The Phase 8 report's defect section and the Phase 9 plan's carried item
    are both wrong and are corrected.
  - src/splits/similarity.py needs no change; the Phase 3 lock stands.
  - Remaining, and it is a convention not an error: the audit counts molecules
    STRICTLY ABOVE 0.90. The methods must say so, since "at or above 0.90"
    would include 23 more of the 32,763 molecules in those pairs.

New files, both additive, nothing frozen touched:
  src/splits/similarity_exact.py
  src/splits/leakage_audit_exact.py
  results/metrics/leakage_audit_exact.csv
  results/metrics/leakage_reversals.csv   (empty, as it should be)
