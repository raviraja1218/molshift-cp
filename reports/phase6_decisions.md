# Phase 6 decisions

## D24: weighted-conformal artefacts live in results/weighted/

The plan names `results/conformal/{...}__weighted.parquet`. That directory is
frozen read-only by the Phase 5 lock, and the first write attempt failed with
`PermissionError: [Errno 13]` on
`results/conformal/CHEMBL1865_IC50__butina__weighted.parquet`. The freeze
behaved correctly: Phase 5's artefacts are hashed into `locks/phase5.lock.json`
and a later phase must not add files beside them.

Phase 6's per-molecule weighted thresholds therefore go to
`results/weighted/{endpoint_id}__{split}__weighted.parquet`. This joins the
existing path divergences from the plan PDF (`src/data/` for `src/p2_data/`,
`src/conformal/` for `src/p5_conformal/`, `locks/phaseN.lock.json` for
`manifests/phaseN_MANIFEST.json`). Built paths are authoritative.

## D25: Phase 6 decisions do not go in reports/phase4_decisions.md

D24 was first appended to `reports/phase4_decisions.md`, which is hashed in
`locks/phase4.lock.json`. The Phase 6 entry check refused the lock with
`CHANGED reports/phase4_decisions.md`. The file was restored from the
`phase4-locked` tag and the decision moved here.

The manifest was NOT re-written to absorb the change. A lock that is refreshed
whenever it blocks something records nothing. Each phase keeps its own decisions
file from here on.

## D26: the H3 slope is fitted for all five variants, not two

Step 6.2 fitted the coverage-vs-shift slope for vanilla and Mondrian only.
Because H3 asks whether a repair flattens the curve, `h3_slopes.csv` refits all
five regression variants on identical within-split deciles against the same
exact permutation null. `ens_sd` is absent: the Phase 5.3 artefact it would come
from carries no endpoint identifier, so it cannot be bootstrapped over
endpoints, and it is reported with a pooled spread instead.
