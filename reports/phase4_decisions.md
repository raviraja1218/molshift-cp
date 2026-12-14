# Phase 4 decisions

Numbered continuing from Phase 3 (D1-D8). Each records a choice that a reader
could reasonably have made differently, what it costs, and what was measured
before making it.

## D9 - All three families fit on the same 90% of train

Early stopping needs a held-out set. XGB and D-MPNN need one; random forest does
not. The convenient choice is to let RF train on the whole train partition.

Rejected: every RF-versus-XGB difference in Phase 6 would then be partly a
difference in training-set size, and the paper's claim is about model families,
not about who got more data. All three fit the identical 90%; RF simply never
consults the remaining 10%, and its run record carries `early_stop_epoch = -1`.

Cost: RF sees 10% fewer molecules than it could. Benefit: a family difference is
a family difference.

## D10 - The validation carve is by constitution group and reseeded per run

The carve takes 10% of train, grouped on InChIKey block 1, so no constitution
group straddles fit and val - the same invariant Phase 3 enforced across
partitions (D8), for the same reason: a near-twin in val makes early stopping
late.

The carve is reseeded per run, so `seed` means one thing across all three
families: weight initialisation, data order, and which molecules were held back.
Five seeds therefore sample the fit/val carve as well as the fit itself, and the
seed-to-seed spread in Phase 6 is honest about that source of variance.

The val set is used for early stopping only. It is never used for conformal
calibration (that is the frozen `cal` partition) and never for hyperparameter
tuning (D12).

## D11 - Hyperparameters are fixed, not tuned

One setting per family, written out in `configs/p4/*.yaml` with no reliance on
library defaults, applied unchanged to all 234 pairs.

Tuning per endpoint would make the coverage result uninterpretable: a model
tuned on each endpoint's own data has absorbed information about that endpoint's
distribution, and the question this project asks is what happens to a *fixed*
model's intervals when the distribution moves. It would also multiply the compute
by the size of the search.

Cost: no family is at its best on any particular endpoint. This is stated in the
manuscript rather than hidden - the comparison is between families under one
fixed protocol, not a leaderboard.

## D12 - XGB stops on validation loss rather than at a fixed round count

`n_estimators: 2000` is a ceiling, with `early_stopping_rounds: 50`. A fixed
round count across endpoints spanning 400 to 13,000 molecules would underfit the
large ones or overfit the small ones.

This is data-driven stopping, not tuning: the hyperparameters are fixed, and the
stopping point is read off the val carve the same way D-MPNN's is. `epochs_run`
and `early_stop_epoch` are recorded per run so the distribution of stopping
points can be reported.

## D13 - Identical tabular design matrix for RF and XGB

Both take ECFP4 2048 packed bits plus the RDKit 2D descriptor block - the same
matrix, so the only difference between the two families is the learner. D-MPNN
takes SMILES and builds its own graph, with no descriptor block appended, so it
is a genuinely different representation rather than the same features through a
different model.

## D14 - Ipc enters the tree models as log1p(Ipc)

Phase 3 kept `Ipc` in float64 because its values reach 1.34e40 and overflow
float32 (Phase 3 error 11). The design matrix is float32.

`log1p` is monotone, and tree splits are rank-based, so every split the learner
could have made on `Ipc` it can still make on `log1p(Ipc)` - the fitted model is
identical. Dropping the column would have been the other option; this keeps the
descriptor at no cost in fidelity.

Remaining descriptor NaN (the 12 RDKit columns that fail on selenium-containing
molecules, Phase 3 error 11) are imputed with the **fit-partition** median,
computed per run. Never the full train partition, never cal, never test.

## D15 - No probability calibration at Phase 4

Classification models emit raw probabilities. Platt scaling or isotonic
regression on the cal partition would improve calibration - and would destroy the
measurement, because how badly the raw model is calibrated under shift is the
result Phase 5 and Phase 6 report. Calibration applied here would be an
uncontrolled repair variant competing with the ones H3 tests deliberately.

## D16 - XGB runs on CPU; the GPU is reserved for D-MPNN

The card has ~5.0 GiB usable. 1,170 D-MPNN runs are the only work that needs it.
XGB with `tree_method: hist` on 16 threads is fast enough on this matrix size,
and keeping it off the GPU means the classical sweep and the neural sweep can run
without contending for VRAM.

## D17 - Configs are hashed by parsed meaning, not by file bytes

`config_sha256` is the SHA-256 of the parsed config serialised as canonical JSON
(sorted keys, no whitespace), not of the YAML text. Reflowing a comment therefore
does not invalidate 3,510 prediction files; changing any value does.

## D18 - Early stopping is judged on an in-distribution validation carve

The val carve is grouped on constitution but otherwise random within train, so it
is always in-distribution relative to the fit partition - even when the pair
being evaluated is a scaffold, cluster or temporal split. XGB's stopping round
therefore varies with the regime for reasons that are about the carve, not the
evaluation: on `CHEMBL244_Ki` it stopped at round 693 under a random split and
284 under a Butina split, because a random val set contains near-twins of fit
molecules and its loss keeps improving longer.

Kept deliberately. A deployer choosing when to stop training has no labels from
the shifted distribution; carving val the way the test split is carved would
require knowing the test distribution in advance, which is precisely the
knowledge this project is measuring the absence of. The realistic protocol is
the one that gets measured.

The alternative - carving val by the same unit structure as the regime, so that
val is OOD-like and the stopping point is regime-appropriate - is a legitimate
variant and is recorded as a Phase 6 sensitivity candidate rather than run here.
Expanding it now would double the classical sweep.

## D19 - row_index was removed from the design matrix; it was not a leak

Phase 3 stored `row_index` in the descriptor parquet as a join key. It survived
into the tabular design matrix as feature column 2048, where it equalled row
position exactly.

Suspected a temporal leak and measured it: Spearman correlation between row
position and `year_first` is -0.006, +0.004 and -0.006 on `CHEMBL244_Ki`,
`CHEMBL1865_IC50` and `CHEMBL237_Ki`, and the temporal regime's train rows are
not ordered below its test rows. v2 row order carries no temporal signal, so the
column was a pure noise feature - it let trees memorise individual training rows
without transferring anything to cal or test.

Removed regardless (variance, not leakage), and the descriptor count is now
asserted against the sidecar's `n_descriptors` at load time, so a key column
cannot silently reappear. All 51 endpoints verified at exactly 2048 + 217 = 2265
identical columns.

## D24 (Phase 6.4): weighted-conformal artefacts live in results/weighted/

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
