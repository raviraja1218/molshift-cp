# Phase 4 LOCK

**Status: LOCKED** - 2026-12-14

- git commit: `1b7392c46a2d0b26574cc835e347d8283e1d52cb-dirty`
- environment hash: `c6220ac38c38c48bbc538bbb90336c326f1fe1eda0ed6bde9b2343c48b423713`
- frozen: `results/predictions/` and `results/residuals/`, 7070 paths
- manifest: `locks/phase4.lock.json`, 7375 files hashed
- verification: `(True, [])`

## Lock conditions

| condition | result |
|---|---|
| every intended run completed, exclusions listed | PASS |
| one row per calibration and test molecule of its split, no nulls | PASS |
| accuracy degrades pooled random < scaffold < butina < umap | PASS |
| no early stopping or hyperparameter choice touched test data | PASS |
| residual file written for every run | PASS |
| run inventory reconciles to the grid | PASS |
| train-val never intersected calibration or test (1,170 carves) | PASS |
| every prediction records the split file hash and config hash, matching | PASS |
| schema identical across all model families | PASS |
| a single flipped byte is detected | PASS |
| predictions join to the Phase 3 shift file with no unmatched row | PASS |

## What this phase delivers

3,510 prediction files plus 25 deep-ensemble files, and a residual
file for each. 234 endpoint-split pairs x 3 model families x 5 seeds, covering
6,282,690 calibration and
test predictions.

Compute: 27.2 h of run
time on an ASUS TUF laptop - random forest 0.52 h,
XGBoost 1.39 h,
D-MPNN 25.3 h (~9.3 h wall
clock at 3-way concurrency). Peak VRAM 238 MiB
of ~5,072 usable - VRAM was never the constraint, host RAM was.

Pooled relative RMSE against each endpoint's own random-split baseline:
random 1.000 < scaffold 1.316 < butina 1.553 < umap 1.569, temporal at 1.590.

## Deliberate exclusions and deviations

1. **1,170 D-MPNN checkpoints were not saved.** `enable_checkpointing=False` was
   set during the sweep. The plan's step 4.4 requires them. They are regenerable
   from frozen inputs and fixed seeds and no lock condition depends on them, but
   Phase 7 may want them for warm starts. **Outstanding, not excluded.**
2. **Deterministic CUDA kernels were not forced.** The plan called deterministic
   "the defensible choice" with the cost to be measured in the pilot; it was not
   measured, so run-to-run GPU variation is unquantified.
3. **No `results/predictions/pilot/` directory.** Pilot files are
   indistinguishable from sweep files because every file is validated against its
   frozen split on write.
4. **2 endpoints carry raw, un-logged labels**: vdss_lombardo, half_life_obach.
   `vdss_lombardo` spans 0.010-700 L/kg (skew 27.0), `half_life_obach` 0.065-1200 h
   (skew 10.3). Conformal prediction is distribution-free so their COVERAGE numbers
   are valid, but they are excluded from lock condition 3's pooled accuracy
   statistic and must be excluded from any pooled interval-width figure, since
   mixing L/kg with log units in one median is meaningless. All 30 ChEMBL endpoints
   are already in pChEMBL log units.

## Carried forward into Phase 5

1. **Residuals are the input; models are not.** `results/residuals/` holds
   3,535 files keyed by `row_index`, with `partition` marking cal and test
   and `censored` carried through. Every downstream number is recomputable without
   a GPU.
2. **Predictions cover calibration AND test.** A conformal quantile needs
   calibration residuals; a file holding only test rows is useless. The schema's
   `partition` column marks which is which.
3. **The classification score is `1 - p_true`**, already materialised in the
   residual files as `score_kind = "one_minus_p_true"`.
4. **Ensemble variance is available free** for the 5 largest ChEMBL endpoints in
   `results/ensemble_var/` - one of the three difficulty estimators normalised
   conformal needs. It tracks the severity ladder: mean across-seed SD rises from
   0.245 (random) to 0.360 (butina) on test.
5. **Calibration-partition shift values exist** in `results/shift_cal/`, computed
   in this phase because Phase 3 measured test-vs-train shift only.
6. **Censored rows are flagged, not dropped.** Metrics are reported twice;
   censoring inflates RMSE by 23-29% on the two affected endpoints.
7. Entry check: `manifest.require("1", "2", "3", "4")`.

## Not done

- Step 2.0's novelty memo still does not exist. It gated this phase and was
  skipped; 3,510 models now exist. It still gates the manuscript, and the
  headline result has changed since Phase 2, so the novelty question is now a
  different question.
- Still no git remote. 7375 hashed files on one disk.

## To unfreeze

`chmod -R u+w results/predictions results/residuals`, then re-run. Any change
invalidates `locks/phase4.lock.json`. Per the execution plan, a frozen artefact
that must change becomes a NEW versioned directory and every consuming phase is
re-run deliberately - and from Phase 4 onward that means retraining.
