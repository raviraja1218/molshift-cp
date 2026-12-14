# Phase 4.2 pilot

Commit `dc44a85578a9`. Measured, not estimated - this is the basis for the section 5 budget.

## Full path works for RF and D-MPNN

`CHEMBL244_Ki` (regression, mid-sized, the Phase 2 and Phase 3 pilot) and `bbb_martins` (classification), random split, seed 0, all three families.

| endpoint_id   | model   |   n_train_fit |   n_train_val |   n_cal |   n_test |   epochs_run |   early_stop_epoch |      wall |
|:--------------|:--------|--------------:|--------------:|--------:|---------:|-------------:|-------------------:|----------:|
| CHEMBL244_Ki  | rf      |          1931 |           215 |     715 |      715 |          500 |                 -1 |  1.01685  |
| CHEMBL244_Ki  | xgb     |          1931 |           215 |     715 |      715 |          743 |                693 |  5.24185  |
| bbb_martins   | rf      |          1051 |           117 |     389 |      390 |          500 |                 -1 |  1.418    |
| bbb_martins   | xgb     |          1051 |           117 |     389 |      390 |          106 |                 56 |  0.781263 |
| CHEMBL244_Ki  | dmpnn   |          1931 |           215 |     715 |      715 |           39 |                 38 | 64.6049   |
| bbb_martins   | dmpnn   |          1051 |           117 |     389 |      390 |           26 |                 25 | 17.7983   |

Prediction files were written to `results/predictions/` rather than a `pilot/` subdirectory: the schema validator checks every file against its frozen split on write, so a pilot file is indistinguishable from a sweep file and segregating it added nothing.

## Measured D-MPNN cost

| | |
|---|---|
| pilot wall time (1,931 fit molecules) | 64.6 s |
| pilot peak VRAM | 124 MiB |
| sweep median, 1,170 runs | 82.0 s |
| sweep max | 200.5 s |
| sweep peak VRAM | 238 MiB of ~5,072 usable |
| median epochs to early stop | 37 of 50 |
| runs reaching the 50-epoch ceiling | 245 / 1170 |
| total D-MPNN run time | 25.3 h |
| wall clock at 3-way concurrency | ~9.3 h |

The plan estimated 30-60 h GPU-serial. The measurement came in at 25.3 h of run time because early stopping fires at a median of 37 epochs, and wall clock fell to ~9.3 h because peak VRAM is 124-238 MiB against ~5,072 usable - so three processes share the card with no contention. **VRAM was never the constraint; host RAM was.** Three processes at ~2.4 GB resident on a 9 GB machine left ~2.9 GB free.

None of the budget levers 3 or 4 were pulled: all 5 seeds ran, no endpoint was dropped.

## Assertions

| check | result |
|---|---|
| train-val never intersects calibration or test (1,170 carves) | **PASS**, 0 intersections |
| predictions join to the Phase 3 shift file by `row_index` | **PASS**, 0 unmatched on either side |
| schema identical across rf / xgb / dmpnn | **PASS**, columns and dtypes match |

## Deviations from the plan, recorded

1. **No `results/predictions/pilot/` directory** - see above.
2. **Checkpointing was disabled** during the D-MPNN sweep (`enable_checkpointing=False`), so the 1,170 checkpoints step 4.4 requires do not exist. Outstanding, not excluded.
3. **Deterministic CUDA kernels were not forced** (`deterministic=False`). The plan's decisions section called deterministic 'the defensible choice' with the cost to be measured in the pilot. It was not measured. Run-to-run variation is therefore unquantified.
