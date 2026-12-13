# Phase 4 schema: predictions, residuals, run records
Generated from `src/models/schema.py` at commit `a238f91ddb21`. Do not edit by hand - regenerate.

## Why this is fixed before any model runs
Phase 7 fits pre-trained models and must write files the conformal layer reads with no code changes. A schema difference found there means regenerating this phase, so it is defined once, in code, and asserted rather than reviewed.

## Prediction files

One file per (endpoint, split, model, seed): `CHEMBL204__butina__dmpnn__seed03__predictions.parquet`

| column | dtype |
|---|---|
| `endpoint_id` | string |
| `split` | string |
| `model` | string |
| `seed` | int16 |
| `task` | string |
| `row_index` | int32 |
| `y_true` | float64 |
| `y_pred` | float64 |
| `p_true` | float64 |
| `censored` | int8 |
| `split_sha256` | string |
| `config_sha256` | string |

## Residual files

Derived from predictions in one pass. These, not the fitted models, are what Phase 5 consumes.

| column | dtype |
|---|---|
| `endpoint_id` | string |
| `split` | string |
| `model` | string |
| `seed` | int16 |
| `row_index` | int32 |
| `residual` | float64 |
| `abs_residual` | float64 |
| `censored` | int8 |
| `score_kind` | string |

## Run records

Appended per run to `results/metrics/p4_runs.csv`; carries cost and outcome, including failures.

| column | dtype |
|---|---|
| `endpoint_id` | string |
| `split` | string |
| `model` | string |
| `seed` | int16 |
| `n_train_fit` | int32 |
| `n_train_val` | int32 |
| `n_cal` | int32 |
| `n_test` | int32 |
| `wall_seconds` | float64 |
| `peak_vram_mb` | float64 |
| `epochs_run` | int16 |
| `early_stop_epoch` | int16 |
| `status` | string |
| `error` | string |

## Conventions that are not obvious from the column names

- `y_pred` is on the **label scale for both tasks**: the predicted value for regression, P(y=1) for classification. Phase 5 never branches on task to read a point prediction.
- `p_true` is the predicted probability of the **true** class, which is exactly the classification conformal score's input (`1 - p_true`). It is derived inside `make_prediction_frame`, never passed in, so no model family can get the branch backwards. NaN for regression.
- `row_index` is **positional** into `artifacts/processed/v2/{endpoint}.parquet`, the same key the frozen split files use.
- `censored` is carried through from the frozen tables. A residual on a censored row is not a prediction error and Phase 5 must be able to see that without opening another file.
- `split_sha256` lets a prediction be proved to belong to the split it claims.

## Validator

`validate_predictions(df, spec)` checks: exact column set and order; every dtype; nulls in required columns; duplicate `row_index`; `censored` outside {-1,0,1}; for classification, `y_pred` in [0,1], binary `y_true`, and `p_true` consistent with `y_true` and `y_pred`; for regression, `p_true` all NaN; and `row_index` equal to the split's test partition. Six deliberate violations were introduced at 4.0 and all six were caught.

## Run inventory

| | |
|---|---|
| endpoint-split pairs | 234 |
| model families | rf, xgb, dmpnn |
| seeds | 0, 1, 2, 3, 4 |
| total runs | 3,510 |
| molecules fitted across all runs | 8,430,690 |
| predictions written | 3,109,530 |

### Config hashes

| family | config_sha256 | consults val |
|---|---|---|
| rf | `1ddb7547113f5d93b8c5002b` | False |
| xgb | `d1c248a3f0eb868dac5087f0` | True |
| dmpnn | `c676c9a7001456ee9e44a5a5` | True |

### Largest pairs by fit size

| endpoint_id   | split    |   n_train_fit_planned |   n_cal |   n_test |
|:--------------|:---------|----------------------:|--------:|---------:|
| cyp2d6_veith  | random   |                  7041 |    2608 |     2608 |
| cyp2d6_veith  | scaffold |                  7041 |    2608 |     2608 |
| cyp2d6_veith  | butina   |                  7040 |    2609 |     2608 |
| cyp2d6_veith  | umap     |                  6894 |    2815 |     2564 |
| cyp2c9_veith  | umap     |                  6776 |    1897 |     2577 |
| cyp3a4_veith  | butina   |                  6616 |    2449 |     2450 |
| cyp3a4_veith  | random   |                  6615 |    2450 |     2450 |
| cyp3a4_veith  | scaffold |                  6615 |    2450 |     2450 |
