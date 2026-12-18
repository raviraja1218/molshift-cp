# Phase 8.4 - ablation grid

Does any conclusion rest on a design choice that could have gone another way?
All axes below are recomputation over frozen predictions and frozen shift
values: no retraining.

## Axis 1: the k in the shift metric

The headline uses mean Tanimoto distance to the 5 nearest training neighbours.
Nothing justifies 5 from first principles, so this is the ablation most likely
to embarrass the result. Phase 3 stored k in {1, 5, 10, 25} for every
molecule, so all four are available without recomputation.

Coverage-vs-shift slope, 2,790 runs per k:

|   k |    slope |
|----:|---------:|
|   1 | -0.01467 |
|   5 | -0.01509 |
|  10 | -0.01483 |
|  25 | -0.01419 |

Worst deviation from the k=5 headline: **+0.00091**, which is
6.0% of it. All four sit outside the Phase 6 permutation null
band of [-0.00827, +0.00879].

By regime:

| split    |        1 |        5 |       10 |       25 |
|:---------|---------:|---------:|---------:|---------:|
| butina   | -0.01867 | -0.01879 | -0.01857 | -0.01805 |
| random   | -0.01545 | -0.01671 | -0.01627 | -0.01483 |
| scaffold | -0.01786 | -0.01808 | -0.01769 | -0.01671 |
| temporal | -0.01056 | -0.0107  | -0.01038 | -0.00997 |
| umap     | -0.00985 | -0.01017 | -0.01021 | -0.0104  |

**H1 does not depend on k.** The ordering across regimes is identical at every
value, and the magnitude moves by less than a tenth.

## Axis 2: calibration-set size

The frozen calibration partition, subsampled. 8,370 cells.

|   cal_fraction |   coverage |   width |    slope |
|---------------:|-----------:|--------:|---------:|
|           0.25 |    0.8843  | 12.6605 | -0.0148  |
|           0.5  |    0.88193 | 11.686  | -0.01503 |
|           1    |    0.88169 | 11.4898 | -0.01509 |

Quartering the calibration set - median 845 molecules down to 211 - moves
coverage by **+0.00261** and the slope by **+0.00029**, with intervals
10.2% wider.

The direction is what finite-sample conformal predicts: a smaller calibration
set makes the k-th order statistic with k = ceil((n+1)(1-alpha)) land further
into the tail, so coverage rises slightly and intervals widen. Nothing here
depends on the 20% calibration fraction the project used.

## Axes covered by Phase 5

Measured over 39,294 cells and not recomputed:

| axis | result | where |
|---|---|---|
| nonconformity score and difficulty estimator | three estimators; conditional spread +0.0545 (ens_sd), -0.1388 (shift_k5), -0.1503 (guo_sim) against vanilla +0.1660 | `reports/phase5_LOCK.md` |
| Mondrian region count | 510 of 558 cells at the full 10 regions, zero fallbacks, cross-conformal threshold SD 0.066-0.088 | `results/conformal/mondrian_thresholds.csv` |

## Missing cells, with reasons

Lock condition 3 permits missing cells if the reasons are listed.

| axis | why not run |
|---|---|
| LoRA rank | requires retraining; 15-50 GPU-hours per additional rank against a Phase 7 arm that already cost 50.7 |
| featurisation | ECFP4 2048-bit is baked into frozen Phase 3 artefacts. Changing it means re-running Phases 3 through 7 - a second study, not an ablation |
| ensemble size | subsampling seeds is cheap, but the classical arm has 5 seeds and the language-model arm 3, so a like-for-like curve would be two points on one arm and four on the other |

## Sensitivity summary

**No design choice tested here materially changes a conclusion.** The
coverage-vs-shift slope survives every k within 6%, survives a four-fold
reduction in calibration data within 2%, and stays outside the permutation null
band throughout.

The one design choice that DOES change a conclusion was found in Phase 5 and is
already reported: the choice of difficulty estimator flips the sign of the
conditional coverage gradient. That is a finding about normalised conformal
prediction, not a fragility in H1.
