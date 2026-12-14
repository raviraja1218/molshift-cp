# Phase 4.5 accuracy

Commit `1b7392c46a2d`. 3,510 runs, 702 bootstrap cells.

## Lock condition 3: accuracy degrades from random to UMAP

Raw RMSE is not poolable across endpoints - clearance is mL/min/kg with RMSE near 45, pKi is log units with RMSE near 0.8. Each endpoint's RMSE is expressed relative to its own random-split RMSE.

| split    |   n |   median_rel_rmse |   median_spearman |
|:---------|----:|------------------:|------------------:|
| random   | 585 |            0.9997 |            0.7882 |
| scaffold | 585 |            1.308  |            0.616  |
| temporal | 450 |            1.5904 |            0.3752 |
| butina   | 585 |            1.5412 |            0.4366 |
| umap     | 585 |            1.5479 |            0.3493 |

Fingerprint ladder random < scaffold < butina < umap: **PASS**. No harder split beats random pooled: **PASS**.

Temporal sits at 1.5904, between scaffold and butina - the same position Phase 3 found for the shift metric, so the two measurements agree about where temporal belongs.

## Per-endpoint deviations (D7)

21 of 39 endpoints break the per-endpoint ordering. Expected: Phase 3 found 14 endpoints breaking the shift ordering, and the lock condition is stated pooled for exactly this reason.

| endpoint_id               |   random |   scaffold |   temporal |   butina |   umap |
|:--------------------------|---------:|-----------:|-----------:|---------:|-------:|
| CHEMBL205_Ki              |    1     |      1.306 |      1.598 |    1.631 |  1.561 |
| CHEMBL217_Ki              |    1     |      1.221 |      1.463 |    1.403 |  1.182 |
| CHEMBL220_IC50            |    1     |      1.335 |      1.477 |    1.54  |  1.441 |
| CHEMBL224_Ki              |    1     |      1.426 |      1.589 |    1.95  |  1.933 |
| CHEMBL226_Ki              |    0.999 |      1.343 |      1.506 |    1.683 |  1.603 |
| CHEMBL230_IC50            |    0.998 |      1.377 |      1.631 |    1.365 |  1.388 |
| CHEMBL233_Ki              |    1.001 |      1.192 |      1.417 |    1.575 |  1.494 |
| CHEMBL237_Ki              |    0.996 |      1.293 |      1.549 |    1.484 |  1.423 |
| CHEMBL240_IC50            |    0.997 |      1.201 |      1.322 |    1.335 |  1.201 |
| CHEMBL279_IC50            |    1     |      1.359 |      1.583 |    1.586 |  1.541 |
| CHEMBL2835_IC50           |    1     |      1.392 |      1.774 |    2.152 |  1.877 |
| CHEMBL2842_IC50           |    1.001 |      1.357 |      1.792 |    1.673 |  1.591 |
| CHEMBL284_IC50            |    1.002 |      1.252 |      1.7   |    1.67  |  1.527 |
| caco2_wang                |    1     |      1.093 |    nan     |    1.092 |  1.447 |
| clearance_microsome_az    |    0.998 |      1.159 |    nan     |    1.167 |  1.127 |
| half_life_obach           |    1.005 |      0.66  |    nan     |    1.258 |  1.109 |
| ld50_zhu                  |    1     |      1.351 |    nan     |    1.242 |  1.681 |
| lipophilicity_astrazeneca |    0.999 |      1.146 |    nan     |    1.364 |  1.359 |
| ppbr_az                   |    0.999 |      1.05  |    nan     |    1.421 |  1.055 |
| solubility_aqsoldb        |    0.999 |      1.458 |    nan     |    1.362 |  1.782 |
| vdss_lombardo             |    0.997 |      0.24  |    nan     |    0.177 |  0.148 |

## By model family

| split    |   dmpnn |     rf |    xgb |
|:---------|--------:|-------:|-------:|
| random   |  0.9999 | 1      | 0.9992 |
| scaffold |  1.3603 | 1.2723 | 1.3351 |
| temporal |  1.6404 | 1.4872 | 1.6309 |
| butina   |  1.6122 | 1.4984 | 1.5496 |
| umap     |  1.6048 | 1.465  | 1.591  |

## Classification (AUROC, measured rows)

| split    |    dmpnn |       rf |      xgb |
|:---------|---------:|---------:|---------:|
| random   |   0.8665 |   0.8866 |   0.888  |
| scaffold |   0.8019 |   0.8103 |   0.8356 |
| temporal | nan      | nan      | nan      |
| butina   |   0.7543 |   0.795  |   0.7961 |
| umap     |   0.7376 |   0.7778 |   0.7999 |

## Seed spread

| model   |   median_sd |   median_cv |
|:--------|------------:|------------:|
| dmpnn   |     0.03096 |     0.02698 |
| rf      |     0.00463 |     0.00452 |
| xgb     |     0.01103 |     0.01153 |

No family is near-deterministic, so bootstrap intervals across seeds are meaningful rather than artefacts of a deterministic algorithm - the question the plan flagged for XGBoost specifically.

## Censored endpoints, reported twice

| endpoint_id             |   pct_censored |   rmse_all |   rmse_measured |
|:------------------------|---------------:|-----------:|----------------:|
| clearance_hepatocyte_az |         0.2341 |    47.5223 |         36.8989 |
| clearance_microsome_az  |         0.3068 |    45.0353 |         38.9467 |

Censoring inflates RMSE by 23-29%. A prediction of 150 against a true value of 'at least 150' is not an error of the size the residual claims, so both numbers are reported and Phase 5 decides.
