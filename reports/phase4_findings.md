# Phase 4 findings: what 2,340 classical runs show

Classical sweep only (random forest, gradient boosting). D-MPNN is step 4.4 and
is not included here. 234 endpoint-split pairs x 2 families x 5 seeds, 1.92 h of
compute, 1,658,100 molecule-level predictions. Every file validated against its
frozen split; audit 8/8 PASS.

Coverage below is empirical split conformal with absolute-error nonconformity,
the calibration quantile taken at ceil((n_cal+1)(1-alpha))/n_cal. Censored rows
excluded from both calibration and test.

## 1. Marginal coverage degrades under shift - but only slightly

| regime | cov @ 0.80 | cov @ 0.90 | cov @ 0.95 | median width @ 0.90 |
|---|---|---|---|---|
| random | 0.8028 | **0.9005** | 0.9509 | 1.19 |
| scaffold | 0.7918 | 0.8960 | 0.9488 | 1.52 |
| temporal | 0.7538 | **0.8652** | 0.9303 | 1.67 |
| butina | 0.7657 | 0.8742 | 0.9325 | 1.69 |
| umap | 0.7751 | 0.8792 | 0.9306 | 1.79 |

The random split lands at 0.9005 against nominal 0.90. That is the control
behaving exactly as conformal theory requires, and it is what licenses every
other number in this report.

Shortfall in the shifted regimes is 2.1 to 3.5 points. This is real but modest -
substantially less dramatic than the framing "the guarantee does not hold out of
distribution" suggests. The tail is where it matters: **31 of 186 pairs fall
below 0.85 and 11 below 0.80**, with `CHEMBL2971_IC50` under umap at 0.672 and
`CHEMBL237_Ki` under temporal at 0.727.

## 2. The pre-registered form of H2 has no predictive value

Spearman against per-pair miscoverage at nominal 0.90, n = 186 regression pairs.
Every statistic below is computable on unlabelled molecules.

| statistic | pooled rho | p | rand | scaf | temp | buti | umap |
|---|---|---|---|---|---|---|---|
| **test shift alone (pre-registered)** | **+0.061** | **0.41** | +0.12 | -0.34 | -0.38 | -0.26 | +0.05 |
| cal shift alone | +0.023 | 0.75 | | | | | |
| Wasserstein(cal, test) on shift | +0.292 | 5.2e-05 | +0.01 | +0.19 | -0.15 | +0.29 | +0.35 |
| mean shift gap (test - cal) | +0.283 | 8.9e-05 | +0.29 | +0.25 | -0.17 | +0.23 | +0.34 |
| q50 shift gap | +0.273 | 1.6e-04 | +0.10 | +0.15 | -0.17 | +0.27 | +0.39 |
| frac test beyond cal q90 | +0.251 | 5.6e-04 | +0.30 | +0.17 | -0.11 | +0.21 | +0.38 |
| KS(cal, test) on shift | +0.211 | 3.8e-03 | -0.09 | +0.02 | -0.17 | +0.23 | +0.28 |
| sd ratio test/cal | +0.032 | 0.67 | | | | | |

Mean test shift does not predict pair-level miscoverage (p = 0.41), and inside
scaffold, temporal and butina its sign is **negative**: pairs whose test
molecules sit further from training have *better* coverage.

MAE ratio reaches rho +0.864, but that is near-tautological - miscoverage occurs
precisely when test residuals exceed calibration residuals - and it requires test
labels, so it cannot serve as a deployable rule. Its value is confirming the
mechanism is plain residual inflation.

## 3. Mechanism: absolute distance is self-compensating

- Spearman(mean calibration shift, interval width) = **+0.598**
- Spearman(mean test shift, interval width) = +0.584

Distance from training inflates calibration residuals as well as test residuals,
so the interval widens with it and coverage is maintained. Only **asymmetry**
between the two partitions causes shortfall. This explains every anomalous sign
above, including umap: it has the highest absolute shift of all five regimes
(0.68) and yet near-benign miscoverage, because its calibration molecules are
just as distant as its test molecules.

## 4. The headline: conditional coverage, not marginal coverage

Coverage by per-molecule shift decile, pooled over 1,658,100 predictions.
Decile 0 = most similar to training, 9 = most distant.

| decile | nominal 0.80 | nominal 0.90 | nominal 0.95 | error rate vs nominal @ 0.90 |
|---|---|---|---|---|
| 0 | 0.8755 | 0.9466 | 0.9762 | 0.53x |
| 1 | 0.8465 | 0.9293 | 0.9681 | 0.71x |
| 2 | 0.8218 | 0.9141 | 0.9574 | 0.86x |
| 3 | 0.8011 | 0.8981 | 0.9476 | 1.02x |
| 4 | 0.7886 | 0.8888 | 0.9424 | 1.11x |
| 5 | 0.7735 | 0.8819 | 0.9376 | 1.18x |
| 6 | 0.7570 | 0.8718 | 0.9317 | 1.28x |
| 7 | 0.7325 | 0.8553 | 0.9217 | 1.45x |
| 8 | 0.7019 | 0.8316 | 0.9085 | 1.68x |
| 9 | 0.6446 | 0.7868 | 0.8770 | **2.13x** |

Monotone across all ten deciles at all three nominal levels, with no inversion.
The spread at nominal 0.90 is **16.0 points**, five times the largest marginal
shortfall in section 1.

**This is present under random splitting.** Random's marginal coverage is exactly
nominal, and its conditional spread is the largest of any regime
(0.954 -> 0.767). Exchangeability holds there by construction, so this is not a
distribution-shift effect at all - it is conformal's marginal guarantee
delivering precisely what it promises and nothing more.

The relative violation worsens as the promise tightens: at nominal 0.95 the
far-decile error rate is 2.46x nominal, at 0.90 it is 2.13x, at 0.80 it is 1.78x.

### Robustness

- **Within-pair, not pooling artefact**: 171 of 186 pairs show coverage declining
  with decile, 118 at rho <= -0.6, median within-pair rho **-0.752**.

  | regime | median rho | median near-far drop | fraction declining |
  |---|---|---|---|
  | random | -0.802 | 0.177 | 100% |
  | scaffold | -0.879 | 0.175 | 94.9% |
  | butina | -0.855 | 0.156 | 100% |
  | temporal | -0.509 | 0.076 | 86.7% |
  | umap | -0.474 | 0.079 | 76.9% |

  The effect is weakest exactly where intervals are already widest, consistent
  with section 3.

- **Model-family invariant**: rf and xgb agree at every decile to within 0.005
  (decile 0: 0.9456 / 0.9477; decile 9: 0.7845 / 0.7891). A property of
  conformal prediction on molecular data, not of the learner.

## 5. Refusal has an arithmetic ceiling; disclosure does not

| refuse most-shifted | retained | random | scaffold | temporal | butina | umap | ALL |
|---|---|---|---|---|---|---|---|
| 0% | 100% | 0.9011 | 0.8930 | 0.8650 | 0.8690 | 0.8711 | 0.8804 |
| 10% | 90% | 0.9121 | 0.9016 | 0.8676 | 0.8767 | 0.8774 | 0.8872 |
| 30% | 70% | 0.9276 | 0.9196 | 0.8768 | 0.8926 | 0.8798 | 0.9014 |
| 50% | 50% | 0.9377 | 0.9348 | 0.8833 | 0.9128 | 0.8955 | 0.9162 |

Declining the most-shifted 10% buys 0.7 points of marginal coverage. That ceiling
is arithmetic: the marginal deficit is only 2-3 points, so there is little to
recover. Refusal is the wrong deliverable.

Reliability **disclosure** is the right one. A user handed one interval cares
about that molecule's coverage, not the average: at decile 9 the true error rate
is 2.13x what the interval advertises, and the decile is computable before the
label is known.

## 6. What this changes in the manuscript plan

1. **H2 as pre-registered fails and must be reported failing.** Mean test shift
   does not predict pair-level miscoverage (rho +0.061, p = 0.41) and is
   wrong-signed in three of five regimes. The pair-level predictors that do work
   reach only rho ~0.29 pooled.
2. **The headline moves from marginal to conditional coverage.** The shift-induced
   marginal deficit is 2-3.5 points; the similarity-conditional spread is 16
   points and exists under exchangeability. The field is worried about the
   smaller of the two effects.
3. **The deliverable becomes per-molecule reliability disclosure, not refusal**,
   because the refusal ceiling is set by arithmetic and disclosure is not.

Marginal-versus-conditional coverage is textbook conformal theory, not a
discovery. The contribution is the measurement: its magnitude across 51
endpoints, five regimes and two model families; its predictability from an
unlabelled statistic; and the demonstration that it dominates the shift effect
the field is actually chasing.

## 7. Caveats

- Classical families only; D-MPNN (step 4.4) may behave differently, and H4
  concerns exactly that.
- Absolute-error nonconformity only. Normalised and Mondrian variants are Phase 5
  and will change the conditional picture - that is what they exist to do.
- Deciles are computed within split, so decile 9 under random is far closer to
  training in absolute terms than decile 9 under umap, yet shows lower coverage.
  Section 3 explains why; it is worth a figure.
- Classification endpoints (48 pairs) are excluded from every coverage number
  here; their nonconformity score is `1 - p_true` and needs separate treatment.
