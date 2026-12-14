# Phase 5 LOCK

**Status: LOCKED** - 2026-12-14

- git commit: `3fd6a9f43a727586285d16ecb1f7a41f8155dcae-dirty`
- environment hash: `c6220ac38c38c48bbc538bbb90336c326f1fe1eda0ed6bde9b2343c48b423713`
- frozen: `results/conformal/`, 5 paths
- manifest: `locks/phase5.lock.json`, 752 files hashed
- verification: `(True, [])`

## Lock conditions

| condition | result |
|---|---|
| correctness gate: random-split coverage within 2 MC of nominal, every variant and level | PASS |
| from-scratch agrees with an independent library on random splits | PASS |
| coverage and efficiency exist for every cell, no nulls | PASS |
| Mondrian regions hold at least 20 calibration points, or the count is reduced and recorded | PASS |
| interval widths finite everywhere | PASS |
| zero-width cells are classification empty sets, investigated not clipped | PASS |
| every variant reduces to vanilla where theory requires it | PASS |
| a single flipped byte is detected | PASS |

### The correctness gate in full

|   alpha | variant        |   coverage |   nominal |   two_mc | pass   |
|--------:|:---------------|-----------:|----------:|---------:|:-------|
|    0.2  | ens_sd         |     0.7995 |      0.8  |   0.0269 | True   |
|    0.2  | guo_sim        |     0.7981 |      0.8  |   0.0269 | True   |
|    0.2  | mondrian_shift |     0.8056 |      0.8  |   0.0269 | True   |
|    0.2  | shift_k5       |     0.7985 |      0.8  |   0.0269 | True   |
|    0.2  | vanilla        |     0.8006 |      0.8  |   0.0269 | True   |
|    0.1  | ens_sd         |     0.8995 |      0.9  |   0.0202 | True   |
|    0.1  | guo_sim        |     0.8988 |      0.9  |   0.0202 | True   |
|    0.1  | mondrian_shift |     0.9034 |      0.9  |   0.0202 | True   |
|    0.1  | shift_k5       |     0.8974 |      0.9  |   0.0202 | True   |
|    0.1  | vanilla        |     0.8984 |      0.9  |   0.0202 | True   |
|    0.05 | ens_sd         |     0.9496 |      0.95 |   0.0146 | True   |
|    0.05 | guo_sim        |     0.9502 |      0.95 |   0.0146 | True   |
|    0.05 | mondrian_shift |     0.9538 |      0.95 |   0.0146 | True   |
|    0.05 | shift_k5       |     0.9486 |      0.95 |   0.0146 | True   |
|    0.05 | vanilla        |     0.9486 |      0.95 |   0.0146 | True   |

Exchangeability holds by construction on a random split, so every variant must
reproduce nominal coverage there. All 15 combinations pass, which is
what makes the degradation measured under shift interpretable as a finding
rather than a bug.

## Inventory

|                                  |   cells |
|:---------------------------------|--------:|
| ('classification', 'class_cond') |    1980 |
| ('classification', 'marginal')   |    2160 |
| ('regression', 'ens_sd')         |    1674 |
| ('regression', 'guo_sim')        |    8370 |
| ('regression', 'mondrian_shift') |    8370 |
| ('regression', 'shift_k5')       |    8370 |
| ('regression', 'vanilla')        |    8370 |

33,480 regression cells are
per seed. 1,674 are ensemble-only: `ens_sd` normalises
the ensemble mean, because the spread of five seeds cannot be used to normalise
one of those same seeds. The seed column is -1 there rather than faked, so Phase
6's across-seed intervals will simply exclude that variant.

## Coverage at nominal 0.90

| split    |   ens_sd |   guo_sim |   mondrian_shift |   shift_k5 |   vanilla |
|:---------|---------:|----------:|-----------------:|-----------:|----------:|
| random   |   0.8995 |    0.8988 |           0.9034 |     0.8974 |    0.8984 |
| scaffold |   0.8985 |    0.9019 |           0.9014 |     0.8985 |    0.8937 |
| temporal |   0.8826 |    0.9016 |           0.8734 |     0.8918 |    0.863  |
| butina   |   0.8876 |    0.9057 |           0.886  |     0.8971 |    0.8743 |
| umap     |   0.8904 |    0.8815 |           0.875  |     0.8799 |    0.8748 |

## Mean interval width at 0.90 (raw-scale endpoints excluded)

| split    |   ens_sd |   guo_sim |   mondrian_shift |   shift_k5 |   vanilla |
|:---------|---------:|----------:|-----------------:|-----------:|----------:|
| random   |    2.805 |     2.505 |            2.365 |      2.455 |     2.313 |
| scaffold |    3.771 |     3.448 |            3.09  |      3.214 |     3.032 |
| temporal |    4.28  |     3.989 |            3.577 |      3.724 |     3.416 |
| butina   |    4.323 |     4.046 |            3.523 |      3.649 |     3.398 |
| umap     |    4.542 |     3.738 |            3.651 |      3.723 |     3.647 |

## What the variants do

| variant | conditional spread by shift decile | marginal coverage | width cost |
|---|---|---|---|
| vanilla | +0.1660 | worst (0.863 temporal) | - |
| ens_sd | +0.0545 | 0.883-0.900 | 25-29% |
| shift_k5 | -0.1388 (reversed) | 0.880-0.899 | 3-9% |
| guo_sim | -0.1503 (reversed) | **best, 0.882-0.906** | 16-18% |
| mondrian_shift | **+0.0215** | 0.873-0.903 | 1.4-4.6% |

No variant is best on both axes. Mondrian gives the flattest conditional
coverage at the lowest width cost; `guo_sim` gives the best marginal coverage and
reverses the conditional gradient.

## Recorded deviations and caveats

1. **`shift_k5` as a difficulty estimator is circular** - it is the same
   quantity Phase 6 uses as its analysis variable. Read that arm as a method
   comparison, never as evidence about shift. `guo_sim` is the less circular of
   the two similarity estimators.
2. **`ens_sd` is near-uninformative on temporal** (Spearman against error 0.035).
   Normalising by it there approaches dividing by noise.
3. **Mondrian repairs only the axis it partitions.** Coverage by activity
   quartile is 0.793 / 0.970 / 0.970 / 0.779 under vanilla and
   0.820 / 0.966 / 0.967 / 0.788 under shift-partitioned Mondrian - a 6%
   reduction in spread against 87% on the shift axis.
4. **crepes disagrees with this module on 75 of 1,770 cells** because of a
   float-truncation off-by-one in its own quantile index. MAPIE agrees exactly
   on all 1,095 cells checked. Agreement is claimed against the formula.
5. **420 classification cells contain at least one empty prediction
   set** (max rate 0.509). Empty sets are the classification analogue of an
   infinite interval and are reported, never suppressed. No regression cell has
   a zero or infinite width.
6. **Per-run conformal outputs are thresholds, not per-molecule flags.** Scores
   and sigmas already live in frozen Phase 3 and 4 artefacts, so per-molecule
   coverage is `score <= q * sigma`, reconstructed where Phase 6 needs it. This
   departs from the plan's `{...}__normalised__{estimator}.parquet` naming,
   which read literally is 2,106 files of derivable flags.

## Carried into Phase 6

1. `results/conformal/coverage.csv` and `efficiency.csv` are the inputs. Phase 6
   joins them to per-molecule shift and bins into deciles.
2. **Two independent axes of conditional failure are already known**: shift
   (spread 0.166) and activity (0.191). H1 and H2 concern the first; the second
   is unaddressed by any variant here and belongs in the H3 verdict.
3. The weighted-conformal arm (6.4) is a replication of CoDrug 2023, per the
   Step 2.0 memo, and should be framed as a comparator.
4. Entry check: `manifest.require("1","2","3","4","5")`.

## To unfreeze

`chmod -R u+w results/conformal`, then re-run. Any change invalidates
`locks/phase5.lock.json`.
