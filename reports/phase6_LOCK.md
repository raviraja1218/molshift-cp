# Phase 6 LOCK

**Status: LOCKED** - 2026-12-14

- git commit: `0c10120c0d51de1a80d7f0359d04e379a37bd0a7-dirty`
- environment hash: `c6220ac38c38c48bbc538bbb90336c326f1fe1eda0ed6bde9b2343c48b423713`
- frozen: `results/weighted/`, `results/label_variance/`, 372 paths
- manifest: `locks/phase6.lock.json`, 403 files hashed
- verification: `(True, [])`
- verdicts: `reports/phase6_verdicts.md`

## Lock conditions

| condition | result |
|---|---|
| entry: manifests 1-5 verify | PASS |
| coverage-vs-shift curves carry per-decile counts and bootstrap CIs | PASS |
| written verdicts for H1, H2 and H3 | PASS |
| weight diagnostics report ESS for every cell | PASS |
| repair variants report coverage AND width cost AND abstention | PASS |
| direction decision recorded | PASS |
| per-molecule parquets reproduce the diagnostics CSV exactly | PASS |
| weighted conformal reduces to vanilla on random splits | PASS |
| a single flipped byte is detected | PASS |

## Bin occupancy

649,980 decile rows across both conventions. Smallest endpoint-split-decile
cell 1980 molecules; smallest single-run bin 1. Lock condition 1
requires sparse bins to be visible rather than silently pooled, so both numbers
are reported and no bin was dropped.

## The no-shift gate, re-derived

Random splits, nominal 0.90: mean |weighted - vanilla| = 0.0036 against a
0.005 threshold, median ESS fraction 0.9558, median domain
AUROC 0.5085. Weighted conformal reduces to split
conformal where there is no shift, which is what makes its behaviour under
shift interpretable.

## H3 at nominal 0.90, averaged over regimes

| variant        |   coverage |   frac_inf |   gain_among_finite |   width_ratio |
|:---------------|-----------:|-----------:|--------------------:|--------------:|
| vanilla        |     0.8808 |      0     |              0      |        1      |
| ens_sd         |     0.8917 |      0     |              0.0109 |        1.2472 |
| weighted       |     0.8762 |      0.045 |             -0.013  |        1.027  |
| shift_k5       |     0.8929 |      0     |              0.0121 |        1.0602 |
| guo_sim        |     0.8979 |      0     |              0.0171 |        1.1217 |
| mondrian_shift |     0.8879 |      0     |              0.007  |        1.0232 |

`gain_among_finite` is coverage gain counting only molecules that received a
finite interval. `frac_inf` is the fraction that did not. Reading coverage
without that column beside it reports abstention as repair.

## Verdicts in one line each

- **H1 supported.** Slope -0.01511 [-0.01673, -0.01353] against a permutation
  null of [-0.00827, +0.00879]; conditional spread 16.6 points, present under
  random splits.
- **H2 refuted as pre-registered, supported per molecule.** Endpoint-level
  Spearman +0.061 (p = 0.41); per-molecule decile-9 risk ratio 4.07x.
- **H3 supported for partition repair only.** Mondrian is the sole variant
  whose slope lies inside the null (-0.00209) at a 1.4-6% width cost;
  reweighting abstains, normalisation reverses the gradient.

Full reasoning, including the pre-registration error and the axis-specificity
limit, in `reports/phase6_verdicts.md`.

## To unfreeze

`chmod -R u+w results/weighted results/label_variance`, then re-run. Any change
invalidates `locks/phase6.lock.json`.
