# Phase 8 LOCK

**Status: LOCKED** - 2026-12-18

- git commit: `0af9268b47dd401bd0a19fddb85584c0292a69fa-dirty`
- environment hash: `c6220ac38c38c48bbc538bbb90336c326f1fe1eda0ed6bde9b2343c48b423713`
- frozen: `results/metrics/ablations/`, 2 paths
- manifest: `locks/phase8.lock.json`, 17 files hashed
- verification: `(True, [])`

## Lock conditions

| condition | result |
|---|---|
| entry: manifests 1-7 verify | PASS |
| all three null controls behave as expected | PASS |
| y-scrambled runs show chance-level accuracy | PASS |
| y-scrambled coverage is nominal on random splits | PASS |
| ablation grid complete, or missing cells listed with reasons | PASS |
| confirmatory and exploratory separated | PASS |
| pre-registration status recorded honestly | PASS |
| multiplicity correction applied and NAMED IN THE OUTPUT FILE | PASS |

## Null controls

| control | result |
|---|---|
| 8.1 y-scramble, chance accuracy | median R2 -0.0141, max +0.0333, 0 above 0.05; AUROC 0.5003 |
| 8.1 y-scramble, coverage | 0.8061 / 0.9036 / 0.9525 against 0.80 / 0.90 / 0.95 |
| 8.2 shift permutation | observed -0.01511, permuted +0.00001 - a collapse of 2,071x |
| 8.3 duplicate injection | 0.9867 detected at or above 0.90; 0.0000 flagged below it |

A defect surfaced by 8.3 and recorded in `reports/phase8_nulls.md`:
`similarity.tanimoto_block` computes in float32, and 23 of 922 near-duplicate
flags in the Phase 3 audit reverse under exact integer arithmetic. All 23 run
one way - the audit MISSES true near-duplicates - so it under-reports leakage,
which is the direction that flatters the project. Bounded, descriptive, consumed
by no hypothesis test, and carried to Phase 9.

## Final statistics

9 comparisons; 8 corrected together by Holm-Bonferroni.

| id   | tier                    | hypothesis   |   effect_size |      p_raw |   p_corrected |
|:-----|:------------------------|:-------------|--------------:|-----------:|--------------:|
| C1   | confirmatory            | H2           |      0.061354 |   0.405464 |         1     |
| P1   | prespecified-hypothesis | H1           |     -1        |   0        |         0     |
| P2   | prespecified-hypothesis | H3           |     -1        |   0        |         0     |
| P3   | prespecified-hypothesis | H3           |     -0.815385 |   1e-06    |         8e-06 |
| P4   | prespecified-hypothesis | H3           |     -0.202564 |   0.27668  |         1     |
| P5   | prespecified-hypothesis | H3           |     -0.092308 |   0.62401  |         1     |
| P6   | prespecified-hypothesis | H4           |      0.230769 |   0.214257 |         1     |
| P7   | prespecified-hypothesis | H4           |      0.005128 |   0.983491 |         1     |
| E1   | exploratory             | H2           |      4.07036  | nan        |       nan     |

### Verdicts after correction

- **H1 supported.** Per-endpoint slope below zero in all 39 endpoints
  (rank-biserial -1), corrected p = 1.46e-11.
- **H2 refuted in its confirmatory form.** The one statistic fixed before the
  data were seen: rho = 0.0614, corrected p = 1.000.
  Its per-molecule form is **exploratory** and labelled so.
- **H3 supported for partition repair only.** Mondrian reduces |conditional
  spread| in every endpoint (corrected p = 2.55e-11); weighted conformal
  weakly (7.69e-06); **neither normalised variant is distinguishable from
  vanilla** once the comparison is made on distance from zero rather than
  signed spread, which is the correction that matters here.
- **H4 refuted.** Corrected p = 1.000 and 1.000.

## The |spread| correction

The H3 comparisons were first run on signed conditional spread, under which
`guo_sim` moving from +0.166 to -0.150 scored as a large improvement. It is not
one: the variant overshoots to being equally wrong in the other direction. H3
asks whether a variant drives the spread toward zero, so the statistic is
|spread|. Under it, both normalised variants lose significance entirely.

## Pre-registration

No prospective pre-registration exists. `reports/preregistration_retrospective.md`
records what the repository can prove - hypotheses named at `b999ec8` two days
before any model was trained, ClinTox and HIV excluded to protect H4 five days
before it was tested, and the H2 statistic reported as failing at `ecd61fc` a
day before its replacement was computed - and classifies every comparison
accordingly. One test qualifies as confirmatory, and it failed.

## To unfreeze

`chmod -R u+w results/metrics/ablations`, then re-run.
