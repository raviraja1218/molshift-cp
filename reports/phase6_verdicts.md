# Phase 6 LOCK - hypothesis tests

Steps 6.1 to 6.5. Artefacts: `results/metrics/coverage_by_shift_decile.csv`
(649,980 rows), `h1_coverage_decay.csv`, `h2_shift_predicts_miscoverage.csv`,
`h2b_shift_vs_labelvar.csv`, `h3_repair.csv`, `h3_slopes.csv`,
`weight_diagnostics.csv`, `p6_weighted_summary.csv`,
`p6_shift_vs_labelvar.parquet`, `results/weighted/` (186 parquets),
`results/label_variance/` (186 parquets). Reports: `phase6_h1.md`,
`phase6_h2.md`, `phase6_weighted.md`, this file.

## Direction decision

**Measurement direction.** `decile_within_split` is primary; `decile_global` is
carried in the artefact but not used for headline numbers. The within-split
convention ranks a molecule against the other test molecules of its own pair.
The global convention uses Phase 3's fixed edges, which makes decile 9 under a
random split a far closer molecule in absolute terms than decile 9 under umap,
so pooling regimes under it mixes two different questions: it measured a
shallower slope (0.1434) and was non-monotone. Every coverage-vs-shift number
in this phase is within-split unless labelled otherwise.

**Framing direction.** Per the Step 2.0 novelty memo, the claim is not "we
measured conformal coverage under scaffold and cluster splits" - Guo 2026
(doi:10.1016/j.compbiolchem.2026.109371) did that on six targets with the same
quantile formula and the same fingerprints. The three findings that survive
that prior art are:

1. Conditional miscoverage is present under RANDOM splits, where exchangeability
   holds and the guarantee is not in question. Guo has no random arm, so this
   is not in the literature. Decile-9 coverage is 0.766-0.799 in every regime
   including random, against a marginal 0.8984.
2. The partition-versus-normalisation asymmetry, measured at 39 endpoints and
   five regimes rather than six targets and one.
3. Repair is axis-specific: a partition fixes the axis it partitions and
   nothing else.

## Verdicts

### H1 - coverage degrades as shift increases: SUPPORTED

Weighted least-squares slope of coverage on within-split shift decile, pooled
over 2,790 runs, bootstrapped over 39 endpoints: **-0.01511 [-0.01673,
-0.01353]** against an exact permutation null of **+0.00018 [-0.00827,
+0.00879]**. The interval excludes zero and lies wholly outside the null band.

Marginal coverage at nominal 0.90 falls random 0.8983, scaffold 0.8937, umap
0.8749, butina 0.8743, temporal 0.8629 - a 3.5-point spread. Conditional
coverage falls **0.9461 to 0.7804**, a 16.6-point spread, monotone at all three
nominal levels. Within endpoint-split pairs, 173 of 186 decline, median
Spearman -0.806. Per regime the slope is random -0.01674, scaffold -0.01811,
butina -0.01880, temporal -0.01070, umap -0.01021.

The marginal gap understates the problem by a factor of roughly five. That is
the textbook marginal-versus-conditional distinction; what this phase supplies
is its magnitude on a benchmark scale, and the fact that it does not vanish
when exchangeability holds.

### H2 - miscoverage is predictable from similarity before labels are known: PRE-REGISTERED FORM REFUTED, DEPLOYABLE FORM SUPPORTED

The pre-registered statistic - endpoint-level Spearman between mean test shift
and marginal miscoverage - is **+0.061, p = 0.41**. Refuted, and reported as
refuted rather than replaced after the fact.

The per-molecule form holds. A decile-9 molecule carries **4.07x** the
miscoverage risk of a decile-0 molecule. Decile-9 coverage is 0.766-0.799 in
every regime. Refusing the single worst decile raises coverage by +0.0110.

These are not in conflict: shift does not predict WHICH ENDPOINT will miscover -
endpoint-level miscoverage is dominated by label noise and endpoint difficulty -
but it does predict WHICH MOLECULE will. The deployable rule is per-molecule
refusal, not per-endpoint trust. The pre-registered statistic asked the wrong
question, and that is recorded as a pre-registration error, not a null result.

Against label variance as a competing explanation (6.3b): Spearman with
miscoverage is shift +0.1422 against label variance +0.1133; partial shift
given label variance +0.1134, partial label variance given shift +0.0766. Shift
survives control, which reverses the ordering reported by Srivastava & Kassetty
2026 (arXiv 2611.01512) - except on random splits, where label variance wins
(0.1921 against 0.1581).

### H3 - repair variants recover coverage: PARTIALLY SUPPORTED, partition only

All five variants fitted on identical within-split deciles at nominal 0.90,
against the same exact permutation null:

| variant | slope | 95% CI | vs null | pooled spread | width cost |
|---|---:|---|---|---:|---|
| vanilla | -0.01511 | [-0.01673, -0.01353] | outside | +0.1656 | - |
| weighted | -0.01206 | [-0.01358, -0.01058] | outside | +0.1349 | 1.00-1.11x, abstains |
| mondrian_shift | -0.00209 | [-0.00350, -0.00074] | **INSIDE** | **+0.0223** | 1.01-1.06x |
| shift_k5 | +0.01238 | [+0.01016, +0.01457] | outside, reversed | -0.1407 | 1.01-1.09x |
| guo_sim | +0.01493 | [+0.01304, +0.01662] | outside, reversed | -0.1514 | 1.04-1.27x |

`ens_sd` has no per-run slope because the Phase 5.3 artefact it comes from
carries no endpoint identifier; its pooled spread is **+0.0545** at a 1.28-1.43x
width cost, the largest of any variant.

**Mondrian region-conditional conformal is the only variant whose slope is
indistinguishable from no shift dependence at all**, and it achieves that at a
1.4-6% width cost with zero fallback regions across 510 of 558 cells at the
full ten regions. That is the repair.

**Weighted conformal does not repair, and on severe splits it abstains.** A test
molecule whose weighted quantile is infinite receives no interval but counts as
covered. At nominal 0.90, umap reads +0.0161 over vanilla with 19.0% of test
molecules infinite; among molecules that received an interval it is **-0.0117**.
At nominal 0.95, 36.5% are infinite and +0.0106 becomes -0.0120. Honest gains
among finitely-predicted molecules: butina +0.0078, random +0.0021, umap
-0.0117, scaffold -0.0280, temporal -0.0353. Median ESS fraction is 0.0152 to
0.0390 on the shifted regimes; half of all cells sit below 0.05. The splits
these benchmarks use are built to make train and test chemistry disjoint, which
is precisely the condition under which the density ratio is not estimable. This
is a replication failure against CoDrug 2023's reported 35% coverage-gap
reduction, attributed to split severity rather than implementation - the module
passes 180 constant-weight known-answer cases exactly and its no-shift gate at
|difference| 0.0036.

**Similarity normalisation overshoots into reversal**, reproducing Guo's own
finding at scale: his normalised predictor over-covers the least similar
quartile (0.980) and under-covers the most similar (0.792); here the slope flips
sign outright, +0.01493 for his statistic and +0.01238 for ours.

**The limit that bounds all of it: repair is axis-specific.** Mondrian
partitions on shift and flattens the shift axis by 87%. On activity quartiles it
cuts the spread by 6%: vanilla reads 0.793/0.970/0.970/0.779 and the top
quartile stays at 0.779. Guo reports 0.859/0.984/0.961/0.787 on the same axis,
so the pattern replicates independently. A partition fixes the axis it
partitions. Nothing in this phase touches the activity axis, and no variant
tested here would.

## Lock conditions

1. **Coverage-vs-shift curves with CIs and per-decile counts.** PASS -
   `coverage_by_shift_decile.csv` carries `n` and `n_covered` in all 649,980
   rows across both conventions. 1,860 endpoint-split-decile cells, none below
   40, smallest 165; smallest single-run bin 11. CIs in `h1_coverage_decay.csv`
   and `h3_slopes.csv` bootstrap over 39 endpoints.
2. **Written verdicts for H1, H2, H3.** PASS - above, including the
   pre-registration error recorded as such.
3. **Weight diagnostics with ESS.** PASS - `weight_diagnostics.csv`, 8,370
   cells with `ess_cal`, `ess_frac`, `auroc_domain`, `c_selected`, `w_max`,
   `n_infinite_q`.
4. **Repair reports coverage AND width cost.** PASS - `h3_repair.csv` carries
   `width_ratio` and `frac_inf` for every variant-split-alpha cell, and
   `gain_among_finite` beside `gain_as_reported` so abstention cannot be read
   as repair.
5. **Direction decision.** PASS - above, both measurement and framing.
6. **Manifest committed.** See `locks/phase6.lock.json`.

## Carried forward

- D24: Phase 6 artefacts live in `results/weighted/`; `results/conformal/` is
  frozen by the Phase 5 lock and refused the write.
- `results/weighted/` (46 MB) and `results/label_variance/` are gitignored;
  integrity rests on the lock manifest hashes, and there is still no git remote.
- `ens_sd` lacks per-run slopes. Recomputing it on Phase 6.1's bins would close
  the last gap in the H3 table.
- The activity axis is unrepaired and unaddressed by any variant tested.
- Scaffold-balanced coverage is not reported anywhere in this project; Guo finds
  reversals under it (ABL1 0.911 against 0.886), so it is a protocol gap.
