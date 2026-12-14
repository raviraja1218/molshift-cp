# Phase 6.2 - H1: does coverage degrade with shift?

Commit `f5e046bde805`. Weighted least-squares slope of coverage on within-split shift decile, one fit per (endpoint, split, model, seed); bootstrap over endpoints, which is the unit of independence.

## Verdict: SUPPORTED, and not as a shift phenomenon

Coverage falls **0.0151 per shift decile** (95% CI [-0.0168, -0.0134]) under vanilla split conformal at nominal 0.90, against a permuted-shift null of +0.0002 [-0.0083, +0.0088]. The real slope lies outside the null interval, so the gradient is not an artefact of binning.

The qualification matters more than the result. **The slope is steepest on random splits** (-0.01674), where exchangeability holds by construction and marginal coverage is exact. H1 as the protocol framed it - coverage degrades because realistic splits break exchangeability - is not what the data shows. Coverage degrades with similarity whether or not exchangeability holds, because the guarantee was only ever marginal.

## Slopes

| family   |   n_runs |    slope |    ci_lo |    ci_hi |   null_mean |   null_lo |   null_hi |
|:---------|---------:|---------:|---------:|---------:|------------:|----------:|----------:|
| all      |     2790 | -0.01511 | -0.01676 | -0.01339 |     0.00018 |  -0.00827 |   0.00879 |
| rf       |      930 | -0.01479 | -0.01681 | -0.01293 |     0.00018 |  -0.00827 |   0.00879 |
| xgb      |      930 | -0.0145  | -0.01626 | -0.01271 |     0.00018 |  -0.00827 |   0.00879 |
| dmpnn    |      930 | -0.01605 | -0.01777 | -0.01431 |     0.00018 |  -0.00827 |   0.00879 |

The three model families agree to within 0.0016 - a third independent confirmation of H4's negative, now per decile and with intervals.

## By regime

| regime   |    slope |    ci_lo |    ci_hi |   marginal_coverage |   n_runs |
|:---------|---------:|---------:|---------:|--------------------:|---------:|
| random   | -0.01674 | -0.01816 | -0.0153  |             0.89836 |      585 |
| scaffold | -0.01811 | -0.02116 | -0.01524 |             0.89368 |      585 |
| temporal | -0.0107  | -0.01482 | -0.00661 |             0.86296 |      450 |
| butina   | -0.0188  | -0.02196 | -0.01579 |             0.87435 |      585 |
| umap     | -0.01021 | -0.01376 | -0.00689 |             0.87478 |      585 |

All five slopes are negative and exclude zero. The ordering is the informative part: the two regimes with the **widest** intervals, temporal and umap, have the **flattest** gradients. Distance from training inflates calibration residuals as well as test residuals, so the interval widens and absorbs part of the conditional variation. The same mechanism that makes mean test shift a useless pair-level predictor of miscoverage (Spearman +0.06, Phase 4) shows up here as a flatter slope.

## The repair, as a slope

| family   |   n_runs |    slope |    ci_lo |    ci_hi |   null_lo |   null_hi | outside_null   |
|:---------|---------:|---------:|---------:|---------:|----------:|----------:|:---------------|
| all      |     2790 | -0.00209 | -0.00357 | -0.00072 |  -0.00844 |   0.00825 | False          |
| rf       |      930 | -0.00238 | -0.00416 | -0.0006  |  -0.00844 |   0.00825 | False          |
| xgb      |      930 | -0.00188 | -0.00362 | -0.00028 |  -0.00844 |   0.00825 | False          |
| dmpnn    |      930 | -0.00202 | -0.00328 | -0.00072 |  -0.00844 |   0.00825 | False          |

Shift-decile Mondrian reduces the slope from -0.0151 to **-0.0021**, and that residual slope falls *inside* the permutation null band [-0.0084, +0.0083]. The gradient is not merely smaller after repair; it is no longer distinguishable from permuted shift. This is the H3 result arriving early, and it is stronger than a reduction in spread.

## Method notes

**Decile convention.** Within-split deciles are primary. Under vanilla conformal the interval width is constant within a (pair, seed), so a within-split decile measures a molecule's position relative to its own calibration set and nothing else. Global deciles pool pairs of differing width - a global decile 9 is mostly umap and butina molecules whose intervals are wide because their calibration sets are themselves shifted - which flattens the pooled gradient to +0.1434 and makes it non-monotone at deciles 7 and 8. Both conventions are in `coverage_by_shift_decile.csv`.

**The null control.** Permuting shift within a run while holding the covered vector fixed is exactly a random partition of that run's covered molecules into bins of the observed sizes, so the permutation null is a multivariate hypergeometric draw and is simulated exactly from the aggregated counts. The control was specified in the manuscript plan and had not been run before now.

**Bin counts.** Pooled deciles hold roughly 249,000 molecules each; of the 1,860 endpoint-split-decile cells none holds fewer than 40 and the smallest holds 165. A single run's decile can hold as few as 11, which is why the intervals above come from the seed and endpoint dimensions rather than from within-bin binomial counts.
