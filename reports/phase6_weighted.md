# Phase 6.4 - covariate-shift-weighted conformal prediction

Deliverables: `results/weighted/{endpoint_id}__{split}__weighted.parquet` (186
files, per-molecule thresholds and weights) and
`results/metrics/weight_diagnostics.csv` (8,370 cells). Path divergence from
the plan recorded as D24. Regression endpoints only; 186 endpoint-split pairs,
three model families, three seeds, three nominal levels.

Per the Step 2.0 novelty memo this replicates CoDrug (Laghuvarapu et al. 2023,
doi:10.52202/075280-1641) and enters the benchmark as a comparator, not a
contribution.

## Method

A logistic-regression domain classifier separates training from test inputs on
ECFP4 2048-bit fingerprints. Importance weights are w(x) = g(x)/(1-g(x)), and
the calibration quantile is taken under those weights following Tibshirani et
al. 2019, computed per test molecule because the normalisation includes that
molecule's own weight. Effective sample size is reported for every cell.

## Three corrections, each forced by a failed check

The first implementation failed its own validation gate (+0.021 coverage on
random splits, where the method must reduce to vanilla split conformal).
Diagnosis found three separate faults:

1. **Calibration molecules were on the wrong side of the classifier.** v1 fit
   train vs (cal + test). Calibration data is drawn from the training
   distribution - reweighting it to resemble test is the whole method - so it
   belongs with train, and is scored out-of-sample by fold models that never
   saw it. v1's weights were misspecified for every shifted regime.

2. **The classifier was unregularised.** C=1.0 on 2048 raw bits returned ESS
   fraction 0.1302 at AUROC 0.5303 on random splits: no discriminative signal,
   yet 87% of the calibration set destroyed. That is confident fitting of fold
   noise. C is now selected per endpoint-split by out-of-fold log loss on the
   domain task, a criterion blind to any coverage outcome. It chose C=0.01 on
   random splits and C=1.0 on all four shifted regimes - the classifier
   detecting its own signal, not a hyperparameter tuned until the gate passed.

3. **An off-by-one at exact ties.** With constant weights the required
   weighted mass lands exactly on cumw[k-1], and drift in the cumulative sum
   (relative error ~ n*eps) can push it above, costing one order statistic.
   This is the same fault this project proved in crepes in Phase 5.2, and the
   same class as the Phase 4 quantile error. A relative tolerance of 1e-11
   sits about two orders above the drift at n=2000 and eight orders below any
   non-degenerate weight share. Known-answer tests: 180 constant-weight cases
   exact, and 200 cases with weights spanning six orders of magnitude confirm
   the tolerance crosses no real boundary.

Both runs after the fix produced a byte-identical diagnostics CSV, and
coverage recomputed from the per-molecule parquets matches it exactly.

## Validation gate

On random splits, median domain AUROC 0.5085, median ESS fraction 0.9558,
weighted coverage 0.9005 against vanilla 0.8984, mean absolute difference
0.0036 against a 0.005 threshold. PASS.

## Finding: on severe splits the method abstains rather than repairs

A test molecule whose weighted quantile is +infinity receives no finite
interval. It is nonetheless counted as covered, and it is excluded from any
mean interval width. Coverage must therefore be read twice - once as reported,
once among molecules that actually received an interval.

At nominal 0.90, coverage gain over vanilla split conformal:

| split    | infinite | as reported | among finite |
|----------|---------:|------------:|-------------:|
| random   |     0.0% |     +0.0021 |      +0.0021 |
| butina   |     0.4% |     +0.0087 |      +0.0078 |
| umap     |    19.0% |     +0.0161 |      -0.0117 |
| scaffold |     0.5% |     -0.0272 |      -0.0280 |
| temporal |     2.5% |     -0.0229 |      -0.0353 |

The umap gain is abstention. At nominal 0.95 the effect is larger: 36.5% of
umap test molecules receive no interval and the reported +0.0106 becomes
-0.0120. In 41% of umap cells at that level, over half the test set is
unpredicted.

So weighted conformal repairs coverage in one of four shifted regimes
(+0.0078 on butina, at a 7.1% width cost) and makes it worse in the other
three, worst on temporal at -0.0353.

## Why: the density ratio is not estimable here

Median ESS fraction is 0.0152 on scaffold, 0.0211 on temporal, 0.0292 on umap
and 0.0390 on butina - the effective calibration set is under 4% of its real
size. Half of all cells sit below 0.05. Domain AUROC is 0.9009 to 0.9990 on
the shifted regimes, rising to 0.9990 on umap, which Phase 3 independently
showed has 0% near-duplicate leakage on 50 of 51 pairs.

The splits these benchmarks use are constructed to make training and test
chemistry disjoint. A classifier that separates them perfectly yields weights
concentrated on a handful of calibration molecules, and a weighted quantile
estimated from a handful of molecules is unstable in the direction that
produces infinite intervals. The assumption weighted conformal needs -
overlapping support, an estimable density ratio - is the assumption these
split regimes are designed to violate. Spearman correlation between ESS
fraction and infinite fraction is -0.433: one degeneracy, two symptoms.

This is a replication failure against CoDrug's reported 35% coverage-gap
reduction, and the stated reason is the split construction rather than the
method's implementation, which passes its known-answer tests and its
no-shift gate.

## Consequence for H3

Partition-based repair and reweighting-based repair are not comparable in
outcome. Mondrian conformal (Phase 5.4) cut the conditional coverage spread to
+0.0215 and drove the shift slope inside the permutation null, at a 1.4-4.6%
width cost and with zero fallbacks. Weighted conformal repairs one regime
marginally and harms three. Both appear in the H3 table in step 6.5 with the
width cost and the infinite fraction stated for each.
