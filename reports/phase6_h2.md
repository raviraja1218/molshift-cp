# Phase 6.3 - H2: does shift predict miscoverage?

Commit `97deb91dae1c`. 2,487,150 test molecules, 186 endpoint-split pairs, three model families.

## Verdict: the pre-registered form is REFUTED; the per-molecule form is SUPPORTED

The plan asks for "Spearman correlation between shift decile and miscoverage". That phrase conflates three questions with different answers, and the one the protocol pre-registered is the one that fails.

| question | answer |
|---|---|
| Given one unlabelled molecule, how much should its interval be distrusted? | **Strongly predictable.** Miscoverage rises 4.07x from the nearest decile to the furthest. |
| Given a target and regime, how much should that model's intervals be distrusted? | **Not predictable** from the pre-registered statistic (rho +0.061, p = 0.41). |
| Can a shift threshold recover coverage by refusing predictions? | **Bounded by arithmetic**, not by the statistic: +0.011 for refusing a tenth. |

## 1. Per molecule

|   decile |      n |   coverage |   miscoverage |   error_rate_vs_nominal |
|---------:|-------:|-----------:|--------------:|------------------------:|
|        0 | 249795 |     0.9461 |        0.0539 |                    0.54 |
|        1 | 248535 |     0.9291 |        0.0709 |                    0.71 |
|        2 | 248250 |     0.9145 |        0.0855 |                    0.85 |
|        3 | 248490 |     0.8983 |        0.1017 |                    1.02 |
|        4 | 248985 |     0.8882 |        0.1118 |                    1.12 |
|        5 | 248115 |     0.8794 |        0.1206 |                    1.21 |
|        6 | 248370 |     0.8696 |        0.1304 |                    1.3  |
|        7 | 248625 |     0.853  |        0.147  |                    1.47 |
|        8 | 248355 |     0.828  |        0.172  |                    1.72 |
|        9 | 249630 |     0.7804 |        0.2196 |                    2.2  |

Spearman(decile, covered) = -0.1388 over 2,487,150 molecules. The correlation looks small because the outcome is binary; the risk ratio is the interpretable form. An interval sold as 90% delivers **0.9461 for the nearest decile and 0.7804 for the furthest** - an error rate of 0.54x nominal at one end and 2.20x at the other.

### By regime

| regime   |   near_coverage |   far_coverage |   risk_ratio |   molecules |
|:---------|----------------:|---------------:|-------------:|------------:|
| random   |          0.9518 |         0.7672 |       4.8313 |      518505 |
| scaffold |          0.9555 |         0.7663 |       5.2488 |      518550 |
| temporal |          0.918  |         0.7988 |       2.4529 |      431400 |
| butina   |          0.968  |         0.7781 |       6.9294 |      518805 |
| umap     |          0.9318 |         0.7953 |       3.001  |      499890 |

**The far decile is equally badly covered in every regime** - 0.766 to 0.799, including random, where exchangeability holds by construction. What varies is the near end, which is why the risk ratio ranges from 2.45x (temporal) to 6.93x (butina). The regimes differ in how much the interval has already widened, not in how badly the most-shifted molecules fare.

### By family

| group   |   value |   risk_ratio |      n |
|:--------|--------:|-------------:|-------:|
| rf      | -0.1339 |       3.9337 | 829050 |
| xgb     | -0.1355 |       4.0113 | 829050 |
| dmpnn   | -0.147  |       4.2697 | 829050 |

Agreement to within 0.013 in rho and 0.34 in risk ratio. H4's negative again.

## 2. Per pair - and why the pre-registered statistic fails

| group                    |   value |   p_value |   n |
|:-------------------------|--------:|----------:|----:|
| test_shift               |  0.0614 |    0.4055 | 186 |
| cal_shift                |  0.0234 |    0.7509 | 186 |
| shift_gap                |  0.2834 |    0.0001 | 186 |
| wasserstein              |  0.2921 |    0.0001 | 186 |
| ks_stat                  |  0.2113 |    0.0038 | 186 |
| frac_test_beyond_cal_q90 |  0.2506 |    0.0006 | 186 |

Mean test shift - the statistic the protocol named - does not predict pair-level miscoverage, and inside scaffold (-0.34), temporal (-0.38) and butina (-0.26) its sign is negative: pairs whose test molecules sit further from training cover **better**.

The mechanism is the one H1 shows as a flatter slope. Distance from training inflates calibration residuals as well as test residuals, so the interval widens and compensates. Only the **asymmetry** between the two partitions causes shortfall, which is why the cal-test gap (+0.283) and Wasserstein distance between the two shift distributions (+0.292) are the only statistics here with real signal - and even they are modest.

## 3. Refusal has an arithmetic ceiling

| group        |   value |   gain |
|:-------------|--------:|-------:|
| refuse_0pct  |  0.8786 | 0      |
| refuse_10pct |  0.8896 | 0.011  |
| refuse_20pct |  0.8973 | 0.0186 |
| refuse_30pct |  0.9036 | 0.025  |
| refuse_40pct |  0.9093 | 0.0307 |
| refuse_50pct |  0.9153 | 0.0366 |

Declining the most-shifted decile of every pair buys **+0.011** of marginal coverage; declining half buys +0.037. The limit is not the quality of the statistic - it is that the marginal deficit being recovered is only 2 to 4 points, so there is little available however well molecules are ranked. Refusal is the wrong deliverable.

The right one is disclosure. The decile is computable before the label is known, and it moves the interval's true error rate between 0.54x and 2.20x of what the interval advertises. Reporting that number alongside the interval costs nothing and discards no molecules.

## Relation to published work

[Srivastava & Kassetty 2026](https://arxiv.org/abs/2611.01512) reach the refusal conclusion independently: a novelty gate performs about as well as ranking by point prediction (precision 0.607 against 0.615), and abstention tracks local label variance far more than novelty (Spearman 0.309 and 0.528 against 0.184 and 0.158). Two independent findings that similarity-based refusal underperforms is stronger than one.

Their result also names the analysis still missing here: **local label variance among the k nearest training neighbours**, as a competing predictor. Phase 3 stored k-NN distances but not the neighbour indices, so it requires one more pass over the frozen fingerprints. It is the one addition the Step 2.0 novelty memo recommended and it is not yet done.

## 4. A competing predictor: local label variance

Commit `2a8b65e1a708`. Variance of labels among the k = 10
nearest training neighbours, matching the definition in
[Srivastava & Kassetty 2026](https://arxiv.org/abs/2611.01512) so that agreement
or disagreement is about the finding and not a parameter choice. Computed for
2,487,150 test molecules over 186 pairs; Phase 3 stored k-NN distances but not
neighbour indices, so the neighbours were found again from the frozen
fingerprints.

### The ordering is the reverse of theirs

Median over 2,790 runs:

|                        |   median rho |
|:-----------------------|-------------:|
| rho_shift              |       0.1422 |
| rho_labelvar           |       0.1133 |
| partial_shift_given_lv |       0.1134 |
| partial_lv_given_shift |       0.0766 |
| rho_shift_lv           |       0.2648 |

Shift retains 80% of its association after controlling for label variance
(+0.1422 to +0.1134); label variance retains 68% after controlling for shift
(+0.1133 to +0.0766). Srivastava & Kassetty report the opposite pattern -
novelty collapsing to 0.067 and 0.047 while variance holds at 0.254 and 0.497.

### But we agree where exchangeability holds

| split    |   rho_shift |   rho_labelvar |   partial_shift_given_lv |   partial_lv_given_shift |   rho_shift_lv |
|:---------|------------:|---------------:|-------------------------:|-------------------------:|---------------:|
| random   |      0.1581 |         0.1921 |                   0.1067 |                   0.1458 |         0.3145 |
| scaffold |      0.1671 |         0.137  |                   0.1342 |                   0.0862 |         0.3105 |
| temporal |      0.0892 |         0.0594 |                   0.0766 |                   0.036  |         0.2544 |
| butina   |      0.1663 |         0.0922 |                   0.1547 |                   0.0489 |         0.2298 |
| umap     |      0.0864 |         0.0672 |                   0.0708 |                   0.0397 |         0.2492 |

On **random** splits local label variance is the better predictor (0.1921 against
0.1581, and partial 0.1458 against 0.1067). With no structural novelty to speak
of, what is left is local label noise, which is their finding. Under every
shifted regime shift dominates instead.

### Reconciliation and limits

Their outcome variable is the abstention score - interval width under CQR -
while the outcome here is actual miscoverage, which width is only a proxy for.
Their study covers two datasets and one model family, so per-pair correlations
carry wide uncertainty. Both studies agree the effects are weak: nothing in
either exceeds rho 0.19 at the pair level.

Binned pooled coverage makes the practical difference plain: deciles of shift
span 0.8087 to 0.9490
(spread 0.1655), deciles of local label variance span a spread of 0.1147. Shift
is the better single binner for disclosure, and the two are only modestly
correlated with each other (+0.2648), so they carry partly distinct information.

**Neither is strong enough to drive refusal**, which section 3 shows is bounded
by arithmetic in any case. Both are strong enough for disclosure, and reporting
the shift decile remains the cheaper of the two - it needs no labels at all,
whereas local label variance requires the training labels of a molecule's
neighbours.
