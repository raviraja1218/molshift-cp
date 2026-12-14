# Phase 5.3 - normalised conformal

Commit `da3b8a38a4cb`. 6,696 cells, 497,430 test molecules, three difficulty estimators plus vanilla, at nominal 0.80 / 0.90 / 0.95.

## The result in one table

Conditional coverage by per-molecule shift decile at nominal 0.90. Decile 0 is nearest to training.

|   decile |   vanilla |   ens_sd |   shift_k5 |   guo_sim |
|---------:|----------:|---------:|-----------:|----------:|
|        0 |    0.9457 |   0.917  |     0.788  |    0.7941 |
|        1 |    0.9296 |   0.9108 |     0.8561 |    0.843  |
|        2 |    0.9137 |   0.9043 |     0.8752 |    0.8695 |
|        3 |    0.8968 |   0.8953 |     0.8845 |    0.8841 |
|        4 |    0.8873 |   0.8942 |     0.8973 |    0.9008 |
|        5 |    0.878  |   0.8899 |     0.9062 |    0.9131 |
|        6 |    0.8689 |   0.8861 |     0.9177 |    0.9266 |
|        7 |    0.8519 |   0.8791 |     0.924  |    0.9364 |
|        8 |    0.8273 |   0.8707 |     0.9263 |    0.9412 |
|        9 |    0.7798 |   0.8625 |     0.9268 |    0.9444 |

| estimator | near | far | spread | behaviour |
|---|---|---|---|---|
| vanilla | 0.9457 | 0.7798 | +0.1660 | undercovers far |
| ens_sd | 0.9170 | 0.8625 | +0.0545 | undercovers far |
| shift_k5 | 0.7880 | 0.9268 | -0.1388 | **overcorrects** |
| guo_sim | 0.7941 | 0.9444 | -0.1503 | **overcorrects** |

## Two findings

**1. Similarity normalisation reverses the gradient; it does not fix it.** Both similarity-based estimators overcorrect: `guo_sim` covers 0.9444 at the far end against 0.7941 at the near end, and `shift_k5` behaves the same way. The conditional failure is not removed, it is moved to the opposite end of the similarity range.

This reproduces [Guo 2026](https://doi.org/10.1016/j.compbiolchem.2026.109371) directly. His similarity-normalised intervals cover 0.980 in the least-similar quartile and 0.792 in the most-similar; by decile quartile ours give 0.9428 and 0.8355. Same direction, same reversal, smaller magnitude, on 497,430 molecules against his six targets.

**2. Ensemble variance flattens the gradient without reversing it.** Spread falls from 0.1660 to 0.0545 - a three-fold reduction - and coverage stays monotone in the right direction at every decile. No other estimator does this.

The mechanism is that similarity is a property of the input alone, so it widens intervals by distance whether or not the model actually errs more there. Ensemble spread is a property of the model's own disagreement. Its rank correlation with error is lower (median 0.125 against 0.178) but it is better *scaled* to error magnitude, which is what normalisation needs.

## The marginal/conditional trade, stated as a method choice

Marginal coverage at nominal 0.90:

| split    |   vanilla |   ens_sd |   shift_k5 |   guo_sim |
|:---------|----------:|---------:|-----------:|----------:|
| random   |    0.8977 |   0.8995 |     0.8972 |    0.8983 |
| scaffold |    0.8935 |   0.8985 |     0.8987 |    0.9019 |
| temporal |    0.8616 |   0.8826 |     0.8907 |    0.9    |
| butina   |    0.8729 |   0.8876 |     0.8971 |    0.9055 |
| umap     |    0.8741 |   0.8904 |     0.8786 |    0.8806 |

Mean interval width (raw-scale endpoints excluded), and cost relative to vanilla:

| split    |   vanilla |   ens_sd |   shift_k5 |   guo_sim |
|:---------|----------:|---------:|-----------:|----------:|
| random   |     2.243 |    2.805 |      2.38  |     2.44  |
| scaffold |     2.979 |    3.771 |      3.154 |     3.39  |
| temporal |     3.357 |    4.28  |      3.67  |     3.892 |
| butina   |     3.351 |    4.323 |      3.567 |     3.949 |
| umap     |     3.581 |    4.542 |      3.671 |     3.697 |

| split    |   vanilla |   ens_sd |   shift_k5 |   guo_sim |
|:---------|----------:|---------:|-----------:|----------:|
| random   |         1 |    1.25  |      1.061 |     1.088 |
| scaffold |         1 |    1.266 |      1.059 |     1.138 |
| temporal |         1 |    1.275 |      1.093 |     1.159 |
| butina   |         1 |    1.29  |      1.064 |     1.178 |
| umap     |         1 |    1.268 |      1.025 |     1.032 |

`guo_sim` restores marginal coverage to nominal on the two regimes where vanilla fails most (temporal 0.8616 to 0.9000, butina 0.8729 to 0.9055) at 16-18% extra width, and destroys conditional coverage doing it. `ens_sd` leaves marginal coverage short of nominal everywhere (0.8625 to 0.8995) and cuts the conditional spread three-fold, at 25-29% extra width. `shift_k5` is the cheapest (3-9%) and sits between them.

No estimator is best on both axes. That is the finding, not a limitation of the experiment.

## By regime

vanilla and `guo_sim`, decile 0 to decile 9:

| regime | vanilla near->far | spread | guo_sim near->far | spread |
|---|---|---|---|---|
| random | 0.952 -> 0.765 | +0.187 | 0.839 -> 0.963 | -0.125 |
| scaffold | 0.955 -> 0.766 | +0.189 | 0.759 -> 0.977 | -0.219 |
| temporal | 0.917 -> 0.799 | +0.118 | 0.751 -> 0.952 | -0.201 |
| butina | 0.968 -> 0.776 | +0.192 | 0.790 -> 0.946 | -0.155 |
| umap | 0.931 -> 0.795 | +0.135 | 0.826 -> 0.884 | -0.058 |

The reversal happens in all five regimes, including random - where exchangeability holds and marginal coverage is exact. umap is the least affected (-0.058), consistent with its difficulty estimators carrying the weakest error signal (Spearman 0.086).

## Checks

- Constant sigma reproduces vanilla exactly on 40 spot checks (lock condition 7).
- No infinite or zero interval widths in any of the 6,696 cells (lock condition 5).
- Difficulty estimators track error weakly but positively: median Spearman against absolute error 0.125 (`ens_sd`), 0.187 (`shift_k5`), 0.178 (`guo_sim`); positive in 89-94% of pairs.

## Recorded for the lock

**`shift_k5` as a difficulty estimator is circular.** It is the same quantity Phase 6 uses as its analysis variable. The normalised-by-shift arm must therefore be read as a method comparison, not as evidence about shift, and `guo_sim` - built from max similarity rather than mean k-NN distance - is the less circular of the two.

**`ens_sd` is near-uninformative on temporal.** Median Spearman against error is 0.035 there, so normalising by it on temporal splits approaches dividing by noise. Its temporal mean sigma is 0.178 against 0.70-0.94 elsewhere, because D-MPNN seeds agree closely under temporal extrapolation.
