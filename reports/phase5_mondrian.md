# Phase 5.4 - Mondrian conformal, and the limit of partition repair

Commit `7df5259bf362`. 1,674 cells, 497,430 test molecules, shift-decile-conditional partitioning with cross-conformal quantile estimation over 5 folds.

## Construction

Bin edges come from the **calibration** shift distribution, not from Phase 3's `decile_within_split`, which is computed on test rows. Edges from cal mean a new molecule is assigned to a region from its own shift value alone - deployable, and not a leak.

Region count is `min(10, n_cal // 20)`, honouring the 20-per-region floor:

|   n_regions |   pair-families |
|------------:|----------------:|
|           5 |               3 |
|           6 |              12 |
|           7 |              21 |
|           8 |              12 |
|          10 |             510 |

510 of 558 pair-families support the full ten regions; 48 are capped at 5-8. **0 regions fell back to the global quantile** - the floor binds on region count, never on a region's estimate.

## It repairs the axis it is given, cheaply

Conditional coverage by shift decile at nominal 0.90:

|   decile |   mondrian_shift |
|---------:|-----------------:|
|        0 |           0.8938 |
|        1 |           0.8877 |
|        2 |           0.8895 |
|        3 |           0.8861 |
|        4 |           0.888  |
|        5 |           0.8836 |
|        6 |           0.8876 |
|        7 |           0.8823 |
|        8 |           0.8806 |
|        9 |           0.8723 |

| method | near | far | spread | width cost vs vanilla |
|---|---|---|---|---|
| vanilla | 0.9457 | 0.7798 | +0.1660 | - |
| ens_sd | 0.9170 | 0.8625 | +0.0545 | 25-29% |
| guo_sim | 0.7941 | 0.9444 | **-0.1503** | 16-18% |
| mondrian_shift | 0.8938 | 0.8723 | **+0.0215** | 1.4-4.6% |

An eight-fold reduction in spread at a twentieth of the width cost of ensemble normalisation, with no reversal. On this axis Mondrian dominates every alternative.

Marginal coverage and width:

| split    |   coverage |   mean_width |   xconf_threshold_sd |
|:---------|-----------:|-------------:|---------------------:|
| random   |     0.903  |       2.3065 |               0.0664 |
| scaffold |     0.9021 |       3.0828 |               0.0818 |
| temporal |     0.8727 |       3.5125 |               0.0852 |
| butina   |     0.8853 |       3.456  |               0.0835 |
| umap     |     0.8736 |       3.6313 |               0.0881 |

Marginal coverage is still short on temporal (0.8727) and umap (0.8736). Partitioning by shift does not address the overall exchangeability violation, only its conditional expression.

Cross-conformal: the across-fold SD of a region's threshold is 0.0801, against half-widths of 1.15 to 1.82 - roughly 5 to 7% of the interval is quantile-estimation noise. Material, which is why the plan required fold aggregation for the Mondrian arm.

## And it repairs nothing else

Coverage by **activity quartile** - a stratifier the method was never given - at nominal 0.90, Q1 lowest activity:

| activity_q   |   vanilla |   mondrian_shift |   guo_sim |
|:-------------|----------:|-----------------:|----------:|
| Q1           |    0.7929 |           0.8202 |    0.8575 |
| Q2           |    0.9698 |           0.9657 |    0.957  |
| Q3           |    0.9699 |           0.9672 |    0.9628 |
| Q4           |    0.7792 |           0.7878 |    0.804  |

| method | activity spread | worst quartile |
|---|---|---|
| vanilla | 0.1908 | Q4 at 0.7792 |
| mondrian_shift | 0.1794 | Q4 at 0.7878 |
| guo_sim | 0.1588 | Q4 at 0.8040 |

Mondrian cuts the activity spread by 6.0% against 87% on the shift axis. On umap it achieves nothing (0.658 to 0.656).

### This reproduces Guo 2026

| quartile | Guo 2026 | this work |
|---|---|---|
| Q1 | 0.859 | 0.793 |
| Q2 | 0.984 | 0.970 |
| Q3 | 0.961 | 0.970 |
| Q4 | 0.787 | 0.779 |

Standard split conformal, independently, on 497,430 molecules against his six targets - including the inverted-U shape, where both activity extremes undercover and the middle overcovers at 0.97. He attributes it to regression to the mean and heteroscedasticity; the shape is consistent with that.

## What this means

**Conditional validity fails on at least two independent axes of comparable size**: structural distance (spread 0.166) and activity level (0.191). They have different mechanisms and a partition on one does not touch the other.

So the deployable statement is not "Mondrian repairs conditional coverage". It is: *a Mondrian partition repairs coverage conditional on whatever you partition by, at almost no width cost, and leaves every other axis exactly as it was.* Choosing the axis is the practitioner's problem, and the project cannot choose it for them.

For molecular prioritisation the activity axis is the worse one. The highest-activity quartile - the hits - is covered at 0.779 under vanilla and 0.788 under shift-partitioned Mondrian. The molecules a screening campaign exists to find are the ones whose intervals are least trustworthy, and the repair that works on structural novelty does not reach them.
