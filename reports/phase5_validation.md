# Phase 5.2 validation

Commit `f95543685e62`. From-scratch module against two independent libraries, on random splits.

## Why random splits

On a random split exchangeability holds by construction, so nominal coverage is what theory requires. A library check under shift would conflate an implementation error with the effect being measured.

## Tolerance

Monte Carlo error on empirical coverage is sqrt(p(1-p)/n). The table below states it per nominal level rather than using a blanket allowance; at p = 0.9 and the mean test size of 891 molecules it is 0.0116.

## crepes: exact comparison

crepes calibrates from residuals directly, the same input our module takes, so agreement can be exact rather than statistical.

|   alpha |   cells |   exact |   max_abs_diff |
|--------:|--------:|--------:|---------------:|
|    0.05 |     590 |     590 |      0         |
|    0.1  |     590 |     575 |      0.0122776 |
|    0.2  |     590 |     530 |      0.0103485 |

1695 of 1770 cells agree to 1e-9 across 39 endpoints and all three model families.

### The 75 disagreements are a defect in crepes, not in this module

crepes computes `alpha_index = int((1-confidence)*(len(alphas)+1))-1` over its descending absolute residuals. In IEEE double, `1 - 0.9` is `0.09999999999999998`, so for some n the product truncates one unit low and crepes returns the **next order statistic up** - an interval one rank wider than the finite-sample formula specifies. At confidence 0.95 the representation error has the opposite sign (`1 - 0.95` is `0.050000000000000044`), which is why every cell at alpha 0.05 agreed.

This was proven rather than asserted. Predicting each cell's rank from crepes' own float arithmetic and comparing with ours partitions the data perfectly:

| predicted rank gap | agrees | disagrees |
|---|---|---|
| 0 | 1695 | 0 |
| 1 | 0 | 75 |

No cell where the rule predicts agreement disagrees, and none where it predicts a gap agrees. Disagreements by level: 0 of 590 at alpha 0.05, 15 of 590 at 0.10, 60 of 590 at 0.20 - rising with alpha because the truncation loses a unit for more values of n.

Our module takes the k-th smallest calibration score with k = ceil((n+1)(1-alpha)), which is the finite-sample corrected rank step 5.1 requires. Agreement is therefore claimed against the formula, with the library's deviation explained.

## MAPIE: exact agreement

MAPIE calibrates from a fitted estimator rather than from residuals, so the
frozen Phase 4 predictions were wrapped in an estimator that returns them by
row index. Nothing was retrained; MAPIE saw exactly the predictions our
residuals came from.

| alpha | cells | identical coverage | identical half-width |
|---|---|---|---|
| 0.05 | 365 | 365 | 365 |
| 0.1 | 365 | 365 | 365 |
| 0.2 | 365 | 365 | 365 |

All 1095 cells across 25 endpoints and 4 model families agree on both coverage and half-width, with a largest half-width difference of 4.44e-16 - machine epsilon. MAPIE implements the same finite-sample rank this module does.

**Both libraries were checked, they disagree with each other, and ours matches MAPIE.** crepes is the outlier, for the float-truncation reason above.

## Coverage against nominal on random splits

|   alpha |   mean_coverage |   mean_mc_error |   cells |   nominal |   deviation | within_1_mc   |
|--------:|----------------:|----------------:|--------:|----------:|------------:|:--------------|
|    0.05 |          0.9486 |          0.0084 |     590 |      0.95 |     -0.0014 | True          |
|    0.1  |          0.8983 |          0.0116 |     590 |      0.9  |     -0.0017 | True          |
|    0.2  |          0.8005 |          0.0155 |     590 |      0.8  |      0.0005 | True          |

All three levels sit inside one Monte Carlo error. This is the shape of Phase 5's lock condition 1, on the vanilla variant only - the normalised, Mondrian and weighted variants must each clear the same gate at 5.5.

## Caveat

Both libraries were compared on the vanilla variant. crepes supports `sigmas` and `bins`, so it remains available as the independent reference for steps 5.3 and 5.4, but its float-truncation behaviour means those comparisons must also be assessed against the formula rather than against the library.
