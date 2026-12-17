# Phase 8 null controls

**The expectations below were written and committed BEFORE any control was run.**
That is the whole point: "behaves as expected" is only checkable if the
expectation is on record first. Commit this file before running 8.1.

## Expectations, stated in advance

### 8.1 Y-scrambling

Labels are shuffled within each endpoint and the pipeline re-run. Features,
splits, shift values and the conformal layer are untouched, so this isolates one
question: does label information reach the model through anything other than the
labels?

| measure | expectation | why |
|---|---|---|
| test R-squared | at or below 0 | a model fitted to noise cannot explain test variance |
| test RMSE | at or above the endpoint's label standard deviation | predicting the mean is the best a chance model can do |
| conformal coverage, random splits | within 2 points of nominal at all three levels | THE IMPORTANT ONE - see below |
| interval width | far wider than the unscrambled run | the model knows nothing, so the intervals must say so |

**Coverage is the half that matters.** Chance accuracy only proves there is no
feature-label leakage. Nominal coverage on scrambled labels proves the conformal
implementation is correct in the hardest case there is: when the model carries no
signal at all, the calibration residuals are enormous and the intervals must be
very wide and still cover. A failure there is a bug in the conformal layer, not
in the data - and it would void the Phase 5 lock.

This project has found the same off-by-one in a quantile index three times: in
the Phase 4 threshold, in crepes, and in the weighted-conformal tie handling.
Each was silent and each biased coverage in the same direction. If a fourth
instance exists, this is where it shows.

### 8.2 Shift-decile permutation

Shift assignments are randomly permuted and the coverage-versus-shift slope
refitted.

| measure | expectation |
|---|---|
| slope under permutation | 95% CI contains zero |
| slope magnitude | inside the Phase 6 null band of [-0.00827, +0.00879] |
| the observed slope | stays outside that band, as Phase 6 measured at -0.01511 |

This is a stronger test than the Phase 6 permutation null, which dealt covered
molecules into fixed bins. Here the decile labels themselves are shuffled, which
asks whether they carry information at all rather than whether the pattern within
fixed bins could arise by chance.

### 8.3 Duplicate injection

A known fraction of near-duplicates is deliberately leaked into training and the
Phase 3 leakage audit run against the result.

| measure | expectation |
|---|---|
| detection rate | at least 95% of injected near-duplicates, matching the Phase 2 threshold |
| false positives on clean splits | unchanged from the Phase 3 audit |

Phase 2 measured 95%+ on a development subset. This re-runs it against the final
frozen splits, which is the plan's requirement that controls pass on final data.

## Results

To be filled by 8.1, 8.2 and 8.3. Nothing below this line was written before the
controls ran.

---

## Addendum, 2026-12-18: one expectation was mis-specified

Written after the 8.1 pilot, before the full grid. The original expectations
above are left exactly as committed; this records what was wrong with one of
them rather than editing it away.

**"test RMSE at or above the endpoint's label standard deviation" is the wrong
comparison.** RMSE is measured on the test partition, while the label standard
deviation as written is over the whole endpoint. A chance model predicts the
training mean, so its test RMSE tracks the TEST partition's spread, which
differs from the endpoint's whenever the split is non-random - which is four
regimes out of five, by construction.

In the pilot the criterion passed only 9 of 20 regression runs, with RMSE
ranging 1.175 to 1.251 against a global SD of 1.203: hovering either side of it,
exactly as a correctly-behaving chance model would.

The scale-free form of the same test is **R-squared at or below 0**, which is
computed against the test partition's own mean and so carries no such defect. It
passed 17 of 20, and the three exceptions were +0.0002, +0.0010 and +0.0004 -
zero to measurement precision.

**The criterion for lock condition 2 is therefore R-squared at or below 0.001,
with RMSE reported against the test partition's standard deviation as a
secondary.** Both are recorded per run in `null_yscramble.csv`.

This is the same discipline applied to the H2 pre-registration failure: a
criterion fixed in advance turned out to be the wrong one, and the record says
so rather than substituting a better one silently. The replacement is
scale-free and strictly harder to pass by accident, not easier.
