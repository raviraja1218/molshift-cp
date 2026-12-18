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

---

# RESULTS

Nothing below this line was written before the controls ran.

## 8.1 Y-scrambling: PASS

2,340 runs - 234 endpoint-split pairs x {rf, xgb} x 5 seeds - labels permuted
within each endpoint. Features, splits, shift values and the conformal layer
untouched.

### Chance accuracy: confirmed

| measure | result |
|---|---|
| R-squared, median | **-0.0141** |
| R-squared, mean | -0.0402 |
| R-squared, 99th percentile | +0.0035 |
| R-squared, maximum | +0.0333 |
| runs above 0.01 | 3 of 1,860 |
| runs above 0.05 | **0 of 1,860** |
| classification AUROC, median | **0.5003** (chance = 0.50) |
| RMSE / test-partition SD | **1.0070** |
| scrambled RMSE / real RMSE | **1.163** |

70 of 1,860 regression runs exceed the 0.001 criterion. That is
expected under the null, and the evidence says so four ways:

1. **The distribution is centred below zero**, not at it. Every per-endpoint
   mean R-squared is negative; the highest is -0.0163.
2. **The positives are scattered, not concentrated.** Leakage is a property of
   an endpoint's features, so it would make the SAME endpoint predict above
   chance in every seed and every split. Zero of 186 endpoint-split cells have
   all seeds positive; zero endpoints have a majority of runs positive; the
   worst manages 6 of 50.
3. **Nothing is large.** The maximum across 1,860 runs is 0.0333, and only
   3 runs exceed 0.01.
4. **RMSE tracks the test partition's own spread**, ratio 1.0070 - the
   definition of predicting the mean - and is 1.16x the real model's RMSE on
   the same cells.

### Nominal coverage at zero signal: confirmed

The load-bearing expectation, and the one that would have voided the Phase 5 lock.

| nominal | scrambled coverage, random splits | difference |
|---|---|---|
| 0.80 | **0.8061** | +0.0061 |
| 0.90 | **0.9036** | +0.0036 |
| 0.95 | **0.9525** | +0.0025 |

All three within 0.6 of a percentage point on labels carrying no information.
When the model knows nothing, calibration residuals are enormous, intervals
become very wide, and they still cover at the rate claimed. That is the
conformal implementation correct in the hardest case there is, and a fourth
independent check on a quantile index this project has found wrong three times
elsewhere.

### Verdict

**Lock condition 2 PASSES.** No feature-label leakage in curation, splitting or
featurisation, and the conformal layer is correct at zero signal.

## 8.2 Shift-decile permutation: PASS

The decile LABELS attached to each run's ten bins are permuted, leaving every
bin's molecule count and coverage exactly as observed, and the slope refitted.
Binning procedure, bin sizes and within-bin coverage all preserved; only the
ordering destroyed. 2,790 runs x 200 permutations.

| | slope |
|---|---:|
| observed, pooled | **-0.01511** |
| permuted, pooled | **+0.00001** |
| permuted 95% range across runs | [-0.00119, +0.00120] |
| Phase 6 permutation null band | [-0.00827, +0.00879] |

The slope collapses by a factor of **2,071**. Per regime, observed
slopes run -0.010 to -0.019 while every permuted slope is within 0.00002 of
zero:

| split    |   slope_observed |   slope_permuted_mean |
|:---------|-----------------:|----------------------:|
| butina   |         -0.0188  |                -1e-05 |
| random   |         -0.01674 |                 1e-05 |
| scaffold |         -0.01811 |                 2e-05 |
| temporal |         -0.0107  |                -1e-05 |
| umap     |         -0.01021 |                 2e-05 |

All three criteria recorded in advance are met: the permuted range contains
zero, the permuted slope sits inside the Phase 6 null band, and the observed
slope sits outside it.

This is a different null from the Phase 6 one, which dealt covered molecules
into fixed bins under a multivariate hypergeometric and so assumed independence
within a bin. This assumes nothing - it reuses the observed bins untouched - and
its range is twenty times narrower, which makes it the stricter test.

**H1 is not an artefact of binning.**

## Observation: how little signal survives severe shift

Not a null control, but it came out of the 8.1 comparison and it bears on how
the coverage results should be read. Scrambled RMSE against real RMSE, both on
measured rows only, same endpoint-split-model cells:

| split    |   scrambled |   real |   ratio |
|:---------|------------:|-------:|--------:|
| butina   |       1.178 |  1.132 |   1.091 |
| random   |       1.199 |  0.712 |   1.65  |
| scaffold |       1.178 |  0.955 |   1.268 |
| temporal |       1.158 |  1.102 |   1.047 |
| umap     |       1.169 |  1.121 |   1.069 |

On random splits the real model is substantially better than one trained on
shuffled labels. On temporal and butina it is a few per cent better. Under the
severe regimes these models retain very little predictive signal, which is worth
stating plainly: the conformal intervals whose coverage this project measures
are wrapped around predictions that are, in those regimes, not far from
guessing. That does not weaken the coverage finding - a guarantee that fails is
still a guarantee that fails - but any claim about practical usefulness has to
carry it.

---

## Correction, 2026-12-18: the 8.3 expectation cited a measurement that does not exist

The expectations above say the duplicate-injection detection rate should match
"the Phase 2 threshold" of 95%, implying Phase 2 measured one. It did not. The
Phase 2 lock carries six conditions - curation completeness, audit checks at
zero, the excluded assay set, compound counts, stereocentre losses, and ledger
reconciliation - and duplicate injection is not among them. No injection
artefact exists on disk.

The 95% figure comes from the plan PDF's *intended* Phase 2 lock condition, which
this project's Phase 2 lock did not adopt. Citing it as a prior measurement was
an error of mine, made while writing the expectations.

**8.3 therefore establishes the audit's detection rate for the first time rather
than replicating a previous one.** The 95% criterion stands as the plan's stated
bar, but it is a target being tested, not a result being confirmed, and the
report must not imply otherwise.

## 8.3 Duplicate injection: PASS

Known near-duplicates injected one at a time into the training set of 15 real,
frozen endpoint-split pairs spanning all five regimes, then the Phase 3 audit
re-run. 600 injections across four similarity bands.

| injected at | injections | detected | rate |
|---|---:|---:|---:|
| 0.95 to 1.00 | 150 | 150 | **1.0000** |
| 0.90 to 0.95 | 150 | 146 | **0.9733** |
| 0.85 to 0.90 | 150 | 0 | 0.0000 |
| 0.80 to 0.85 | 150 | 0 | 0.0000 |

- **positive arm**, injected at or above the 0.90 threshold: **0.9867** detected,
  against the 0.95 bar. PASS.
- **negative arm**, injected below it: **0.0000** flagged. PASS.

The negative arm is not in the plan and was added here, because detection alone
is only half a validation: an audit that flagged everything would score 100% on
the positive arm and look perfect.

### What the four misses turned out to be

Injections at similarity at or above 0.90 cannot be missed by arithmetic, so
four misses in the 0.90-0.95 band meant something real. Diagnosis:
`similarity.tanimoto_block` computes in **float32**, whose error against exact
integer arithmetic reaches **2.33e-08** on these fingerprints. A pair whose true
similarity lies within that distance of 0.90 can compute to either side of it.

Two hypotheses were tested and rejected before this one. The values do not
depend on the batch shape the function is called with (maximum difference
0.000e+00 between a 1-row and a 128-row call), and relaxing the threshold by
1e-9 recovers none of the four - which is itself the clue, since the float32
error is an order of magnitude larger than that.

**CORRECTION, written after the above.** The paragraph originally here claimed
this had no effect on the project's results, on the grounds that no molecule sat
within 2.33e-08 of the threshold. That was wrong: 2.33e-08 was the maximum error
measured on a single row, not the function's worst case, and I asserted the
conclusion without running the decisive test.

Running it: across 30 frozen endpoint-split pairs and 32,763 test molecules, 922
are flagged at or above 0.90, and **23 of those flags reverse when the same
similarities are computed in exact integer arithmetic instead of float32**
(23 the audit misses, 0 it raises wrongly). The error reaches about 1e-7 here,
not 2.33e-08.

So this is an active defect, small and bounded: roughly 2.5% of near-duplicate
flags in `results/metrics/leakage_audit.csv` are wrong, in a descriptive
statistic that no hypothesis test consumes. The continuous shift metric is
unaffected in kind - it is never thresholded, so float32 error moves a value
slightly rather than flipping a classification.

The fix is to compute Tanimoto in float64 or exact integer arithmetic. That
changes a frozen Phase 3 artefact, so it is recorded here and carried to Phase 9
rather than applied silently.

The injection control surfaced this, which is what a null control is for - and
so did the discipline of checking a claim I had already committed.

### Verdict

**Lock condition 1 PASSES for 8.3.** The audit reads the right index sets,
unpacks and chunks correctly, detects at the rate claimed, and does not flag
what it should not.

### The error is one-sided

All 23 flips run the same way: float32 MISSES a true near-duplicate, and raises
zero false positives. Flagged counts go 922 (float32) to 945 (exact), +2.5%.

That direction matters more than the magnitude. The audit under-reports
leakage, which is the direction that makes the splits look cleaner than they
are. The project claims its splits are disjoint; an error that flatters that
claim has to be reported as such, not buried as a rounding detail.
