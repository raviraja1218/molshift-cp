# Phase 9.2 - figure review

Reviewed 2026-12-19 as an outsider would read them, against the plan's four
criteria: is the point visible in five seconds, are axes labelled with units,
is the nominal level marked, are confidence intervals shown.

Visual check performed by the author on the rendered PNGs; verdict: pass.
Recorded caveats below are limitations of the underlying data, not of the
rendering, and each must appear in the corresponding caption.

| Fig | 5-second point | Axes + units | Nominal marked | CIs | Verdict |
|---|---|---|---|---|---|
| 1 protocol schematic | pipeline, left to right | n/a - schematic | n/a | n/a | pass |
| 2 leakage audit | shift distributions separate by regime | Tanimoto distance | 0.90 line | n/a - distributions | pass |
| 3 accuracy by split | accuracy degrades with regime severity | RMSE ratio / AUROC | 1.0 and 0.5 refs | endpoint bootstrap | pass |
| 4 coverage vs shift | coverage falls across every regime | coverage, decile | 0.90 dashed | endpoint bootstrap band | pass |
| 5 repair | only Mondrian reaches zero spread | spread, gain, width ratio | 0 and 1.0 refs | n/a - pooled cells | pass |
| 6 scale vs calibration | families are indistinguishable | coverage, ENCE, ratio | 0.90 and 1.0 | endpoint bootstrap | pass |

## Per-figure caveats for the captions

**Figure 2.** Stands as published. The float32 concern raised in Phase 8 was
withdrawn (D40). The caption must state the convention: near-duplicates are
counted STRICTLY ABOVE Tanimoto 0.90. Counting "at or above" would give 945
rather than 922 over the 30 audited pairs, because 23 molecules sit exactly
on the threshold.

**Figure 3.** Regression is plotted as RMSE relative to each endpoint's own
random-split value. Absolute RMSE is not poolable: endpoints sit on different
label scales and two (vdss_lombardo, half_life_obach) are on raw scales that
would dominate any average. Classification uses AUROC, computed on y_pred.
39 regression endpoints, 12 classification.

**Figure 4.** Three model families only. coverage_by_shift_decile.csv is a
Phase 6 artefact, written before Phase 7, and no decile-resolved coverage
exists for the language models - conformal_lm/coverage_chemberta.csv has no
decile column. H4 was therefore tested on marginal coverage, not on this
gradient. The caption must say so.
Panels are by split regime with model family as the series, not the reverse:
the across-model span is 0.0135 against 0.166 across shift, so panelling by
model would frame the smaller effect as the subject.
The script imports src.conformal.h1.run_slopes and refuses to render unless
it reproduces 2,790 runs and -0.015114 exactly.

**Figure 5.** Panel B shows coverage gain twice for `weighted`: as reported
(open marker) and among finitely-predicted molecules (filled), joined by a
stem. On UMAP that stem runs from +0.0161 to -0.0117 with 19.0% of molecules
refused. No other variant abstains, so no other variant shows a stem.
ens_sd has no conditional spread in h3_repair.csv and is omitted from panel A.

**Figure 6.** A null result, drawn as one. H4 is refuted: coverage is
indistinguishable across families (corrected p 1.000). The language models
are WORSE on accuracy and BETTER on ENCE, and both are shown. The span
annotation is the locked convention - across models within a regime,
maximised over regimes (0.0135, peaking on UMAP) - not pooled across regimes
first, which gives 0.0038 and understates it. The script refuses to render
if it cannot reproduce 0.0135.

## Not addressed by any figure

- Scaffold-balanced coverage. Every coverage number is molecule-weighted.
- The activity axis: coverage by activity quartile runs 0.793 / 0.970 /
  0.970 / 0.779 and no figure shows it.
- Language-model decile-resolved coverage, which was never computed.
