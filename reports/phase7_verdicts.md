# Phase 7 verdict - H4

**A pre-trained chemical language model is NOT better calibrated out of
distribution than a fingerprint baseline. H4 is refuted.**

Two pre-trained models against three classical families, 39 shared regression
endpoints, five split regimes, three matched seeds, 1,404 fine-tuning runs.

## The answer

Coverage difference against the classical mean, paired by endpoint and split,
bootstrapped over 39 endpoints:

| model | coverage delta | 95% CI | verdict |
| --- | ---: | --- | --- |
| ChemBERTa-2 (3.4M) | +0.0025 | [-0.0026, +0.0071] | indistinguishable from zero |
| MoLFormer-XL (44.4M) | -0.0016 | [-0.0055, +0.0022] | indistinguishable from zero |

Neither interval excludes zero. Pre-training on tens of millions of molecules
buys no conformal calibration advantage, and a 13-fold increase in parameters
does not change that.

## The number that matters for the paper

Across all five model families, the span of mean coverage within a regime is at
most **0.0135**. The conditional coverage spread driven by chemical shift is
**0.166**. Model family explains an order of magnitude less than shift does.

The conditional miscoverage this project measures is not a modelling problem.
It cannot be fixed by a better model, a bigger model, or a pre-trained one.

## The dissociation, which is the interesting part

The plan anticipated a model that matches on RMSE while being worse calibrated.
What the data shows is the mirror image, and it is sharper:

| | language models vs classical | CI excludes zero? |
| --- | --- | --- |
| accuracy (RMSE) | **worse**: +0.1545, +0.2319 | yes, both |
| conformal coverage | identical | no |
| interval width | wider, not significantly | no |
| ENCE | **better**: -5.23, -8.55 | yes, both |

A model can be measurably less accurate, equally covered, and have better-ranked
intrinsic uncertainty, all at once. Conformal prediction absorbs the accuracy
difference into interval width, which is why coverage barely moves. The
width-compensation mechanism Phase 4 measured (Spearman 0.598 between
calibration shift and width) is what does the absorbing.

The ENCE result deserves a caveat the headline cannot carry: the classical mean
is dragged down by random forest, whose ensemble spread is badly uninformative
(19.7-29.6 against D-MPNN's 3.2-4.5). MoLFormer (3.1-5.8) is comparable to
D-MPNN, not better than every classical model. The honest statement is that
transformer and graph models rank their own uncertainty well and random forest
does not.

## Accuracy, reported separately as the plan requires

Test RMSE, median over runs, at nominal 0.90:

| split | chemberta | molformer | dmpnn | rf | xgb |
| --- | ---: | ---: | ---: | ---: | ---: |
| random | 0.819 | 0.752 | 0.717 | 0.733 | **0.687** |
| scaffold | 1.033 | 0.989 | 1.010 | 0.961 | **0.939** |
| temporal | 1.182 | 1.173 | 1.196 | **1.101** | 1.110 |
| butina | 1.217 | 1.154 | 1.195 | 1.139 | **1.104** |
| umap | 1.256 | 1.227 | 1.295 | **1.088** | 1.159 |

Gradient boosting on fingerprints is the most accurate model in four of five
regimes. MoLFormer beats ChemBERTa everywhere, so scale helps accuracy - it just
does not help calibration.

## Scope

Regression endpoints only for the H4 comparison. Three seeds for the language
models against five for the classical families, the plan's declared resource
asymmetry; every comparison here is restricted to seeds 0-2 for all families,
because ensemble spread from three draws is noisier than from five and an
unmatched ENCE would measure the seed count. Comparisons are also restricted to
the 39 endpoints every family completed.

The ESM-2 proteochemometric arm was not run (D40, no-go). The criterion for
reversing that was an ambiguous H4 needing reinforcement; H4 is not ambiguous.
