# Step 2.0 - Adversarial novelty memo

Date: 2026-12-14. Written after Phase 4 locked, later than the plan intended:
this memo was supposed to gate Phase 4 and did not. 3,510 models now exist, so
it cannot save training compute. It gates the manuscript.

## Verdict: GO, with a pivoted framing

The work survives. The framing in the project description does not.

"Nobody has measured how far off it actually goes" is false as of 2026. Four
groups have measured conformal coverage loss under realistic molecular splits,
one within the last four months with a substantial overlap in design. Two of
the five planned conformal variants are published methods applied to this exact
problem. What remains unpublished is narrower than the description claims and
sharper than it realises.

## The prior art, closest first

### 1. Guo 2026 - the closest paper

Guo 2026, Computational Biology and Chemistry, doi:10.1016/j.compbiolchem.2026.109371
(NOT READ IN FULL - ScienceDirect refused both landing page and PDF).

Six human protein targets, 20,327 ChEMBL 37 records, 7,731 Bemis-Murcko
scaffold instances, two model classes, 20 scaffold-disjoint partitions per
target. Compares raw RF ensemble intervals, standard split conformal,
SIMILARITY-NORMALIZED conformal, and SIMILARITY-BINNED LOCAL conformal.

Overlapping findings:
- Conditional coverage 82.3% in the least training-similar quartile vs nominal 90%.
- "Marginal calibration, conditional reliability, and decision utility are
  therefore distinct properties."
- "Conformal calibration can repair severe interval undercoverage, but it does
  not automatically provide reliable extrapolation."
- Similarity-adaptive methods "did not uniformly improve the coverage-width
  trade-off" - anticipating our Phase 5 repair result before we run it.

This is MolShift-CP's thesis, published, on 6 targets. It pre-empts step 5.3's
similarity-normalised estimator and 5.4's shift-decile Mondrian as novelties.

Does NOT have: any random-split or i.i.d. control arm, cluster splits, temporal
splits, a graph model, deciles, or released residuals.

### 2. Jeliazkova et al. 2026 - the apparent contradiction, resolved our way

Jeliazkova, Kochev, Iliev, Jeliazkov 2026, Chem Res Toxicol 39(7):1357-1376,
doi:10.1021/acs.chemrestox.6c00065. Read in full via PubMed Central.

Over 100 VEGA QSAR models. Claims the framework "consistently achieves nominal
coverage across all models and endpoint types"; Figure 12's caption says
coverage remains stable across the applicability domain.

Read the numbers, not the caption: regression coverage by applicability-domain
index runs 88.8% at low ADI to 99.2% at high ADI against a 90% target. A
10.4-point spread in the same direction as ours, with the low-ADI bin BELOW
nominal while the text asserts all ADI ranges achieve it. Their Limitations
section concedes nominal coverage "is not guaranteed within chemical subgroups".

The field's largest AD-stratified coverage study contains evidence of
conditional undercoverage and describes it as stability. Citable tension, and an
argument for this project. Their splits are VEGA's own, not designed for shift,
making their spread the closest published analogue to our random-split result.

### 3. Srivastava & Kassetty 2026 - the refusal result, partly pre-empted

arXiv 2611.01512, submitted 2026-11-01 (no DOI). Read in full.

Lipophilicity (n=4,200) and BBBP (n=1,975), LightGBM on ECFP4 + 10 descriptors,
split CQR and randomized APS at alpha=0.10, scaffold split with random control.

- Lipophilicity PICP: calibrating on training-scaffold molecules 0.841; on
  novel-scaffold molecules 0.904; random control 0.905.
- Abstention correlates with local label variance (Spearman 0.309, 0.528) far
  more than with novelty (0.184, 0.158); controlling for label variance removes
  the novelty association (partial rho 0.067, 0.047).
- A novelty gate performs about as well as ranking by point prediction
  (precision 0.607 vs 0.615).

Their regime A vs B result IS our cal-test asymmetry mechanism, demonstrated by
construction rather than measured by correlation: make calibration as shifted as
test and coverage returns. Their novelty-gate finding anticipates our
refusal-ceiling result.

Does NOT have: coverage binned on a similarity statistic at all (they condition
on calibration regime, not per-molecule novelty), more than two datasets, or
more than one model family.

### 4. CoDrug 2023 - weighted conformal is already done

Laghuvarapu, Lin, Sun 2023, NeurIPS 2023, doi:10.52202/075280-1641,
arXiv 2310.12033. Read in full.

AMES, Tox21, ClinTox, HIV; AttentiveFP; scaffold and fingerprint splits with a
random reference. Density-ratio weighted conformal cuts mean absolute deviation
from target coverage from 0.081 to 0.052 at alpha=0.1, about 35%. Coverage is
per class, marginal - never conditional on a similarity statistic.

Step 6.4 is a replication of a published method, not a contribution. Keep as a
comparator; do not claim it.

### 5. Mondrian conformal in QSAR is nine years old

Sun, Carlsson, Ahlberg et al. 2017, J Chem Inf Model 57(7):1591-1598,
doi:10.1021/acs.jcim.7b00159 (NOT READ IN FULL). Introduced Mondrian
cross-conformal prediction for imbalanced bioactivity data and investigated a
compound similarity-based nonconformity measure. Step 5.4 is established method.

### 6. Temporal shift and UQ exists, but without coverage

Friesacher, Svensson, Winiwarter, Mervin, Arany, Engkvist 2025, Artificial
Intelligence in the Life Sciences 8:100132, doi:10.1016/j.ailsci.2025.100132.
Read in full.

15 internal AstraZeneca assays split by measurement date. NO conformal
prediction and NO coverage metric - AUC, cross-entropy, adaptive calibration
error only. Relevant finding: post hoc calibration helps when calibration and
test sets are similar, and the benefit shrinks as MMD between them grows. Our
asymmetry mechanism again, in the probability-calibration setting.

## What dies

1. "Nobody has measured how far off the guarantee goes." Remove it.
2. Similarity-normalised conformal as a contribution (Guo 2026, Sun 2017).
3. Shift-decile Mondrian as a contribution (Sun 2017, Guo 2026).
4. Covariate-shift-weighted conformal for molecules as a contribution (CoDrug).
5. H2 in its original form - already dead on our own data (rho +0.06, p=0.41 at
   pair level); Srivastava makes it dead in the literature too.
6. "Deployable refusal rule" as the deliverable - Srivastava got there first and
   our own arithmetic ceiling agrees.

## What survives

1. CONDITIONAL COVERAGE SPREAD UNDER EXCHANGEABILITY. Our 16.6-point spread at
   nominal 0.90 occurs on RANDOM splits, where exchangeability holds by
   construction and marginal coverage is exact (0.8983 vs 0.90). Guo has no
   random arm; Srivastava reports random marginally only; Jeliazkova's
   88.8-to-99.2 spread is the closest analogue and is described as stability. No
   paper found states that conformal coverage on molecules varies by 15+ points
   with similarity WHEN THE EXCHANGEABILITY ASSUMPTION IS SATISFIED. Headline.
2. The field is worried about the smaller effect: marginal deficit 2-3.7 points,
   conditional spread 16.6. That ratio, measured on one dataset, appears new.
3. Scale and breadth as a released benchmark: 51 endpoints, 5 regimes, 3 model
   families, 234 pairs, 3,535 residual files, 2.5M molecule-level predictions.
   Guo: 6 targets, 1 regime. Srivastava: 2 datasets, 1 model. Nobody has
   released residuals.
4. Conformal coverage under temporal splits. Friesacher has temporal without
   coverage; everyone else has coverage without temporal. Our 30 temporal pairs
   at 0.8629 fill that cell.
5. The width-compensation mechanism, quantified: Spearman(calibration shift,
   interval width) = +0.598, explaining why absolute distance is NEGATIVELY
   associated with miscoverage inside three of five regimes. Guo and Srivastava
   show the symptom; neither states the mechanism as a measured relationship.
6. Butina and UMAP cluster regimes, with umap showing the highest absolute shift
   and near-benign miscoverage. Nobody has run these.

## What to do

1. Rewrite the framing: from "the field advertises a guarantee nobody has
   checked" to "the field has checked the marginal guarantee and found it
   roughly holds; the conditional guarantee it never had is off by five times as
   much, and that holds even where exchangeability does."
2. Cite Guo 2026 in the first paragraph of related work. A reviewer will find
   it; better in our citation list than in a referee report.
3. Reframe Phase 6's H3 as replication-plus-comparison. CoDrug and Guo are the
   baselines.
4. Keep H2's negative result and report it against Srivastava. Two independent
   findings that similarity-based refusal underperforms beats one.
5. ADD ONE ANALYSIS: local label variance among the k nearest training
   neighbours, as a competing predictor of miscoverage. It beat novelty in
   Srivastava's audit and we have everything needed to test it on 2.5M
   predictions. If it beats shift on our data, that is convergence at 100x their
   scale; if not, a real disagreement worth reporting.
6. Do not add the ESM-2 or LoRA arms for novelty. They address no gap found here.

## Coverage of this sweep

Searched: web (extended), PubMed via connector, Crossref, arXiv. Not searched
directly: Semantic Scholar, Scopus, Web of Science, ACS and Wiley full-text
indices. Guo 2026 is open access under CC BY but ScienceDirect refused both its
landing page and its PDF, so it is cited from its abstract and marked not read
in full. Its methods section is the most important thing still unread in this
project.

---

# Addendum, 2026-12-14: Guo 2026 read in full

The PDF arrived. The paper is closer than its abstract showed, and the verdict
holds but narrows.

## Design overlap, confirmed from Methods

| | Guo 2026 | MolShift-CP |
|---|---|---|
| representation | Morgan/ECFP4, radius 2, 2048 bits | identical |
| split ratio | 60/20/20 train/cal/test | identical |
| conformal quantile | higher empirical quantile at min{1, ceil[(n+1)(1-a)]/n} | identical formula |
| models | RF 5-member ensemble + histogram gradient boosting | rf + xgb (+ D-MPNN) |
| partitions | 20 scaffold-disjoint, seeds 42-61 | 5 regimes x 51 endpoints |
| targets | AR, EGFR (CHEMBL203), DRD2 (CHEMBL217), ESR1, PPARG, ABL1 | 30 ChEMBL incl. CHEMBL203, CHEMBL217 |

Two of his six targets are in our endpoint set.

## His Table 3 is our headline at quartile resolution

Standard split conformal, random forest, averaged over 20 partitions:

| training-similarity quartile | coverage | scaffold-balanced | mean width | mean abs error |
|---|---|---|---|---|
| Q1 (least similar) | 0.823 | 0.841 | 2.786 | 0.831 |
| Q2 | 0.886 | 0.897 | 2.786 | 0.691 |
| Q3 | 0.929 | 0.929 | 2.786 | 0.588 |
| Q4 (most similar) | 0.953 | 0.950 | 2.786 | 0.511 |

A 13.0-point monotone spread against our 16.6 across deciles. His Section 3.7
states the conclusion in the words we would use: a single global residual
quantile "systematically undercovered structurally remote molecules and
overcovered familiar molecules."

He also has the over/under-compensation result: similarity normalization gives
width 5.272 in the least-similar quartile and 1.600 in the most-similar, with
coverage moving to 0.980 and 0.792 respectively.

He also has an ACTIVITY-stratum analysis we lack entirely: coverage 0.859 in the
lowest activity quartile, 0.984 and 0.961 in the middle two, and 0.787 in the
highest. He attributes it to regression to the mean and heteroscedasticity.

## What the full read changes

**Confirmed: no i.i.d. control arm.** Section 2.1 - all 20 partitions are
scaffold-disjoint. He therefore attributes conditional undercoverage to scaffold
shift and cannot observe that it occurs identically under exchangeability. Our
random arm shows a LARGER conditional spread (0.9461 to 0.7804) with marginal
coverage exact at 0.8983. That is a correction to his causal framing, not a
replication of his result, and it is the single thing this project has that he
could not have seen.

**His Limitations name our remaining ground**, verbatim: "graph neural networks,
pretrained molecular encoders, quantile regressors, CV + , jackknife + , and
temporal validation were not evaluated. Similarity was measured using ECFP4
Tanimoto proximity and may not capture all relevant forms of domain shift."

**Weakened claim:** he ships a reproducibility package with split-level metrics,
paired-selection results and conditional-coverage tables. We can still claim
first release of per-molecule RESIDUALS, but not first release of
conditional-coverage data.

**Dead on arrival:** similarity-binned local conformal with quartile bins and a
30-molecule floor (his Section 2.4) is step 5.4, down to the fallback rule. Our
sensitivity grid is also pre-empted: he varied bins at 2/4/6/8 and floors at
15/30/50/75 and found no setting removes the coverage-width trade-off.

## Revised verdict: GO, on three claims only

1. **Conditional coverage spread under exchangeability.** Guo has no random arm;
   our spread is larger there than under any shifted regime. This reframes the
   phenomenon from a shift effect to a property of the marginal guarantee.
2. **Breadth he names as missing**: a graph neural network (D-MPNN, 1,170 runs),
   temporal validation (30 pairs), and cluster regimes beyond scaffold (Butina,
   UMAP).
3. **Scale**: 51 endpoints vs 6, 234 pairs, 3 model families, 2.5M
   molecule-level predictions, per-molecule residuals released.

Everything else in the original plan is now replication. That is not fatal -
replication at 8x the target count with a GNN and a temporal arm is publishable -
but it must be framed as confirmation plus one correction, not as a first
measurement.

## Added to the Phase 6 work list

- **Coverage by activity stratum.** Guo found 0.787 in the highest-activity
  quartile. We have never looked. If our data shows the same, it is independent
  confirmation; if not, it is a disagreement worth chasing. Either way a reviewer
  who has read Guo will ask.
- **Scaffold-balanced versus molecule-weighted coverage.** Guo reports both and
  finds reversals (ABL1: 0.911 by molecule, 0.886 by scaffold). We report only
  molecule-weighted. This is a real gap in our protocol.
