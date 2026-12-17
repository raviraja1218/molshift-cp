# Pre-registration: a retrospective statement

**Written 2026-12-18, after all four hypothesis verdicts existed. This document
is NOT a pre-registration and must never be described as one.**

The execution plan called for a pre-registration document written at the start
of the hypothesis-testing phase, naming the four hypotheses, the primary metric
for each, and which comparisons count as confirmatory, committed so the
timestamp is verifiable. That document was not written.

Writing one now and presenting it as pre-registration would be fabrication: a
document nominating as confirmatory exactly the comparisons that came out well
is the precise thing the practice exists to prevent, and the git history would
expose it in a minute. So this states instead what the record can actually
support, with the commits that support it.

## What the repository can prove

Every claim below is checkable with `git show <hash>`.

| Date | Commit | What it establishes |
|---|---|---|
| 2026-12-12 | `b999ec8` | H1, H2 and H4 named in `reports/phase2_decisions.md`, two days before any model was trained |
| 2026-12-12 | `b999ec8` | ClinTox and HIV excluded **to protect H4**: "heavily represented in chemical language model pre-training corpora, which would confound H4 specifically: a scale-versus-calibration comparison on memorised data measures memorisation, not calibration" |
| 2026-12-12 | `b999ec8` | JAK2 retained despite a 1.016 log-unit replicate SD "because dropping it would be data-dependent selection" |
| 2026-12-12 | `436cc92` | H3 named in the Phase 2 curation decisions |
| 2026-12-13 | `ecd61fc` | The pre-registered H2 statistic tested and **reported as failed**: rho +0.061, p = 0.41 |
| 2026-12-14 | `2a8b65e` | The per-molecule H2 form first computed - a day AFTER the failure was recorded |
| 2026-12-11 to 17 | seven tags | Each phase locked and tagged before the next began, so decision order is reconstructable |

The two Phase 2 decisions are the strongest evidence here, and neither could be
retrofitted. Excluding two usable datasets to protect a hypothesis not tested for
another five days is a costly choice that only makes sense if the hypothesis was
real at the time. Retaining a high-noise endpoint on the explicit grounds that
dropping it would be data-dependent selection is the same discipline, recorded
before there was anything to gain by claiming it.

## The H2 record in full, because it is the load-bearing evidence

On 2026-12-13, `reports/phase4_findings.md` recorded under the heading "The
pre-registered form of H2 has no predictive value" a table of eight candidate
statistics, with the pre-registered one labelled as such and reported at
**+0.061, p = 0.41**, wrong-signed in three of five regimes.

Seven alternatives were computed in the same table, several of which worked far
better - Wasserstein distance between calibration and test shift at +0.292
(p = 5.2e-05), the mean shift gap at +0.283. **None was substituted for the
pre-registered statistic.** The same document states: "H2 as pre-registered
fails and must be reported failing."

That document also records, dated and in the open, that the headline moved from
marginal to conditional coverage after seeing Phase 4 results. That is a
post-hoc change of emphasis and it is labelled as one here rather than hidden.

An analysis tuned to its outcome does not report its primary statistic failing,
list the better alternatives beside it, and decline to swap them.

## Classification for the Phase 8 statistics

A binary confirmatory/exploratory split would be too coarse to be honest, since
the hypotheses were fixed in advance but most of their statistics were not.
Three tiers, and `final_statistics.csv` carries this as its `kind` column:

| tier | meaning | which comparisons |
|---|---|---|
| `confirmatory` | hypothesis AND primary statistic fixed before the data were seen | **H2 only**: endpoint-level Spearman between mean test shift and marginal miscoverage. It failed. |
| `prespecified-hypothesis` | hypothesis named before the data, statistic chosen during analysis | H1 coverage-vs-shift slope; H3 repair comparison; H4 coverage difference against classical |
| `exploratory` | both chosen after seeing data | H2 per-molecule risk ratio; H2b label-variance control; the shift-gap statistics; every ablation |

The consequence, stated plainly because it is the point: **H2's per-molecule
result - the one that worked, the 4.07x risk ratio - is exploratory. Its
pre-registered form, which failed, is the confirmatory one.** Labelling them the
other way round would be exactly the manipulation this document exists to rule
out.

Multiplicity correction in 8.5 applies to the confirmatory and
prespecified-hypothesis tiers. Exploratory results are reported with uncorrected
p-values and are never described in confirmatory language anywhere in the
manuscript.

## What the manuscript must say

A sentence in Methods, not buried in supplementary: this study was not
prospectively pre-registered; the hypotheses were fixed before data collection
and are documented in the repository at the commits above; the primary statistic
for H2 was fixed in advance and failed, and is reported as failing; the primary
statistics for H1, H3 and H4 were chosen during analysis; all remaining
comparisons are exploratory.

A paper that says this is publishable. A paper that implies a pre-registration it
does not have is not, and the implication is what reviewers check.
