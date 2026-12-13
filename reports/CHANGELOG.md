# Changelog

Versioned artefact changes. The procedure for any frozen artefact that must
change: new versioned directory, record which phases consumed the old version,
re-run every one of them, log it here, delete the old version only after the new
results lock.

## artifacts/processed/v1 -> v2 (2026-12-12, commit 436cc92)

**Reason.** v1 assigned each compound the median over every activity record for
its target and standard_type. The 2.4 audit of within-document variance found
4,725 of 5,389 high-variance within-document groups (88%) spanned more than one
assay: the same compound measured biochemically and in human whole blood (up to
3.7 log units apart), EGFR wild-type and L858R/T790M recombinant constructs
under one endpoint label, Factor Xa binding with and without Zn2+ averaged
together.

**Why it could not be deferred.** Assay formats entered use at different times,
so the label error correlates with publication year - the axis of the temporal
split. Miscoverage from distribution shift would have been indistinguishable
from miscoverage from label error, and H2 is the project's headline claim.

**Change.** Exclude an assay whose median-polish offset against the target
consensus exceeds 1.0 log unit where it shares at least 5 compounds with other
assays; reduce each retained assay to its own median before taking the label as
the median across assays; drop compounds whose retained assay medians still span
over 1.0 log unit. 105 of 15,759 assays excluded, 3,569 compounds dropped,
224,775 retained, 0 endpoints below the 400 floor.

**Phases consumed by the old version.** None. v1 was never locked and no
downstream phase had been run against it, so the re-run cost one evening.

**Re-run.** All 51 endpoints rebuilt; audit, label-noise estimates, validity
report and datasheets regenerated.

**Old version.** artifacts/processed/v1 retained on disk with a SUPERSEDED.txt
marker. Not deleted, so the two can be compared if later numbers surprise.
