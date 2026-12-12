# Phase 2 decision record

Written during step 2.1b, endpoint selection. Each decision is mechanical or
evidenced, and each is reversible before Phase 4 training begins.

## Endpoint selection rule (pre-registrable as one sentence)

Top 30 ChEMBL targets by distinct compound count, subject to at least 400 compounds,
at least 15 distinct document years, one assay type per target chosen by larger count,
and at most 2 targets per ChEMBL level-5 protein class.

Applied to a candidate pool of 299 targets. Result: 30 endpoints, 23 distinct level-5
classes, 18 IC50 and 12 Ki, 150,723 compounds, smallest endpoint 3,575. Five targets
were excluded by the family cap and are listed in chembl_target_selection.csv.

Rationale for the family cap: Phase 8 confirmatory statistics are Wilcoxon signed-rank
tests paired across endpoints, which treat endpoints as independent. Eight carbonic
anhydrase isoforms are not eight independent observations. The cap uses ChEMBL's own
protein classification rather than a judgement of ours. Level 5 was chosen because it
is the shallowest depth at which the known clusters separate correctly while kinases
remain spread across distinct classes; level 6 adds only 7 further classes.

Residual family correlation is reported as a limitation and tested by a
family-collapsed sensitivity analysis in Phase 8.

## Sources included and excluded

- ChEMBL 35: included, 30 protein-target regression endpoints with document years.
- TDC ADMET: included, 21 of 22 endpoints.
- MoleculeACE: NOT a separate endpoint set. Used as cross-source validation on the 5
  overlapping endpoints, for the cliff_mol annotation, and for published per-target
  results to sanity-check Phase 4.
- MoleculeNet: dropped entirely. Three of eight overlap TDC endpoints, BACE duplicates
  CHEMBL4822, and Tox21 and SIDER are multi-task with sparse labels. The remaining two,
  ClinTox and HIV, are heavily represented in chemical language model pre-training
  corpora, which would confound H4 specifically: a scale-versus-calibration comparison
  on memorised data measures memorisation, not calibration.
- QM9: deferred until the 3D arm survives the Phase 6 scope review.

## Duplicate target resolution

hERG appears in both ChEMBL (CHEMBL240, IC50, 7,353 compounds, 22 document years) and
TDC (herg, 655 compounds, no years). The ChEMBL version is kept and the TDC endpoint
dropped, leaving 21 TDC endpoints. Beta-secretase 1 (CHEMBL4822) likewise supersedes
MoleculeNet BACE, which is moot since MoleculeNet is dropped.

## Label-noise floor method

Primary method: within-ChEMBL replicate disagreement. For each compound with records
in at least 2 distinct documents AND 2 distinct assays, and with at least 2 distinct
values, the per-compound standard deviation of pChEMBL is computed; the endpoint's
noise floor is the median of those. Measurable for all 30 endpoints with 34 to 322
usable replicate compounds each.

Result: median 0.366 log units across endpoints, IQR 0.306 to 0.433, range 0.071
(coagulation factor X) to 1.016 (JAK2). This sits slightly below the roughly 0.5 log
units the literature reports for mixed-source IC50 data, in the direction expected for
single-assay-type, confidence-filtered data.

Critical prerequisite: activities.potential_duplicate must be excluded. Without that
filter the apparent noise floor is 0.000 log units for most endpoints, because the same
measurement is recorded against multiple documents. A measured noise floor of exactly
zero is the signature of this error.

TDC endpoints have no replicate structure, so their noise estimates come from cited
literature values and are labelled as such.

## Assay-format filtering: tested and rejected

Restricting each endpoint to its modal bao_format was tested as a uniform curation
rule. Rejected: median per-endpoint SD moved from 0.366 to 0.373 (no improvement),
only 9 of 30 endpoints improved, and 9 of 30 lost more than half their replicate
compounds.

Further, bao_format is unreliable in ChEMBL 35. Examples from CHEMBL2971 (JAK2):
assays described as "Inhibition of JAK2 in human whole blood" are labelled
"single protein format", while "Inhibition of human recombinant N-terminal
hexahistidine tagged JAK2" is labelled "cell-based format". The field cannot separate
enzymatic from cellular assays. Recorded in the ChEMBL datasheet as a known bias.

## JAK2 and endpoint heterogeneity

CHEMBL2971 has a replicate SD of 1.016 log units and a median spread of 2.04. Inspection
shows this is largely genuine assay heterogeneity rather than measurement error: records
span the JH1 kinase domain, the JH2 pseudokinase domain, full-length protein, V617F mutant
and wild type, recombinant enzymatic readouts, cell-based STAT5 phosphorylation, and whole
blood functional assays, at varying ATP concentrations. One compound (molregno 494066)
differs by 2.06 log units between its JH2 and JH1 domain measurements alone.

JAK2 is retained rather than dropped, because dropping it would be data-dependent
selection. It is flagged as high-noise, its floor is reported in Table 1, and Phase 6
re-runs the headline result excluding the highest-noise endpoints as a sensitivity check.

## Curated table schema addition

Where a compound has multiple activity records, the curated table retains n_records and
label_sd alongside the aggregated median pChEMBL. This makes per-molecule label noise
available to Phase 6 as a confounder, and lets "wrong" be distinguished from "honestly
uncertain" at molecule level rather than only per endpoint.

## Record locations, deviating from the written plan

The plan placed provenance.csv under data/interim/ and download_manifest.json under
artifacts/processed/. Both directories are gitignored, which would leave the provenance
table and the locked endpoint manifest on one disk only and break the Phase 9
requirement that make reproduce work on a clean checkout. Both now live under
results/metrics/, which the project tree designates as committed.

Files moved: provenance.csv, endpoint_manifest.csv, chembl_target_selection.csv,
chembl_target_survey.csv, chembl_candidates_with_families.csv, replicate_noise_survey.csv,
assay_format_diagnosis.csv, target_families.csv. artifacts/interim/ now holds only
genuinely disposable intermediates.

## CHECKSUMS.sha256 scope

CHECKSUMS.sha256 describes files that currently exist in the store. The line for
chembl_35_sqlite.tar.gz was removed when the archive was deleted after extraction, since
a checksum file containing entries for absent files cannot satisfy lock condition 1. The
archive's SHA-256, and the fact that it verified against EBI's published checksum before
extraction, are retained in provenance.csv as the audit trail.

## TDC provenance form

PyTDC resolves its own downloads internally, so the stored artefact is the exported CSV
rather than the raw upstream file. Provenance records the exact reproducing call, for
example PyTDC==1.1.15:tdc.single_pred.ADME(name='caco2_wang').get_data(). Raw TDC
archives were never placed in the store. Per-dataset licences are enumerated in the TDC
datasheet at step 2.5.

## Tautomer canonicalisation and stereochemistry — bug caught by the 2.2 self-test

The deduplication self-test introduced in step 2.2 asserts that a hydrochloride collapses
onto its parent, that 2-hydroxypyridine and 2-pyridone collapse together, and that
enantiomers and cis/trans isomers do not. On first run the enantiomer case failed:
D- and L-alanine produced identical full InChIKeys.

Cause: RDKit's TautomerEnumerator defaults tautomerRemoveSp3Stereo to True, discarding
sp3 stereocentres adjacent to tautomerisable groups. An amino acid's alpha carbon
planarises in the enol form, so its configuration was lost.

Left undetected this would have merged every enantiomeric pair across all 30 ChEMBL
endpoints, averaging compounds with different potencies into single rows and inflating
apparent label noise. It would have surfaced in Phase 6 as unexplained variance with no
route back to its cause.

Fix: the TautomerEnumerator is constructed once at module level from CleanupParameters
with tautomerRemoveSp3Stereo and tautomerRemoveBondStereo both set to False, and
maxTautomers at 256. A fourth self-test case covers double-bond stereochemistry.

This is the reason the pilot step is not optional. A 100-compound sample produced zero
InChIKey merges, so the deduplication step would have appeared to work while being
silently wrong; only an asserted negative case exposed it.
