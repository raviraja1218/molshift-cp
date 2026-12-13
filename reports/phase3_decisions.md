# Phase 3 decisions

## D1. Stereoisomer sets are atomic in split assignment (2026-12-13)

**Measured.** 14,414 of 224,775 rows (6.41%) share a constitution with another row
and differ only in stereochemistry, across 6,557 groups on 49 of 51 endpoints.
Largest group 8 members. Worst endpoints: CHEMBL2835_IC50 20.8%,
CHEMBL2971_IC50 15.9%, caco2_wang 15.7%, ames 14.9%.

**The problem.** Morgan fingerprints without chirality put every one of 267
probed groups at Tanimoto exactly 1.0. A split that does not keep them together
places one member in train and another in test at perfect similarity.

**Why it matters rather than being cosmetic.** Median label spread inside a group
is 0.34 log units, above the measured inter-document noise floor of 0.286, so the
difference is signal rather than measurement error. 53 of 267 groups (20%) differ
by more than one log unit.

**Decision.** Rows are grouped by the InChIKey's first block - the constitution
hash - and each group is treated as atomic when filling train, calibration and
test partitions, exactly as scaffold groups are. Applies to all five regimes.
Lock condition 7 asserts no group spans two partitions.

**Rejected alternative: chirality-aware fingerprints.** Median within-group
similarity only falls to 0.866, which still leaks, and it would make every shift
value incomparable with the published ECFP4 benchmarks this study is measured
against. One probed group (clearance_microsome_az, COHWEVSELQDEED) is at 1.0000
even with chirality on while its labels differ by 14.5, so no fingerprint-level
fix is sufficient in principle.

**Evidence.** results/metrics/stereo_groups.csv,
results/metrics/stereo_tanimoto_probe.csv, src/splits/stereo_census.py.

## D2. Descriptor failures are recorded, not dropped or filled (2026-12-13)

Dead and null descriptor columns are recorded per endpoint in
results/metrics/feature_report.csv but not removed, so every endpoint keeps an
identical column set. Phase 4 applies one global drop rule to the recorded
counts. Dropping per endpoint would give endpoints different feature spaces and
make the accuracy comparison across endpoints incoherent.

## D3. Ipc is stored as float64, not masked (2026-12-13)

Ipc is the information content of the adjacency matrix and grows exponentially
with molecular size, so it legitimately exceeds float32 range on large molecules
- 282 cells across 8 endpoints. Masking those to NaN loses real values to a
storage choice. Ipc keeps float64; every other descriptor stays float32. Whether
Ipc is useful at all is Phase 4's and Phase 8's question, not a reason to lose it
here.

## D4. Twelve descriptor columns carry chemical NaN, recorded and kept (2026-12-13)

8 BCUT2D descriptors (770 cells, 24 endpoints) and 4 Gasteiger partial-charge
descriptors (~735 cells, 23 endpoints) return NaN for molecules containing
elements RDKit has no parameters for - selenium above all, in the carbonic
anhydrase II selenium-sulfonamide series and elsewhere. 9,098 cells panel-wide,
affecting the same ~770 molecules across all twelve columns.

These molecules are real and traceable to source records, so they are NOT
dropped; the v2 tables are frozen and removing them would require a v3 and a
re-run of every consuming phase.

The descriptor block is not used by the Phase 4 baselines, which run on ECFP4,
nor by the splits, which use ECFP4 with Jaccard. It enters only the Phase 8
featurisation ablation. The rule pre-registered for that ablation: use a model
with native missing-value handling (XGBoost) or drop the twelve columns, applied
uniformly across all endpoints, with the choice recorded. Never impute - that
would invent partial charges for chemistry RDKit declined to parameterise.

Counts per endpoint and per column: results/metrics/feature_report.csv and the
per-endpoint sidecar artifacts/features/{endpoint}__features.json.
