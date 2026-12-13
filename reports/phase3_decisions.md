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

## D5. Single-atom species are ineligible for splits (2026-12-13)

**Measured.** 46 rows of 224,775 (0.02%) are a single heavy atom:
solubility_aqsoldb 43 (bare [Au], [Hg], [Cr], [Be], [Sn] and similar),
CHEMBL205_Ki 1 (S, from [Na+].[SH-]), CHEMBL261_Ki 1 (S), dili 1 ([Li+]).

**Why they cannot stay.** A Morgan fingerprint of one atom sets one bit, so its
Tanimoto to every other structure is near zero regardless of chemistry. That
places it in the top shift decile for representational reasons unrelated to
distribution shift - corrupting the project's central measurement - and it makes
the UMAP layout diverge to NaN coordinates (CHEMBL205_Ki, confirmed, with
init='random' failing identically, so it is the optimisation and not the
initialisation).

**Decision.** Rows with fewer than 2 heavy atoms are excluded from split
construction. They remain in artifacts/processed/v2, which stays the complete
curation record; the excluded row indices are written into every split file and
counted in results/metrics/split_sizes.csv. No endpoint loses the 400-compound
floor or the 100-molecule calibration floor. Phase 3 lock condition 1 therefore
reads: the three partitions are disjoint and their union equals the ELIGIBLE row
set, with the ineligible set recorded.

**Rejected alternative: require a carbon atom.** It would have cost 164 rows but
excluded NS(=O)(=O)NO and NS(=O)(=O)O - sulfamide and sulfamic acid - which are
genuine carbonic anhydrase inhibitors with real measured Ki, on a panel that
includes carbonic anhydrase II. It also excluded azide, diphosphate and
hydroxylamine, all real records. The rule was both too broad and not aimed at the
failure, which was a single atom rather than an absent element.

**Rejected alternative: a minimum fingerprint bit count.** Defining eligibility
by the featurisation that is also the object of study is circular, and the
threshold would have been tuned until UMAP converged.

## D6. Source-data defects found while investigating D5, recorded not fixed (2026-12-13)

Found in the course of the above; all are source defects, not curation errors,
and none are repaired here because repairing them means inventing structures.

1. **Corrupt structures in bbb_martins.** Row 63 is named propanidid - a
   substantial anaesthetic - and deposited as [CH2-][CH-]C, which standardises
   faithfully to propane. Row 1546 is named ethyl-loflazepate, a benzodiazepine,
   deposited as C=C. These sit alongside that dataset's 19.05% label-conflict
   rate (Phase 2), and together they are a finding about bbb_martins as a
   benchmark.
2. **Salt-form labels detached from their structure.** The standardiser's
   counterion dictionary strips recognised salts, so solubility_aqsoldb row 1985
   (guanidinium benzoate) retains only guanidinium while its measured solubility
   belongs to the salt. AqSolDB also deposits "lanthanum trinitrate" as bare
   [La] and "methane; sulfuric acid" as a pair from which methane survives. For
   solubility specifically the salt form dominates the measurement, so these
   labels do not describe the retained structure.
3. **A coordination complex treated as a salt.** cyp2c9_veith row 1206 is
   cisplatin, Cl[Pt]Cl.N.N; the ammine ligands are stripped as salts, leaving
   [Cl][Pt][Cl].
4. **Distinct constitutions sharing an identical ECFP4.** 45 of 51 endpoints
   contain them, up to 335 in CHEMBL220_IC50. These sit at Tanimoto 1.0 despite
   being different molecules, so constitution grouping (D1) does not catch every
   perfect-similarity pair. NOT grouped away: grouping on fingerprint would make
   the splits depend on the featurisation, and a D-MPNN reading the molecular
   graph can distinguish them. Reported through the leakage audit's >0.9 counts.

## D7. The regimes span shift space; they are not a strict severity ladder (2026-12-13)

**Pooled ordering holds.** Median shift across 51 endpoints:
random 0.3414 < scaffold 0.4776 < butina 0.6841 < umap 0.7116. Near-duplicate
leakage falls monotonically with it: 5.45% -> 1.41% -> 0.08% -> 0.00% of test
molecules above Tanimoto 0.9 to any training molecule. Lock condition 2, which is
stated on the pooled audit, is satisfied.

**Per endpoint it does not hold.** 14 of 51 endpoints violate the ordering, in two
patterns with one mechanism:
  - butina > umap on 11 ChEMBL targets (CHEMBL237_Ki 0.690 vs 0.586;
    CHEMBL234_Ki 0.636 vs 0.540)
  - scaffold > butina on ames, ld50_zhu, solubility_aqsoldb

Butina at similarity 0.40 produces thousands of clusters, many of them
singletons, and size-descending fill sends singletons to test. So Butina
preferentially tests the most ISOLATED molecules. UMAP with 20 clusters holds out
contiguous regions whose members resemble each other but need not be far from
training. These are two different kinds of hardness, not two points on one scale.

**UMAP severity is unstable in K.** Measured on 7 endpoints at K in 5, 10, 20, 40,
80, reusing the frozen embeddings so only the clustering changes. CHEMBL237_Ki:
0.5622, 0.7124, 0.5857, 0.6369, 0.6309 - a 0.15 log-unit swing with no monotone
trend. K=10 beats Butina on 6 of 7 endpoints and K=20 on 4 of 7, but CHEMBL203_IC50
beats it at no K at all.

**Decision.** K stays at 20, the value fixed in the Phase 3 plan before any of
this was measured. Selecting K=10 because it scores best against the expected
ordering would be tuning the regime to the answer, and the instability shows it
would not transfer to the 44 endpoints not tested.

**Consequence for the analysis, and it is an improvement.** The five regimes are
INSTRUMENTS FOR SPANNING SHIFT SPACE, not a ranked severity scale. The project's
own design already implies this: H2 regresses coverage on the continuous shift
decile, and the global decile edges pool across every regime. The pooled
monotonicity is a sanity check that the instruments span the range in the
expected direction - not a claim that each regime is uniformly harder than the
last. No manuscript claim should rest on "UMAP is the hardest regime", because
on these data that depends on an arbitrary cluster count.

**Reportable independently.** A random split leaves up to 18.11% of test
molecules with a near-twin in training (CHEMBL220_IC50; median 5.45% across
endpoints). That is the motivating observation of the whole project, measured.

## D8. Multi-year constitution groups are excluded from the temporal regime (2026-12-13)

**The collision.** D1 keeps constitution groups atomic, because stereoisomers
share an achiral fingerprint and sit at Tanimoto 1.0. A temporal split requires
that nothing measured after the cutoff reaches training. For a group whose
stereoisomers were first disclosed in different years - one enantiomer in 2015,
its partner in 2021 - these are incompatible: assigning the group by its earliest
year puts a 2021 measurement in training, and assigning by its latest puts a 2015
one in test. Both constraints are individually correct.

**Measured.** 710 of 140,133 constitution groups span more than one year (0.51%),
holding 1,681 of 146,117 ChEMBL rows (1.15%). Widest span 28 years. Worst
endpoints: CHEMBL237_Ki 4.44% of rows, CHEMBL220_IC50 3.60%, CHEMBL233_Ki 3.37%.

**Decision.** Those groups are dropped from the TEMPORAL regime only and
recorded per split in `regime_excluded_indices`. They participate unchanged in
random, scaffold, Butina and embedding-cluster. Lock condition 3 - no test
compound from a document year earlier than the latest training year - then holds
at row level exactly as written, asserted by
`tests/test_phase3.py::test_temporal_splits_are_strictly_ordered`.

**Rejected alternative: assign the group by its latest year.** It moves the leak
rather than removing it, putting an early-disclosure row into test.

**Rejected alternative: declare the temporal variable a property of the
constitution** - that a later stereoisomer of an already-disclosed scaffold is
not new chemistry. Arguable, but it evaluates the lock condition on a different
variable from the one it names, and at 1.15% the exact fix costs little enough
that the weaker claim is not worth making.

**How it was found.** The first version of
`test_temporal_splits_are_strictly_ordered` failed with 71 violations while a
hand-written diagnostic reported zero, because the diagnostic compared row years
against GROUP-year boundaries and the test compared row years against row years.
The test was right. A check that agrees with the thing it checks is not a check.
