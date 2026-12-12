# Phase 2 LOCK

**Status: LOCKED** — 2026-12-12

- git commit: `436cc927839071ffe3ac2e1cc2c8cd7d00e12eea-dirty`
- environment hash: `c6220ac38c38c48bbc538bbb90336c326f1fe1eda0ed6bde9b2343c48b423713`
- dataset: `artifacts/processed/v2/`, 51 tables, frozen read-only (51 paths)
- manifest: `locks/phase2.lock.json`, 91 files hashed
- verification: `(True, [])`

## Lock conditions

| condition | result |
|---|---|
| all 51 endpoints curated into v2, schema exact, none below 400 | PASS |
| 16 independent audit checks at zero | PASS |
| excluded assay set re-derived independently, nothing leaked into a label | PASS |
| no endpoint holds more compounds than the source database | PASS |
| zero stereocentre losses across the sweep | PASS |
| curation ledger reconciles for every endpoint | PASS |

Test suite: `pytest tests/` — 32 tests, Phase 1 and Phase 2. Two of them check
the assay-exclusion rule against answers known by construction rather than
checking its output.

## What this phase delivers

51 endpoints, 224,775 compounds.
30 ChEMBL 35 targets
(146,119 compounds, document years
1986–2024) and
21 TDC ADMET endpoints
(78,656).

Label-noise floor, pooled inter-document SD: median
**0.2857** log units. No endpoint's floor exceeds
0.29 of its own label IQR, so the noise-based endpoint
exclusion drafted earlier is unnecessary.

## The correction this phase made

v1, locked implicitly at `2cad2b4`, assigned each compound the median over every
activity record for its target and `standard_type`. That averaged biochemical
and whole-blood measurements of the same compound — up to 3.7 log units apart —
and EGFR wild-type with L858R/T790M constructs under one label.
1,349 records
from 105 assays are now excluded and
3,569 compounds
dropped for residual disagreement.

This mattered beyond data hygiene: assay formats entered use at different times,
so the label error correlated with publication year — the axis of the temporal
split — and would have made miscoverage from distribution shift
indistinguishable from miscoverage from label error. H2 is the project's
headline claim and this would have been the first thing a referee attacked.

## Carried forward into Phase 3

1. **Read `v2`, never `v1`.** v1 remains on disk carrying a `SUPERSEDED.txt`
   marker.
2. **`label_sd` is not measurement noise.** It is the spread across retained
   assay medians. `label_sd_within_assay` is the within-assay spread and is zero
   for any compound without two records inside one assay. The floor lives in
   `results/metrics/label_noise_components.csv`.
3. **`year_first` is the split axis** for temporal splits, and only the
   30 ChEMBL endpoints carry years. TDC
   endpoints cannot support a temporal split.
4. **`censored` is non-zero only on**
   `clearance_hepatocyte_az`, `clearance_microsome_az`.
   Residuals on censored rows are not errors and must be handled explicitly.
5. **`assay_ids` is the provenance** for every label; `n_assays` always equals
   its length.
6. Entry check: `manifest.require("p1", "p2")`.

## Not done

- **Step 2.0, the adversarial literature sweep.** `reports/novelty_memo.md` does
  not exist. This is a gate that must precede Phase 3, not Phase 2's lock.
- **No git remote.** This repository exists on one disk.
- Clean environment rebuild from `env/environment.yml` to clear unused PyTDC
  dependencies from `requirements.txt`.
- The 0.2857 floor has not been compared against
  the published ChEMBL reproducibility literature. The pre-filter figure, 0.6092,
  is the comparable one.
- TDC unit assignments unverified against original publications.

## To unfreeze

`chmod -R u+w artifacts/processed/v2` then re-run. Any change invalidates
`locks/phase2.lock.json`; `manifest.verify_manifest("p2")` will report it as
CHANGED.
