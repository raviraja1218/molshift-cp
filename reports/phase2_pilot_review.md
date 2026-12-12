# Phase 2.2 pilot review — CHEMBL234_Ki (dopamine D3 receptor, Ki)

Generated 2026-12-12T12:34:22+00:00 · seed 0 · 100 compounds

Pilot target chosen for being representative rather than easy: 4,721 compounds, replicate noise floor 0.318 log units against a cross-endpoint median of 0.366, single assay type, and one of the five endpoints MoleculeACE also covers so the output can be cross-checked against an independently curated set.

## Stage counts

| endpoint_id   | stage                         | kind      |   n_in |   n_out |   removed |   collapsed | note                                                   |
|:--------------|:------------------------------|:----------|-------:|--------:|----------:|------------:|:-------------------------------------------------------|
| CHEMBL234_Ki  | 1_raw_activity_records        | filter    |   5508 |    5508 |         0 |           0 | target=CHEMBL234 assay_type=Ki, filters applied in SQL |
| CHEMBL234_Ki  | 2_pilot_sample                | sample    |   4681 |     100 |         0 |           0 | seed=0                                                 |
| CHEMBL234_Ki  | 3_aggregate_records           | aggregate |    126 |     100 |         0 |          26 | median pChEMBL per compound                            |
| CHEMBL234_Ki  | 4_rdkit_parse                 | filter    |    100 |     100 |         0 |           0 | SMILES -> mol                                          |
| CHEMBL234_Ki  | 5_standardise_parent_tautomer | filter    |    100 |     100 |         0 |           0 | chembl_structure_pipeline + RDKit TautomerEnumerator   |
| CHEMBL234_Ki  | 6a_stereo_preserved           | filter    |    100 |     100 |         0 |           0 | 0 molecules lost stereochemistry                       |
| CHEMBL234_Ki  | 6_fragment_check              | filter    |    100 |     100 |         0 |           0 | 0 rows still multi-fragment                            |
| CHEMBL234_Ki  | 7_inchikey_dedup              | aggregate |    100 |     100 |         0 |           0 | 0 compounds merged by InChIKey                         |

## Structure standardisation

- RDKit parse rate: **100/100**
- Survived full standardisation: **100/100**
- Multi-fragment after parent extraction: **0**
- Structures altered: **14/100**
- Merged by InChIKey: **0** groups

### Every altered structure, deposited vs curated

| chembl_id | deposited | curated |
| --- | --- | --- |
| CHEMBL78933 | `CCc1c(C2CCN(Cc3ccccc3)CC2)n[nH]c1-c1ccc(Cl)cc1` | `CCc1c(-c2ccc(Cl)cc2)n[nH]c1C1CCN(Cc2ccccc2)CC1` |
| CHEMBL93779 | `Oc1nc2c3c(ccc2[nH]1)CCC(CNCc1ccccc1)O3` | `O=c1[nH]c2ccc3c(c2[nH]1)OC(CNCc1ccccc1)CC3` |
| CHEMBL340313 | `COc1ccccc1N1CCN(C2CC3CC(NC(=O)c4ccc5ccccc5c4)CC3C2)CC1.O=…` | `COc1ccccc1N1CCN(C2CC3CC(NC(=O)c4ccc5ccccc5c4)CC3C2)CC1` |
| CHEMBL135395 | `O=C(O)C(=O)O.Oc1ccc2c(c1)OC(CNCc1ccccc1)CC2` | `Oc1ccc2c(c1)OC(CNCc1ccccc1)CC2` |
| CHEMBL541270 | `COc1ccccc1N1CCN(CCCCc2cc(-c3cccc([N+](=O)[O-])c3)no2)CC1.…` | `COc1ccccc1N1CCN(CCCCc2cc(-c3cccc([N+](=O)[O-])c3)no2)CC1` |
| CHEMBL1813585 | `COc1ccc(N2CCN(CCCCOc3ccc4c(c3)NC(=O)CC4)CC2)cc1.O=C(O)C(=…` | `COc1ccc(N2CCN(CCCCOc3ccc4c(c3)NC(=O)CC4)CC2)cc1` |
| CHEMBL2424668 | `Cl.O=C(Cc1ccc(OC2CCNCC2)cc1OCCF)N1CCC(N2C(=O)CCc3ccccc32)…` | `O=C(Cc1ccc(OC2CCNCC2)cc1OCCF)N1CCC(N2C(=O)CCc3ccccc32)CC1` |
| CHEMBL3819366 | `Cl.Fc1ccc(OCCCN2CCc3ccccc3C2)cc1` | `Fc1ccc(OCCCN2CCc3ccccc3C2)cc1` |
| CHEMBL3959209 | `Cl.Cl.c1ccc2c(c1)CCN(CCCc1nc3ccccc3[nH]1)C2` | `c1ccc2c(c1)CCN(CCCc1nc3ccccc3[nH]1)C2` |
| CHEMBL4590839 | `CCCN(CCCCNC(=O)c1cc2ccccc2[nH]1)CC1CC1c1cccc(F)c1.Cl` | `CCCN(CCCCNC(=O)c1cc2ccccc2[nH]1)CC1CC1c1cccc(F)c1` |
| CHEMBL5171721 | `O=C(O)C(=O)O.O=C1CCc2ccccc2N1CCN1CCN(c2ccccc2)CC1` | `O=C1CCc2ccccc2N1CCN1CCN(c2ccccc2)CC1` |
| CHEMBL5175054 | `O=C(O)C(=O)O.O=C1CCc2ccccc2N1CCCN1CCN(c2ccc(Cl)c(Cl)c2)CC1` | `O=C1CCc2ccccc2N1CCCN1CCN(c2ccc(Cl)c(Cl)c2)CC1` |
| CHEMBL5179930 | `O=C(O)C(=O)O.O=C1CCc2ccccc2N1CCCN1CCN(c2ccc(Cl)cc2Cl)CC1` | `O=C1CCc2ccccc2N1CCCN1CCN(c2ccc(Cl)cc2Cl)CC1` |
| CHEMBL5191141 | `[2H]c1c([2H])c([2H])c([C@@H]2C[C@@H](N3CCN(C([2H])([2H])[…` | `CN1CCN([C@@H]2C[C@@H](c3ccccc3)c3ccc(Cl)cc32)CC1(C)C` |

Structures drawn side by side in `artifacts/interim/pilot/CHEMBL234_Ki__changed_structures.png`.

## Deduplication self-test

The InChIKey dedup key is only trustworthy if it fires when it should and stays silent when it should not. Zero merges on a 100-compound sample proves neither, so three cases are asserted directly. All run on throwaway structures; nothing here reaches a curated table.

| case          | merged   | expected   | passed   | why                                                                |
|:--------------|:---------|:-----------|:---------|:-------------------------------------------------------------------|
| salt_form     | True     | True       | True     | a hydrochloride must collapse onto its parent after salt stripping |
| tautomer_pair | True     | True       | True     | 2-hydroxypyridine and 2-pyridone are the same compound             |
| enantiomers   | False    | False      | True     | enantiomers have different potencies and must stay separate        |
| bond_stereo   | False    | False      | True     | cis and trans isomers are different compounds                      |

**Verdict: PASS** (4/4 cases)

## Labels

- pChEMBL range: **4.92 – 9.64**, median 7.33
- Compounds with >1 record: **14**
- Median per-molecule label_sd among those: **0.018** log units
- Maximum per-molecule label_sd: **0.374** log units

### Multi-record compounds

| chembl_id     |   label |   n_records |   label_sd |   year_first |   year_last |
|:--------------|--------:|------------:|-----------:|-------------:|------------:|
| CHEMBL561622  |   6.28  |           5 | 0.373631   |         2009 |        2009 |
| CHEMBL85      |   7.845 |          10 | 0.3266     |         1998 |        2021 |
| CHEMBL27441   |   7.37  |           2 | 0.296985   |         1993 |        2003 |
| CHEMBL323557  |   5.965 |           2 | 0.106066   |         2001 |        2005 |
| CHEMBL424294  |   9.64  |           3 | 0.0750555  |         2002 |        2010 |
| CHEMBL388247  |   7.95  |           2 | 0.0707107  |         2007 |        2007 |
| CHEMBL283034  |   6.485 |           2 | 0.0212132  |         1996 |        1997 |
| CHEMBL177031  |   5.67  |           2 | 0.0141421  |         1997 |        1997 |
| CHEMBL3819567 |   7.495 |           2 | 0.00707107 |         2016 |        2016 |
| CHEMBL334545  |   6.42  |           2 | 0          |         1997 |        2005 |
| CHEMBL3289643 |   5.34  |           2 | 0          |         2014 |        2014 |
| CHEMBL3818200 |   6.47  |           2 | 0          |         2016 |        2016 |
| CHEMBL3959209 |   5.66  |           2 | 0          |         2016 |        2016 |
| CHEMBL132884  |   7.51  |           2 | 0          |         1997 |        2005 |

## Document years

- Range: **1993 – 2024**
- Distinct first-disclosure years: **28**
- `year_first` is the earliest document year for the compound: a compound exists from its first disclosure, which is the correct semantics for a prospective temporal split.

## Locked output schema

Fixed here and not changed in 2.3. Phase 3 reads it; Phase 4's prediction schema joins against it.

| column | dtype | meaning |
| --- | --- | --- |
| `endpoint_id` | str | target + assay type, e.g. CHEMBL234_Ki |
| `source` | str | chembl35 or tdc |
| `chembl_id` | str | molecule ChEMBL identifier |
| `source_record_id` | str | pipe-joined molregno list — lock condition 7 traceability |
| `smiles` | str | curated structure after standardisation and tautomer canonicalisation |
| `smiles_deposited` | str | structure as deposited, retained for audit |
| `inchikey` | str | standard InChIKey of the curated structure, deduplication key |
| `label` | float64 | median pChEMBL across the compound's records |
| `n_records` | int64 | number of activity records aggregated |
| `label_sd` | float64 | per-molecule label noise — separates wrong from honestly uncertain |
| `n_merged` | int64 | compounds collapsed into this row by InChIKey |
| `year_first` | int64 | earliest document year — the temporal split axis |
| `year_last` | int64 | latest document year |
| `assay_type` | str | IC50 / Ki / EC50, one per endpoint |
| `task` | str | regression or classification |

## Inspection notes

_To be completed by eye before 2.3 runs. The plan requires this; a pilot signed off without it is not a pilot._

- [ ] Altered structures reviewed in the PNG; no salt stripped to the wrong fragment
- [ ] No tautomer canonicalised into an implausible form
- [ ] Label distribution has the shape a pChEMBL distribution should have
- [ ] No spike at a round number suggesting censored or imputed values
- [ ] Label range plausible for Ki, units confirmed as pChEMBL
- [ ] Exactly one assay type present
- [ ] Year spread wide enough for a temporal split
- [ ] Per-stage drop counts match expectation; no stage removed more than expected
- [ ] Output reads back from parquet with no type coercion surprises

Reviewer: ______________  Date: ______________

