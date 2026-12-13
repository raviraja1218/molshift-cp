# Phase 3 LOCK

**Status: LOCKED** - 2026-12-13

- git commit: `e338f5021cd49a0c6cd781f61464f6fb968f5a70-dirty`
- environment hash: `c6220ac38c38c48bbc538bbb90336c326f1fe1eda0ed6bde9b2343c48b423713`
- frozen: `results/splits/` and `results/shift/`, 468 paths
- manifest: `locks/phase3.lock.json`, 511 files hashed
- verification: `(True, [])`

## Lock conditions

| condition | result |
|---|---|
| partitions disjoint, union equals the eligible row set | PASS |
| pooled median shift increases random < scaffold < butina < umap | PASS |
| temporal splits strictly ordered by document year | PASS |
| shift values present for every test molecule, no nulls | PASS |
| every calibration partition holds at least 100 molecules | PASS |
| no constitution group spans two partitions | PASS |
| every split records the parquet hash it indexes, and it matches | PASS |
| run inventory reconciles to 234 endpoint-split pairs | PASS |

Test suite: `pytest tests/` - 49 tests across Phases 1 to 3.

## What this phase delivers

234 endpoint-split pairs: 30 ChEMBL targets x 5 regimes, 21 TDC
endpoints x 4 (no document years, so no temporal arm). 207,302
test molecules carry a shift value at k = 1, 5, 10, 25 plus both decile
conventions.

Pooled median shift: random 0.3414 < scaffold 0.4776 < butina 0.6841 < umap 0.7116, with
temporal at 0.6029. Near-duplicate leakage falls beside it from
5.45% to
0.00%.

## Carried forward into Phase 4

1. **The run inventory is 234 pairs, not 255.** Phase 4's lock counts
   endpoints x splits x models x seeds from this number; the missing temporal
   arm on TDC is recorded explicitly in `split_sizes.csv`, not left as a gap.
2. **Row indices are positional into the frozen v2 parquet.** Every split file
   records that parquet's SHA-256. Re-verify before training.
3. **Not every row is in a split.** 46 single-atom rows are ineligible (D5) and
   1,681 rows in multi-year constitution groups are excluded from the temporal
   regime only (D8). Both sets are listed per split file.
4. **Mondrian capacity is already known.** 33 of 234 pairs hold
   fewer than 200 calibration molecules and cannot support ten shift-decile
   regions at Phase 5's 20-per-region floor. Column `max_mondrian_regions` in
   `split_sizes.csv`.
5. **The regimes span shift space; they are not a severity ladder** (D7). H2
   regresses coverage on the continuous shift decile, and the global decile
   edges pool across regimes. No claim should rest on UMAP being hardest.
6. Entry check: `manifest.require("1", "2", "3")`.

## Not done

- **Figure 1, the protocol schematic.** Drafted in Phase 9 instead; it is design
  rather than data and no lock condition depends on it.
- Step 2.0's novelty memo still does not exist.
- Still no git remote.

## To unfreeze

`chmod -R u+w results/splits results/shift`, then re-run. Any change invalidates
`locks/phase3.lock.json`; `manifest.verify_manifest("3")` reports it as CHANGED.
Per the execution plan, a frozen artefact that must change becomes a NEW
versioned directory and every consuming phase is re-run deliberately.
