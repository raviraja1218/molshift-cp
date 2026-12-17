# Phase 7 LOCK

**Status: LOCKED** - 2026-12-17

- git commit: `a94275095b5fcee32d43f8884f99fdb02944f4ec-dirty`
- environment hash: `c6220ac38c38c48bbc538bbb90336c326f1fe1eda0ed6bde9b2343c48b423713` (unchanged since Phase 6: nothing installed, D27)
- frozen: `results/checkpoints/lora/`, 7020 paths
- manifest: `locks/phase7.lock.json`, 2832 files hashed
- verification: `(True, [])`
- verdict: `reports/phase7_verdicts.md`

## Lock conditions

| condition | result |
|---|---|
| entry: manifests 1-6 verify | PASS |
| every intended run completed, no errors | PASS |
| peak VRAM logged for every run | PASS |
| peak VRAM below 5632 MiB for every run | PASS |
| predictions in the identical Phase 4 schema | PASS |
| the Phase 5 conformal module is unchanged | PASS |
| H4 has a written verdict with confidence intervals | PASS |
| accuracy reported separately from calibration | PASS |
| adapter weights saved for every run | PASS |
| random-split correctness gate within 2 points | PASS |

## The runs

| | ChemBERTa-2 | MoLFormer-XL |
|---|---|---|
| parameters | 3,427,825 | 44,375,040 |
| runs | 702 | 702 |
| failures | 0 | 0 |
| peak VRAM | 3196 MiB | 5386 MiB |
| GPU hours | 5.7 | 45.0 |
| median epochs | 21 | 17 |

1,404 prediction files, 2,513,076 rows, every one schema-valid against the
Phase 4 contract with no change to that contract and none to the conformal layer.

## The correctness gate in full

| model     |   alpha |   coverage |   nominal |    diff | pass   |
|:----------|--------:|-----------:|----------:|--------:|:-------|
| chemberta |    0.05 |     0.9497 |      0.95 | -0.0003 | True   |
| chemberta |    0.1  |     0.9021 |      0.9  |  0.0021 | True   |
| chemberta |    0.2  |     0.8073 |      0.8  |  0.0073 | True   |
| molformer |    0.05 |     0.9502 |      0.95 |  0.0002 | True   |
| molformer |    0.1  |     0.8993 |      0.9  | -0.0007 | True   |
| molformer |    0.2  |     0.8021 |      0.8  |  0.0021 | True   |

## Verdict

| model     |   delta |   ci_lo |   ci_hi | excludes_zero   |
|:----------|--------:|--------:|--------:|:----------------|
| chemberta |  0.0025 | -0.0026 |  0.0071 | False           |
| molformer | -0.0012 | -0.0051 |  0.0024 | False           |

**H4 refuted.** Neither interval excludes zero. Full reasoning, the accuracy
tables and the accuracy-calibration dissociation are in
`reports/phase7_verdicts.md`.

## Recorded deviations

1. **Two config hashes in the MoLFormer predictions.** 558 runs carry
   `84dbcae1`, the 144 redone after the condition-7 failure carry `6108414`.
   The only difference is the batch rule: v1 keyed on p99 token length, v2 on
   the maximum, with a per-model threshold. Documented as D36 to D39.
2. **ChemBERTa was not re-run** under the v2 rule. Its worst run was 3,196 MiB,
   it never approached the cap, and a smaller batch would have changed its
   predictions for no benefit.
3. **Three seeds, not five**, for both language models - the plan's declared
   resource asymmetry. Every cross-family comparison is restricted to seeds 0-2
   so that ensemble-derived quantities are not comparing seed counts.
4. **The ESM-2 arm was not run** (D40). The stated reversal criterion was an
   ambiguous H4; H4 is not ambiguous.

## To unfreeze

`chmod -R u+w results/checkpoints/lora`, then re-run. Any change invalidates
`locks/phase7.lock.json`.
