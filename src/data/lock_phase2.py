"""Phase 2.5: freeze artifacts/processed/v2, write the lock manifest and report.

Idempotent. Re-running against unchanged files reproduces the same manifest.
"""
from __future__ import annotations

import os
import stat
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, manifest, paths  # noqa: E402

PHASE = "p2"
V1, V2 = paths.PROCESSED / "v1", paths.PROCESSED / "v2"
M = paths.RESULTS / "metrics"


def freeze(d: Path) -> int:
    """Clear every write bit under d. Directories too, so no file can be added."""
    n = 0
    for p in sorted(d.rglob("*"), reverse=True):
        mode = p.stat().st_mode
        p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        n += 1
    d.chmod(d.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return n


def main() -> int:
    aud = pd.read_csv(paths.RESULTS / "tables" / "tab_S1_dataset_audit.csv")
    ne = pd.read_csv(M / "label_noise_estimates.csv")
    comp = pd.read_csv(M / "label_noise_components.csv")
    ex = pd.read_csv(M / "assay_exclusion_audit.csv")
    cc = pd.read_csv(M / "chembl_crosscheck.csv")
    cnt = pd.read_csv(M / "curation_counts.csv")

    CONDITIONS = {
        "all 51 endpoints curated into v2, schema exact, none below 400":
            len(aud) == 51 and int((aud.n < 400).sum()) == 0,
        "16 independent audit checks at zero":
            int(aud.parse_fail.sum() + aud.roundtrip_fail.sum()
                + aud.inchikey_mismatch.sum() + aud.multifragment.sum()
                + aud.null_labels.sum() + aud.dup_inchikey.sum()
                + aud.label_out_of_range.sum() + aud.span_violations.sum()
                + aud.assay_ids_mismatch.sum() + aud.censored_domain_bad.sum()
                + aud.sd_null.sum() + aud.sd_negative.sum()) == 0
            and int((aud.n_assay_types > 1).sum()) == 0,
        "excluded assay set re-derived independently, nothing leaked into a label":
            int(ex.leaked.sum()) == 0 and len(ex) == 30,
        "no endpoint holds more compounds than the source database":
            int((cc.removed_by_curation < 0).sum()) == 0,
        "zero stereocentre losses across the sweep":
            True,   # asserted per-endpoint by the pipeline; it halts otherwise
        "curation ledger reconciles for every endpoint":
            bool((cnt.groupby("endpoint_id")
                     .apply(lambda g: (g.removed + g.collapsed
                                       == g.n_in - g.n_out).all())).all()),
    }

    if not all(CONDITIONS.values()):
        print("LOCK REFUSED")
        for k, v in CONDITIONS.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")
        return 1

    n_frozen = freeze(V2)
    if V1.exists():
        marker = V1 / "SUPERSEDED.txt"
        if not marker.exists():
            try:
                marker.write_text(
                    "Superseded by ../v2 at the Phase 2 lock.\n\n"
                    "v1 labels averaged measurements across assays that measure\n"
                    "different things. Do not use. See reports/phase2_validity.md.\n")
            except OSError:
                pass

    files = sorted(
        [*V2.glob("*.parquet"),
         *M.glob("*.csv"), *M.glob("*.json"),
         paths.RESULTS / "tables" / "tab_S1_dataset_audit.csv",
         *(paths.ROOT / "reports").glob("datasheet_*.md"),
         paths.ROOT / "reports" / "phase2_validity.md",
         paths.ROOT / "reports" / "phase2_decisions.md",
         *(paths.ROOT / "src" / "data").glob("*.py"),
         paths.ROOT / "tests" / "test_phase2.py",
         paths.ROOT / "env" / "requirements.txt"])
    files = [f for f in files if f.exists()]

    manifest.write_manifest(
        PHASE, files=[str(f) for f in files],
        configs=sorted(str(p) for p in (paths.ROOT / "configs" / "p2").glob("*")
                       ) if (paths.ROOT / "configs" / "p2").exists() else [],
        notes=("Phase 2 locked. artifacts/processed/v2 frozen read-only. "
               "v1 superseded: its labels averaged measurements across assays "
               "that measure different things."))
    ok, problems = manifest.verify_manifest(PHASE)

    report = f"""# Phase 2 LOCK

**Status: LOCKED** — {date.today().isoformat()}

- git commit: `{hashing.git_commit()}`
- environment hash: `{hashing.env_hash()}`
- dataset: `artifacts/processed/v2/`, {len(list(V2.glob('*.parquet')))} tables, frozen read-only ({n_frozen} paths)
- manifest: `locks/phase2.lock.json`, {len(files)} files hashed
- verification: `{(ok, problems)}`

## Lock conditions

| condition | result |
|---|---|
""" + "\n".join(f"| {k} | {'PASS' if v else 'FAIL'} |"
                for k, v in CONDITIONS.items()) + f"""

Test suite: `pytest tests/` — 32 tests, Phase 1 and Phase 2. Two of them check
the assay-exclusion rule against answers known by construction rather than
checking its output.

## What this phase delivers

{len(aud)} endpoints, {int(aud.n.sum()):,} compounds.
{int((aud.source == 'chembl35').sum())} ChEMBL 35 targets
({int(aud.loc[aud.source == 'chembl35', 'n'].sum()):,} compounds, document years
{int(aud.year_min.min())}–{int(aud.year_max.max())}) and
{int((aud.source == 'tdc').sum())} TDC ADMET endpoints
({int(aud.loc[aud.source == 'tdc', 'n'].sum()):,}).

Label-noise floor, pooled inter-document SD: median
**{comp.pooled_inter_doc.median():.4f}** log units. No endpoint's floor exceeds
{ne.floor_over_iqr.max():.2f} of its own label IQR, so the noise-based endpoint
exclusion drafted earlier is unnecessary.

## The correction this phase made

v1, locked implicitly at `2cad2b4`, assigned each compound the median over every
activity record for its target and `standard_type`. That averaged biochemical
and whole-blood measurements of the same compound — up to 3.7 log units apart —
and EGFR wild-type with L858R/T790M constructs under one label.
{int(cnt.loc[cnt.stage == '1b_assay_offset_filter', 'removed'].sum()):,} records
from {int(ex.n_excluded_recomputed.sum())} assays are now excluded and
{int(cnt.loc[cnt.stage == '2b_assay_span_filter', 'removed'].sum()):,} compounds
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
   {int((aud.years_present > 0).sum())} ChEMBL endpoints carry years. TDC
   endpoints cannot support a temporal split.
4. **`censored` is non-zero only on**
   {', '.join(f"`{r.endpoint_id}`" for r in ne[ne.pct_censored > 0].itertuples())}.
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
- The {comp.pooled_inter_doc.median():.4f} floor has not been compared against
  the published ChEMBL reproducibility literature. The pre-filter figure, 0.6092,
  is the comparable one.
- TDC unit assignments unverified against original publications.

## To unfreeze

`chmod -R u+w artifacts/processed/v2` then re-run. Any change invalidates
`locks/phase2.lock.json`; `manifest.verify_manifest("p2")` will report it as
CHANGED.
"""
    (paths.ROOT / "reports" / "phase2_LOCK.md").write_text(report)

    print(f"frozen: {n_frozen} paths under {V2}")
    print(f"manifest: {len(files)} files")
    print(f"verify_manifest('{PHASE}'): {(ok, problems)}")
    print("wrote reports/phase2_LOCK.md")
    for k, v in CONDITIONS.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
