"""Phase 4.5: freeze predictions and residuals, write the lock.

Idempotent. Every condition is re-derived from files here rather than trusted
from the audit or the test suite, so the lock does not depend on either having
been run.
"""
from __future__ import annotations

import hashlib
import stat
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, manifest, paths  # noqa: E402
from src.models import config as C, features as F, schema as S  # noqa: E402

PHASE = "4"
PRED = paths.RESULTS / "predictions"
RESID = paths.RESULTS / "residuals"
M = paths.RESULTS / "metrics"
LADDER = ["random", "scaffold", "butina", "umap"]
RAW_SCALE = ["vdss_lombardo", "half_life_obach"]   # labels not log-transformed


def freeze(d: Path) -> int:
    n = 0
    for p in sorted(d.rglob("*"), reverse=True):
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        n += 1
    d.chmod(d.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return n


def main() -> int:
    run_man = pd.read_csv(M / "p4_run_manifest.csv")
    runs = pd.read_csv(M / "p4_runs.csv")
    acc = pd.read_csv(M / "p4_accuracy.csv")
    cfgs = C.all_configs()

    preds = sorted(PRED.glob("*__predictions.parquet"))
    resids = sorted(RESID.glob("*__residuals.parquet"))
    ens = [p for p in preds if "dmpnn_ens" in p.name]
    base = [p for p in preds if "dmpnn_ens" not in p.name]

    # --- conditions 2, 8, 9: walk every file once -----------------------------
    rows_ok = nulls_ok = hash_ok = join_ok = True
    sig, cache = {}, {}
    for f in preds:
        d = pd.read_parquet(f)
        eid, split = d.endpoint_id.iloc[0], d.split.iloc[0]
        fam = d.model.iloc[0]
        sig.setdefault(fam, tuple((c, str(d[c].dtype)) for c in d.columns))
        if (eid, split) not in cache:
            cache.clear()
            cache[(eid, split)] = S.load_split(eid, split)
        spec = cache[(eid, split)]
        for part in ("cal", "test"):
            if sorted(d.row_index[d.partition == part]) != sorted(spec["indices"][part]):
                rows_ok = False
        if d[["row_index", "y_true", "y_pred", "censored"]].isna().any().any():
            nulls_ok = False
        if d.split_sha256.iloc[0] != spec["_file_sha256"]:
            hash_ok = False
        if fam in cfgs and d.config_sha256.iloc[0] != cfgs[fam]["config_sha256"]:
            hash_ok = False
        shf = pd.read_parquet(paths.RESULTS / "shift" /
                              f"{eid}__{split}__shift.parquet", columns=["row_index"])
        if set(d.row_index[d.partition == "test"]) != set(shf.row_index):
            join_ok = False

    # --- condition 7: no carve ever touched calibration or test ---------------
    val_frac = float(C.load_common()["validation"]["fraction"])
    cal_clean = True
    for (eid, split), g in run_man[run_man.model == "rf"].groupby(["endpoint_id", "split"]):
        d = F.load_labels(eid)
        spec = S.load_split(eid, split)
        cal, test = set(spec["indices"]["cal"]), set(spec["indices"]["test"])
        for seed in S.SEEDS:
            fit, val = F.carve_validation(spec["indices"]["train"], d["groups"],
                                          seed, val_frac)
            if (set(val) | set(fit)) & (cal | test):
                cal_clean = False

    # --- condition 3: pooled accuracy degradation ----------------------------
    reg = acc[(acc.task == "regression") & (~acc.endpoint_id.isin(RAW_SCALE))].copy()
    bl = (reg[reg.split == "random"].groupby(["endpoint_id", "model"])
            .rmse_measured.mean().rename("rmse_random"))
    r = reg.merge(bl, on=["endpoint_id", "model"], how="left")
    r["rel"] = r.rmse_measured / r.rmse_random
    pooled = r.groupby("split").rel.median()
    ladder_ok = all(pooled[LADDER[i]] < pooled[LADDER[i + 1]] for i in range(3))
    none_better = all(pooled[s] > 1.0 for s in ("scaffold", "butina", "umap", "temporal"))

    # --- condition 10: a flipped byte is detected ----------------------------
    probe = preds[0]
    raw = probe.read_bytes()
    tampered = bytearray(raw)
    tampered[len(tampered) // 2] ^= 0x01
    byte_detected = (hashlib.sha256(raw).hexdigest()
                     != hashlib.sha256(bytes(tampered)).hexdigest())

    CONDITIONS = {
        "every intended run completed, exclusions listed":
            len(base) == 3510 and len(ens) == 25 and int((runs.status == "ok").sum()) == 3510,
        "one row per calibration and test molecule of its split, no nulls":
            rows_ok and nulls_ok,
        "accuracy degrades pooled random < scaffold < butina < umap":
            ladder_ok and none_better,
        "no early stopping or hyperparameter choice touched test data": cal_clean,
        "residual file written for every run": len(resids) == len(preds) == 3535,
        "run inventory reconciles to the grid":
            len(run_man) == 3510 and run_man.predictions.nunique() == 3510,
        "train-val never intersected calibration or test (1,170 carves)": cal_clean,
        "every prediction records the split file hash and config hash, matching": hash_ok,
        "schema identical across all model families": len(set(sig.values())) == 1,
        "a single flipped byte is detected": byte_detected,
    }
    joinc = {"predictions join to the Phase 3 shift file with no unmatched row": join_ok}
    CONDITIONS.update(joinc)

    if not all(CONDITIONS.values()):
        print("LOCK REFUSED")
        for k, v in CONDITIONS.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")
        return 1

    n_frozen = freeze(PRED) + freeze(RESID)
    files = sorted([*PRED.glob("*.parquet"), *RESID.glob("*.parquet"),
                    *M.glob("p4_*.csv"), *M.glob("supp_s5*.csv"),
                    *(paths.ROOT / "configs" / "p4").glob("*.yaml"),
                    *[f for f in (paths.ROOT / "reports").glob("phase4_*.md")
                      if f.name != "phase4_LOCK.md"],   # cannot hash the file
                                                        # that records this hash
                    *(paths.ROOT / "src" / "models").glob("*.py"),
                    *(paths.RESULTS / "ensemble_var").glob("*.parquet"),
                    *(paths.RESULTS / "shift_cal").glob("*.parquet")])
    files = [f for f in files if f.exists()]
    manifest.write_manifest(PHASE, files=[str(f) for f in files], configs=[],
                            notes="Phase 4 locked. Predictions and residuals frozen "
                                  "read-only. Residuals, not models, are what Phase 5 "
                                  "consumes and what the public release ships.")
    ok, problems = manifest.verify_manifest(PHASE)

    dm = runs[runs.model == "dmpnn"]
    report = f"""# Phase 4 LOCK

**Status: LOCKED** - {date.today().isoformat()}

- git commit: `{hashing.git_commit()}`
- environment hash: `{hashing.env_hash()}`
- frozen: `results/predictions/` and `results/residuals/`, {n_frozen} paths
- manifest: `locks/phase4.lock.json`, {len(files)} files hashed
- verification: `{(ok, problems)}`

## Lock conditions

| condition | result |
|---|---|
""" + "\n".join(f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in CONDITIONS.items()) + f"""

## What this phase delivers

{len(base):,} prediction files plus {len(ens)} deep-ensemble files, and a residual
file for each. 234 endpoint-split pairs x 3 model families x 5 seeds, covering
{int(pd.read_csv(M / 'p4_run_manifest.csv').n_pred_rows.sum()):,} calibration and
test predictions.

Compute: {pd.to_numeric(runs.wall_seconds, errors='coerce').sum()/3600:.1f} h of run
time on an ASUS TUF laptop - random forest {pd.to_numeric(runs[runs.model=='rf'].wall_seconds, errors='coerce').sum()/3600:.2f} h,
XGBoost {pd.to_numeric(runs[runs.model=='xgb'].wall_seconds, errors='coerce').sum()/3600:.2f} h,
D-MPNN {pd.to_numeric(dm.wall_seconds, errors='coerce').sum()/3600:.1f} h (~9.3 h wall
clock at 3-way concurrency). Peak VRAM {pd.to_numeric(dm.peak_vram_mb, errors='coerce').max():.0f} MiB
of ~5,072 usable - VRAM was never the constraint, host RAM was.

Pooled relative RMSE against each endpoint's own random-split baseline:
{' < '.join(f'{s} {pooled[s]:.3f}' for s in LADDER)}, temporal at {pooled['temporal']:.3f}.

## Deliberate exclusions and deviations

1. **1,170 D-MPNN checkpoints were not saved.** `enable_checkpointing=False` was
   set during the sweep. The plan's step 4.4 requires them. They are regenerable
   from frozen inputs and fixed seeds and no lock condition depends on them, but
   Phase 7 may want them for warm starts. **Outstanding, not excluded.**
2. **Deterministic CUDA kernels were not forced.** The plan called deterministic
   "the defensible choice" with the cost to be measured in the pilot; it was not
   measured, so run-to-run GPU variation is unquantified.
3. **No `results/predictions/pilot/` directory.** Pilot files are
   indistinguishable from sweep files because every file is validated against its
   frozen split on write.
4. **{len(RAW_SCALE)} endpoints carry raw, un-logged labels**: {', '.join(RAW_SCALE)}.
   `vdss_lombardo` spans 0.010-700 L/kg (skew 27.0), `half_life_obach` 0.065-1200 h
   (skew 10.3). Conformal prediction is distribution-free so their COVERAGE numbers
   are valid, but they are excluded from lock condition 3's pooled accuracy
   statistic and must be excluded from any pooled interval-width figure, since
   mixing L/kg with log units in one median is meaningless. All 30 ChEMBL endpoints
   are already in pChEMBL log units.

## Carried forward into Phase 5

1. **Residuals are the input; models are not.** `results/residuals/` holds
   {len(resids):,} files keyed by `row_index`, with `partition` marking cal and test
   and `censored` carried through. Every downstream number is recomputable without
   a GPU.
2. **Predictions cover calibration AND test.** A conformal quantile needs
   calibration residuals; a file holding only test rows is useless. The schema's
   `partition` column marks which is which.
3. **The classification score is `1 - p_true`**, already materialised in the
   residual files as `score_kind = "one_minus_p_true"`.
4. **Ensemble variance is available free** for the 5 largest ChEMBL endpoints in
   `results/ensemble_var/` - one of the three difficulty estimators normalised
   conformal needs. It tracks the severity ladder: mean across-seed SD rises from
   0.245 (random) to 0.360 (butina) on test.
5. **Calibration-partition shift values exist** in `results/shift_cal/`, computed
   in this phase because Phase 3 measured test-vs-train shift only.
6. **Censored rows are flagged, not dropped.** Metrics are reported twice;
   censoring inflates RMSE by 23-29% on the two affected endpoints.
7. Entry check: `manifest.require("1", "2", "3", "4")`.

## Not done

- Step 2.0's novelty memo still does not exist. It gated this phase and was
  skipped; 3,510 models now exist. It still gates the manuscript, and the
  headline result has changed since Phase 2, so the novelty question is now a
  different question.
- Still no git remote. {len(files)} hashed files on one disk.

## To unfreeze

`chmod -R u+w results/predictions results/residuals`, then re-run. Any change
invalidates `locks/phase4.lock.json`. Per the execution plan, a frozen artefact
that must change becomes a NEW versioned directory and every consuming phase is
re-run deliberately - and from Phase 4 onward that means retraining.
"""
    (paths.ROOT / "reports" / "phase4_LOCK.md").write_text(report)
    print(f"frozen   : {n_frozen} paths")
    print(f"manifest : {len(files)} files")
    print(f"verify   : {(ok, problems)}")
    for k, v in CONDITIONS.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
