"""Phase 4.3: integrity audit of the classical sweep.

Every prediction file re-read from disk and re-validated against its frozen
split - not trusting the validation that passed at write time, because a
write-time check cannot catch a file that was truncated, overwritten by another
run, or produced by a different config than its name claims.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.common import paths
from src.models import config as C
from src.models import schema as S

PRED = paths.RESULTS / "predictions"
RESID = paths.RESULTS / "residuals"


def _k5_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if re.fullmatch(r"(shift_)?k_?5", c):
            return c
    raise KeyError(f"no k=5 column among {list(df.columns)}")


def main(models=("rf", "xgb")) -> None:
    man = pd.read_csv(paths.RESULTS / "metrics" / "p4_run_manifest.csv")
    man = man[man.model.isin(models)]
    runs = pd.read_csv(paths.RESULTS / "metrics" / "p4_runs.csv")
    cfgs = C.all_configs()
    checks, rows = [], []

    print("=" * 66)
    print(f"PHASE 4.3 AUDIT - {', '.join(models)}")
    print("=" * 66)

    files = sorted(f for f in PRED.glob("*__predictions.parquet")
                   if any(f"__{m}__" in f.name for m in models))
    checks.append(("prediction files present",
                   len(files), len(man), len(files) == len(man)))
    checks.append(("residual files present",
                   len([p for p in RESID.glob("*__residuals.parquet") if any(f"__{m}__" in p.name for m in models)]), len(man),
                   len([p for p in RESID.glob("*__residuals.parquet") if any(f"__{m}__" in p.name for m in models)]) >= len(files)))

    n_invalid = n_cfg_mismatch = n_resid_mismatch = 0
    seen = set()
    for f in files:
        d = pd.read_parquet(f)
        eid, split = d.endpoint_id.iloc[0], d.split.iloc[0]
        fam, seed = d.model.iloc[0], int(d.seed.iloc[0])
        key = (eid, split, fam, seed)
        if key in seen:
            print(f"  DUPLICATE {key}")
        seen.add(key)

        spec = S.load_split(eid, split)
        probs = S.validate_predictions(d, spec)
        if probs:
            n_invalid += 1
            if n_invalid <= 5:
                print(f"  INVALID {f.name}: {probs[:2]}")
        if d.config_sha256.iloc[0] != cfgs[fam]["config_sha256"]:
            n_cfg_mismatch += 1

        r = pd.read_parquet(RESID / f.name.replace("predictions", "residuals"))
        expect = S.residuals_from_predictions(d)
        if not np.allclose(r.residual.to_numpy(), expect.residual.to_numpy(),
                           equal_nan=True) or len(r) != len(d):
            n_resid_mismatch += 1

        for part in ("cal", "test"):
            s = d[d.partition == part]
            clean = s[s.censored == 0]
            rows.append({
                "endpoint_id": eid, "split": split, "model": fam, "seed": seed,
                "partition": part, "n": len(s), "n_clean": len(clean),
                "mae": float((clean.y_true - clean.y_pred).abs().mean()),
                "task": d.task.iloc[0]})

    checks.append(("every file valid against its split", n_invalid, 0, n_invalid == 0))
    checks.append(("config hash matches the frozen config",
                   n_cfg_mismatch, 0, n_cfg_mismatch == 0))
    checks.append(("residuals reproduce from predictions",
                   n_resid_mismatch, 0, n_resid_mismatch == 0))
    checks.append(("no duplicate (endpoint,split,model,seed)",
                   len(files) - len(seen), 0, len(seen) == len(files)))

    ok = runs[runs.status == "ok"]
    checks.append(("ledger errors", int((runs.status == "error").sum()), 0,
                   int((runs.status == "error").sum()) == 0))
    checks.append(("single-class skips", int((runs.status == "skipped_single_class").sum()),
                   "info", True))

    print(f"\n{'check':<44} {'got':>8} {'want':>8}  ")
    print("-" * 66)
    for name, got, want, passed in checks:
        print(f"{name:<44} {str(got):>8} {str(want):>8}  {'PASS' if passed else 'FAIL'}")

    err = pd.DataFrame(rows)
    err.to_csv(paths.RESULTS / "metrics" / "p4_error_by_partition.csv", index=False)

    print("\n" + "=" * 66)
    print("FIRST SIGNAL: test error relative to calibration error, by regime")
    print("=" * 66)
    reg = err[err.task == "regression"]
    piv = reg.pivot_table(index=["split"], columns="partition", values="mae",
                          aggfunc="median")
    piv["ratio"] = piv["test"] / piv["cal"]
    order = ["random", "scaffold", "temporal", "butina", "umap"]
    print(piv.reindex([o for o in order if o in piv.index]).round(4).to_string())
    print("\n  A conformal interval sized on cal residuals is mis-sized on test")
    print("  by roughly this ratio before any coverage calculation is done.")

    print("\nby family:")
    p2 = reg.pivot_table(index=["split", "model"], columns="partition",
                         values="mae", aggfunc="median")
    p2["ratio"] = p2["test"] / p2["cal"]
    print(p2.reindex([o for o in order if o in
                      p2.index.get_level_values(0)], level=0).round(4).to_string())

    # does the ratio track the Phase 3 shift metric?
    print("\n" + "=" * 66)
    print("DOES IT TRACK THE SHIFT METRIC? (pooled over endpoints, per regime)")
    print("=" * 66)
    shift_rows = []
    for split in order:
        vals = []
        for f in (paths.RESULTS / "shift").glob(f"*__{split}__shift.parquet"):
            sh = pd.read_parquet(f)
            vals.append(float(sh[_k5_column(sh)].mean()))
        if vals and split in piv.index:
            shift_rows.append({"split": split, "mean_shift_k5": np.mean(vals),
                               "mae_ratio": float(piv.loc[split, "ratio"])})
    sdf = pd.DataFrame(shift_rows)
    print(sdf.round(4).to_string(index=False))
    if len(sdf) > 2:
        from scipy.stats import spearmanr
        rho = spearmanr(sdf.mean_shift_k5, sdf.mae_ratio).statistic
        print(f"\n  Spearman(mean shift, MAE ratio) across {len(sdf)} regimes: {rho:+.3f}")
        print("  5 points only - this is a direction check, not the H2 result.")

    print(f"\nwrote results/metrics/p4_error_by_partition.csv ({len(err):,} rows)")
    print(f"\nAUDIT: {'PASS' if all(c[3] for c in checks) else 'FAIL'}")


if __name__ == "__main__":
    main()
