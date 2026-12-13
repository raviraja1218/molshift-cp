"""Phase 4.3c: is interval mis-sizing predicted by test shift, or by the
asymmetry between calibration shift and test shift?

The 4.3 audit measured the cal/test error ratio per regime and found the ladder
broken at umap: highest test shift of the five regimes, nearly benign ratio.
This tests both candidate predictors against the per-pair ratio, n = 234 rather
than n = 5, and within regimes as well as across them, since a correlation
across regimes can be an artefact of regime means alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common import paths

ORDER = ["random", "scaffold", "temporal", "butina", "umap"]


def main() -> None:
    err = pd.read_csv(paths.RESULTS / "metrics" / "p4_error_by_partition.csv")
    piv = err.pivot_table(index=["endpoint_id", "split", "model", "seed", "task"],
                          columns="partition", values="mae").reset_index()
    piv["ratio"] = piv["test"] / piv["cal"]
    pair = (piv.groupby(["endpoint_id", "split", "task"])
               .agg(mae_ratio=("ratio", "median"),
                    mae_cal=("cal", "median"), mae_test=("test", "median"),
                    n_runs=("ratio", "size")).reset_index())

    rows = []
    for r in pair.itertuples():
        t = paths.RESULTS / "shift" / f"{r.endpoint_id}__{r.split}__shift.parquet"
        c = paths.RESULTS / "shift_cal" / f"{r.endpoint_id}__{r.split}__cal_shift.parquet"
        if not (t.exists() and c.exists()):
            continue
        ts = pd.read_parquet(t, columns=["shift_k5", "max_sim_to_train"])
        cs = pd.read_parquet(c, columns=["shift_k5", "max_sim_to_train"])
        rows.append({
            "endpoint_id": r.endpoint_id, "split": r.split, "task": r.task,
            "mae_ratio": r.mae_ratio, "mae_cal": r.mae_cal, "mae_test": r.mae_test,
            "test_shift": float(ts.shift_k5.mean()),
            "cal_shift": float(cs.shift_k5.mean()),
            "shift_gap": float(ts.shift_k5.mean() - cs.shift_k5.mean()),
            "test_near_dup": float((ts.max_sim_to_train > 0.9).mean()),
            "cal_near_dup": float((cs.max_sim_to_train > 0.9).mean()),
        })
    df = pd.DataFrame(rows)
    df["near_dup_gap"] = df.cal_near_dup - df.test_near_dup
    df.to_csv(paths.RESULTS / "metrics" / "p4_shift_gap.csv", index=False)

    reg = df[df.task == "regression"]
    print("=" * 70)
    print(f"PER-PAIR, REGRESSION ONLY  (n = {len(reg)} pairs)")
    print("=" * 70)
    print("\nby regime:")
    g = reg.groupby("split").agg(
        n=("mae_ratio", "size"), cal_shift=("cal_shift", "mean"),
        test_shift=("test_shift", "mean"), gap=("shift_gap", "mean"),
        mae_ratio=("mae_ratio", "median")).reindex(
        [o for o in ORDER if o in reg.split.unique()])
    print(g.round(4).to_string())

    print("\n" + "=" * 70)
    print("WHICH PREDICTS MIS-SIZING?  Spearman against mae_ratio")
    print("=" * 70)
    for name, col in [("test shift alone", "test_shift"),
                      ("cal shift alone", "cal_shift"),
                      ("test - cal shift GAP", "shift_gap"),
                      ("near-duplicate gap", "near_dup_gap")]:
        rho, p = spearmanr(reg[col], reg.mae_ratio)
        print(f"  pooled, all regimes   {name:24} rho {rho:+.3f}  p {p:.2e}")

    print()
    for split in [o for o in ORDER if o in reg.split.unique()]:
        s = reg[reg.split == split]
        if len(s) < 8:
            continue
        rt = spearmanr(s.test_shift, s.mae_ratio).statistic
        rg = spearmanr(s.shift_gap, s.mae_ratio).statistic
        print(f"  within {split:9} (n={len(s):3d})  test_shift rho {rt:+.3f}   "
              f"gap rho {rg:+.3f}")

    print("\n" + "=" * 70)
    print("THE UMAP ANOMALY, STATED NUMERICALLY")
    print("=" * 70)
    for split in [o for o in ORDER if o in reg.split.unique()]:
        s = reg[reg.split == split]
        print(f"  {split:9} cal_shift {s.cal_shift.mean():.4f}  "
              f"test_shift {s.test_shift.mean():.4f}  "
              f"gap {s.shift_gap.mean():+.4f}  ratio {s.mae_ratio.median():.4f}")
    print("\n  If the gap column orders the ratio column better than test_shift")
    print("  does, H2's predictor is the asymmetry, not the distance.")

    print(f"\nwrote results/metrics/p4_shift_gap.csv ({len(df)} pairs)")


if __name__ == "__main__":
    main()
