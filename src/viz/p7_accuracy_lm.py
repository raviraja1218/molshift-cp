"""Derive language-model classification accuracy from frozen predictions.

Phase 7 ran chemberta and molformer on all 234 endpoint-split pairs, but only
the regression results were ever aggregated (into h4_scale_vs_calibration.csv).
The classification predictions have been sitting in results/predictions/ since
Phase 7 with no metric computed from them, which is why Table 2's language-model
classification cells were empty.

This derives AUROC/AUPRC/Brier from those frozen parquets using y_pred, the
same column Phase 4 used for the classical models. It computes nothing new -
no model runs - and writes a metrics file like any other.
"""
from __future__ import annotations

import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from src.common import paths

LM = ("chemberta", "molformer")


def main() -> None:
    rows, skipped = [], 0
    for f in sorted(glob.glob(str(paths.RESULTS / "predictions" / "*.parquet"))):
        name = f.rsplit("/", 1)[-1]
        if not any(f"__{m}__" in name for m in LM):
            continue
        d = pd.read_parquet(f)
        if d.task.iloc[0] != "classification":
            continue
        t = d[d.partition == "test"]
        y = t.y_true.to_numpy()
        # y_pred is P(class 1). p_true is P(assigned to the TRUE class) and is
        # the input to the conformal layer (score = 1 - p_true); ranking by it
        # against y_true is near-meaningless. Verified: y_pred reproduces
        # p4_accuracy.csv exactly (ames/random/rf/seed0 -> 0.8830).
        p = t.y_pred.to_numpy()
        ok = np.isfinite(p) & np.isfinite(y)
        if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
            skipped += 1
            continue
        y, p = y[ok].astype(int), p[ok].astype(float)
        rows.append({
            "endpoint_id": d.endpoint_id.iloc[0], "split": d["split"].iloc[0],
            "model": d.model.iloc[0], "seed": int(d.seed.iloc[0]),
            "task": "classification", "n_test": int(ok.sum()),
            "auroc_measured": float(roc_auc_score(y, p)),
            "auprc_measured": float(average_precision_score(y, p)),
            "brier_measured": float(brier_score_loss(y, p)),
        })

    t = pd.DataFrame(rows).sort_values(["model", "endpoint_id", "split", "seed"])
    out = paths.RESULTS / "metrics" / "p7_accuracy_lm.csv"
    t.to_csv(out, index=False)
    print(f"{len(t)} runs | {t.endpoint_id.nunique()} endpoints | "
          f"models {sorted(t.model.unique())} | skipped {skipped}")
    print(t.groupby(["model", "split"])["auroc_measured"].mean().to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
