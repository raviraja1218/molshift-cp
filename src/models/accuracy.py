"""Phase 4.3/4.5: point accuracy for every run.

RMSE, MAE, Pearson, Spearman for regression; AUROC, AUPRC for classification.
Computed on the test partition. For the two censored endpoints every metric is
computed twice - all rows and measured rows only - because a prediction of 150
against a true value of "at least 150" is not an error of the size the residual
claims.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common import paths


def _metrics(y, p, task) -> dict:
    out = {}
    if len(y) < 2:
        return out
    if task == "regression":
        e = y - p
        out["rmse"] = float(np.sqrt((e ** 2).mean()))
        out["mae"] = float(np.abs(e).mean())
        out["pearson"] = float(pearsonr(y, p).statistic) if y.std() > 0 else np.nan
        out["spearman"] = float(spearmanr(y, p).statistic) if y.std() > 0 else np.nan
    else:
        if len(np.unique(y)) == 2:
            out["auroc"] = float(roc_auc_score(y, p))
            out["auprc"] = float(average_precision_score(y, p))
        out["brier"] = float(((y - p) ** 2).mean())
    return out


def main() -> None:
    rows = []
    files = sorted((paths.RESULTS / "predictions").glob("*__predictions.parquet"))
    for i, f in enumerate(files):
        d = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "task", "partition", "y_true", "y_pred",
                                        "censored"])
        t = d[d.partition == "test"]
        task = d.task.iloc[0]
        rec = {"endpoint_id": d.endpoint_id.iloc[0], "split": d.split.iloc[0],
               "model": d.model.iloc[0], "seed": int(d.seed.iloc[0]), "task": task,
               "n_test": len(t),
               "n_test_measured": int((t.censored == 0).sum())}
        for k, v in _metrics(t.y_true.to_numpy(), t.y_pred.to_numpy(), task).items():
            rec[f"{k}_all"] = v
        m = t[t.censored == 0]
        for k, v in _metrics(m.y_true.to_numpy(), m.y_pred.to_numpy(), task).items():
            rec[f"{k}_measured"] = v
        rows.append(rec)
        if (i + 1) % 800 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    acc = pd.DataFrame(rows)
    acc.to_csv(paths.RESULTS / "metrics" / "p4_accuracy.csv", index=False)
    print(f"\nwrote p4_accuracy.csv: {len(acc):,} rows "
          f"({acc.task.value_counts().to_dict()})")

    print("\n=== SEED SPREAD: is any family near-deterministic? ===")
    reg = acc[acc.task == "regression"]
    sd = (reg.groupby(["endpoint_id", "split", "model"]).rmse_all
             .std().reset_index(name="sd_across_seeds"))
    mean_rmse = (reg.groupby(["endpoint_id", "split", "model"]).rmse_all
                    .mean().reset_index(name="mean_rmse"))
    s = sd.merge(mean_rmse, on=["endpoint_id", "split", "model"])
    s["cv"] = s.sd_across_seeds / s.mean_rmse
    print(s.groupby("model").agg(
        median_sd=("sd_across_seeds", "median"),
        median_cv=("cv", "median"),
        frac_sd_under_0p001=("sd_across_seeds", lambda x: (x < 0.001).mean())
    ).round(5).to_string())
    print("\n  A family with near-zero spread gives a spuriously tight bootstrap")
    print("  interval that Phase 5/8 would read as model stability.")
    s.to_csv(paths.RESULTS / "metrics" / "p4_seed_spread.csv", index=False)

    print("\n=== CENSORED ENDPOINTS, REPORTED TWICE ===")
    cen = acc[acc.n_test != acc.n_test_measured]
    if len(cen):
        c = cen.groupby("endpoint_id").agg(
            runs=("seed", "size"),
            frac_measured=("n_test_measured", "sum"),
            n_test=("n_test", "sum"),
            rmse_all=("rmse_all", "mean"),
            rmse_measured=("rmse_measured", "mean")).round(4)
        c["pct_censored"] = (1 - c.frac_measured / c.n_test).round(4)
        print(c[["runs", "pct_censored", "rmse_all", "rmse_measured"]].to_string())
    else:
        print("  none")

    runs = pd.read_csv(paths.RESULTS / "metrics" / "p4_runs.csv")
    fails = runs[runs.status != "ok"]
    fails.to_csv(paths.RESULTS / "metrics" / "p4_failures.csv", index=False)
    print(f"\nwrote p4_failures.csv: {len(fails)} failed runs")


if __name__ == "__main__":
    main()
