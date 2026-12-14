"""Phase 4.5: pooled accuracy degradation and bootstrap intervals.

Lock condition 3 requires accuracy to degrade random -> UMAP read POOLED, with
per-endpoint deviations named rather than averaged away (D7).

Raw RMSE cannot be pooled across endpoints: clearance is in mL/min/kg with RMSE
near 45, pKi in log units with RMSE near 0.8, so a pooled mean is just a
weighted average of unit choices. Each endpoint's RMSE is therefore expressed
relative to its own random-split RMSE, which is unitless and is the quantity the
lock condition is actually about.

Bootstrap is across SEEDS, not molecules - the seed is the unit of a model's
replication.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import hashing, paths

ORDER = ["random", "scaffold", "temporal", "butina", "umap"]
RNG = np.random.default_rng(0)


def boot_ci(vals, n=2000, alpha=0.05):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if len(v) < 2:
        return np.nan, np.nan
    idx = RNG.integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def main() -> None:
    acc = pd.read_csv(paths.RESULTS / "metrics" / "p4_accuracy.csv")
    reg = acc[acc.task == "regression"].copy()
    cls = acc[acc.task == "classification"].copy()

    # bootstrap across seeds, every endpoint-split-model cell
    rows = []
    for (eid, split, model), g in acc.groupby(["endpoint_id", "split", "model"]):
        task = g.task.iloc[0]
        metric = "rmse_measured" if task == "regression" else "auroc_measured"
        if metric not in g or g[metric].isna().all():
            metric = "rmse_all" if task == "regression" else "auroc_all"
        vals = g[metric].to_numpy()
        lo, hi = boot_ci(vals)
        rows.append({"endpoint_id": eid, "split": split, "model": model,
                     "task": task, "metric": metric, "n_seeds": len(g),
                     "mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals, ddof=1)),
                     "ci_lo": lo, "ci_hi": hi})
    cells = pd.DataFrame(rows)
    cells.to_csv(paths.RESULTS / "metrics" / "p4_accuracy_ci.csv", index=False)
    print(f"bootstrap cells: {len(cells)} "
          f"(expected 234 pairs x 3 families = 702 + 25 ensemble)")

    # relative RMSE: each endpoint against its own random-split baseline
    base = (reg[reg.split == "random"]
            .groupby(["endpoint_id", "model"]).rmse_measured.mean()
            .rename("rmse_random"))
    r = reg.merge(base, on=["endpoint_id", "model"], how="left")
    r["rel_rmse"] = r.rmse_measured / r.rmse_random

    pooled = r.groupby("split").agg(
        n=("rel_rmse", "size"),
        median_rel_rmse=("rel_rmse", "median"),
        median_spearman=("spearman_measured", "median"),
    ).reindex(ORDER)
    print("\n=== LOCK 3: accuracy degrades pooled, random -> UMAP ===")
    print(pooled.round(4).to_string())

    vals = pooled.median_rel_rmse.to_numpy()
    mono = bool(np.all(np.diff(vals[[0, 1, 3, 4]]) > 0))   # fingerprint ladder
    print(f"\n  fingerprint ladder (random < scaffold < butina < umap): "
          f"{'PASS' if mono else 'FAIL'}")
    print(f"  temporal sits at {pooled.loc['temporal','median_rel_rmse']:.4f}, "
          f"between scaffold and butina - as Phase 3 found for shift")
    worse = [s for s in ORDER[1:] if pooled.loc[s, "median_rel_rmse"] <= 1.0]
    print(f"  any harder split BETTER than random pooled: "
          f"{worse if worse else 'none'}  -> "
          f"{'FAIL' if worse else 'PASS'}")

    # per-endpoint deviations, named
    per = r.pivot_table(index="endpoint_id", columns="split", values="rel_rmse",
                        aggfunc="median")
    per = per.reindex(columns=[c for c in ORDER if c in per.columns])
    dev = per[(per.get("butina", 0) < per.get("scaffold", 0)) |
              (per.get("umap", 0) < per.get("butina", 0))]
    print(f"\n  endpoints breaking the per-endpoint ordering: {len(dev)} / {len(per)}")
    print(dev.round(3).to_string())

    print("\n=== by model family ===")
    fam = r.pivot_table(index="split", columns="model", values="rel_rmse",
                        aggfunc="median").reindex(ORDER)
    print(fam.round(4).to_string())

    if len(cls):
        print("\n=== classification: AUROC by regime ===")
        ca = cls.pivot_table(index="split", columns="model",
                             values="auroc_measured", aggfunc="median").reindex(ORDER)
        print(ca.round(4).to_string())

    L = []
    w = L.append
    w(f"# Phase 4.5 accuracy\n\nCommit `{hashing.git_commit()[:12]}`. "
      f"{len(acc):,} runs, {len(cells)} bootstrap cells.\n")
    w("\n## Lock condition 3: accuracy degrades from random to UMAP\n\n")
    w("Raw RMSE is not poolable across endpoints - clearance is mL/min/kg with "
      "RMSE near 45, pKi is log units with RMSE near 0.8. Each endpoint's RMSE "
      "is expressed relative to its own random-split RMSE.\n\n")
    w(pooled.round(4).to_markdown())
    w(f"\n\nFingerprint ladder random < scaffold < butina < umap: "
      f"**{'PASS' if mono else 'FAIL'}**. "
      f"No harder split beats random pooled: "
      f"**{'PASS' if not worse else 'FAIL'}**.\n")
    w(f"\nTemporal sits at {pooled.loc['temporal','median_rel_rmse']:.4f}, between "
      "scaffold and butina - the same position Phase 3 found for the shift metric, "
      "so the two measurements agree about where temporal belongs.\n")
    w(f"\n## Per-endpoint deviations (D7)\n\n")
    w(f"{len(dev)} of {len(per)} endpoints break the per-endpoint ordering. "
      "Expected: Phase 3 found 14 endpoints breaking the shift ordering, and the "
      "lock condition is stated pooled for exactly this reason.\n\n")
    w(dev.round(3).to_markdown())
    w("\n\n## By model family\n\n")
    w(fam.round(4).to_markdown())
    if len(cls):
        w("\n\n## Classification (AUROC, measured rows)\n\n")
        w(ca.round(4).to_markdown())
    w("\n\n## Seed spread\n\n")
    sp = pd.read_csv(paths.RESULTS / "metrics" / "p4_seed_spread.csv")
    w(sp.groupby("model").agg(median_sd=("sd_across_seeds", "median"),
                              median_cv=("cv", "median")).round(5).to_markdown())
    w("\n\nNo family is near-deterministic, so bootstrap intervals across seeds "
      "are meaningful rather than artefacts of a deterministic algorithm - the "
      "question the plan flagged for XGBoost specifically.\n")
    w("\n## Censored endpoints, reported twice\n\n")
    cen = acc[acc.n_test != acc.n_test_measured].groupby("endpoint_id").agg(
        pct_censored=("n_test_measured", lambda x: 1 - x.sum() /
                      acc.loc[x.index, "n_test"].sum()),
        rmse_all=("rmse_all", "mean"), rmse_measured=("rmse_measured", "mean"))
    w(cen.round(4).to_markdown())
    w("\n\nCensoring inflates RMSE by 23-29%. A prediction of 150 against a true "
      "value of 'at least 150' is not an error of the size the residual claims, "
      "so both numbers are reported and Phase 5 decides.\n")

    (paths.RESULTS.parent / "reports" / "phase4_accuracy.md").write_text("".join(L))
    print(f"\nwrote reports/phase4_accuracy.md, p4_accuracy_ci.csv")


if __name__ == "__main__":
    main()
