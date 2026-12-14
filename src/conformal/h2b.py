"""Phase 6.3b: shift versus local label variance as predictors of miscoverage.

Srivastava & Kassetty 2026 found that controlling for local label variance
removes the novelty association almost entirely (partial rho 0.067 and 0.047)
while controlling for novelty leaves the variance association intact (0.254 and
0.497). Their abstention score is interval width; the quantity here is actual
miscoverage, which is the thing width is a proxy for.

Partial Spearman is computed by rank-transforming all three variables and
residualising each predictor on the other, which is the standard construction
and the one their numbers come from.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.common import paths
from src.conformal import core as C

ORDER = ["random", "scaffold", "temporal", "butina", "umap"]


def partial_spearman(x, y, z) -> float:
    """Spearman between x and y, controlling for z."""
    rx, ry, rz = (rankdata(v).astype(float) for v in (x, y, z))
    def resid(a, b):
        b1 = np.c_[np.ones(len(b)), b]
        return a - b1 @ np.linalg.lstsq(b1, a, rcond=None)[0]
    ex, ey = resid(rx, rz), resid(ry, rz)
    sx, sy = ex.std(), ey.std()
    return float(np.mean(ex * ey) / (sx * sy)) if sx > 0 and sy > 0 else np.nan


def main() -> None:
    parts, cache = [], {}
    files = [f for f in sorted((paths.RESULTS / "predictions")
                               .glob("*__predictions.parquet"))
             if "dmpnn_ens" not in f.name]

    for i, f in enumerate(files):
        p = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "task", "partition", "row_index",
                                        "y_true", "y_pred", "censored"])
        if p.task.iloc[0] != "regression":
            continue
        eid, split = p.endpoint_id.iloc[0], p.split.iloc[0]
        lvf = paths.RESULTS / "label_variance" / f"{eid}__{split}__lv.parquet"
        if not lvf.exists():
            continue
        key = (eid, split)
        if key not in cache:
            cache.clear()
            sh = pd.read_parquet(
                paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
                columns=["row_index", "shift_k5"])
            lv = pd.read_parquet(lvf, columns=["row_index", "local_label_var",
                                               "mean_sim_knn"])
            cache[key] = sh.merge(lv, on="row_index", how="inner")
        d = p[p.censored == 0]
        cal, test = d[d.partition == "cal"], d[d.partition == "test"]
        if len(cal) < 40 or len(test) < 40:
            continue
        q = C.threshold(np.abs(cal.y_true.to_numpy() - cal.y_pred.to_numpy()), 0.10)
        t = test.merge(cache[key], on="row_index", how="inner")
        if len(t) < 40:
            continue
        parts.append(pd.DataFrame({
            "endpoint_id": eid, "split": split, "model": t.model.iloc[0],
            "seed": int(t.seed.iloc[0]),
            "miscovered": (np.abs(t.y_true.to_numpy() - t.y_pred.to_numpy())
                           > q).astype(np.int8),
            "shift_k5": t.shift_k5.to_numpy(),
            "local_label_var": t.local_label_var.to_numpy(),
        }))
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    m = pd.concat(parts, ignore_index=True)
    m.to_parquet(paths.RESULTS / "metrics" / "p6_shift_vs_labelvar.parquet",
                 index=False)
    print(f"\nmolecules: {len(m):,}  pairs: "
          f"{m.groupby(['endpoint_id','split']).ngroups}\n")

    print("=" * 76)
    print("PER-PAIR CORRELATIONS WITH MISCOVERAGE (median over pairs)")
    print("=" * 76)
    rows = []
    for key, g in m.groupby(["endpoint_id", "split", "model", "seed"]):
        if g.miscovered.nunique() < 2 or len(g) < 40:
            continue
        rows.append({
            "endpoint_id": key[0], "split": key[1], "model": key[2],
            "rho_shift": spearmanr(g.shift_k5, g.miscovered).statistic,
            "rho_labelvar": spearmanr(g.local_label_var, g.miscovered).statistic,
            "partial_shift_given_lv": partial_spearman(
                g.shift_k5, g.miscovered, g.local_label_var),
            "partial_lv_given_shift": partial_spearman(
                g.local_label_var, g.miscovered, g.shift_k5),
            "rho_shift_lv": spearmanr(g.shift_k5, g.local_label_var).statistic,
        })
    c = pd.DataFrame(rows)
    c.to_csv(paths.RESULTS / "metrics" / "h2b_shift_vs_labelvar.csv", index=False)

    cols = ["rho_shift", "rho_labelvar", "partial_shift_given_lv",
            "partial_lv_given_shift", "rho_shift_lv"]
    print(c[cols].describe().loc[["count", "mean", "50%"]].round(4).to_string())
    print("\n  Srivastava & Kassetty 2026, on interval width rather than")
    print("  miscoverage: novelty 0.184 / 0.158, label variance 0.309 / 0.528;")
    print("  partial novelty|variance 0.067 / 0.047, variance|novelty 0.254 / 0.497")

    print("\n=== by regime (median) ===")
    print(c.groupby("split")[cols].median().reindex(
        [s for s in ORDER if s in c.split.unique()]).round(4).to_string())

    print("\n=== which predictor survives controlling for the other? ===")
    print(f"  shift alone        {c.rho_shift.median():+.4f}  ->  "
          f"controlling for label variance {c.partial_shift_given_lv.median():+.4f}")
    print(f"  label var alone    {c.rho_labelvar.median():+.4f}  ->  "
          f"controlling for shift          {c.partial_lv_given_shift.median():+.4f}")
    print(f"  the two predictors correlate with each other at "
          f"{c.rho_shift_lv.median():+.4f}")

    print("\n=== POOLED: coverage by decile of each predictor ===")
    for col in ("shift_k5", "local_label_var"):
        m[f"dec_{col}"] = (m.groupby(["endpoint_id", "split", "model", "seed"])[col]
                            .transform(lambda s: pd.qcut(s.rank(method="first"), 10,
                                                         labels=False)))
    piv = pd.DataFrame({
        "by_shift": 1 - m.groupby("dec_shift_k5").miscovered.mean(),
        "by_label_var": 1 - m.groupby("dec_local_label_var").miscovered.mean(),
    })
    print(piv.round(4).to_string())
    print(f"\n  spread by shift      {piv.by_shift.iloc[0]-piv.by_shift.iloc[-1]:+.4f}")
    print(f"  spread by label var  "
          f"{piv.by_label_var.iloc[0]-piv.by_label_var.iloc[-1]:+.4f}")


if __name__ == "__main__":
    main()
