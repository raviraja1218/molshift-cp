"""Phase 5.4 (classification arm): marginal and class-conditional conformal.

The 12 classification endpoints give prediction SETS, not intervals. Phase 4
stored y_pred = P(y=1), so both class probabilities are recoverable:
p1 = y_pred, p0 = 1 - y_pred. The nonconformity score for candidate label y is
1 - p_y(x).

  marginal       one quantile from all calibration scores on the TRUE label.
  class_cond     one quantile per class, taken over calibration molecules of
                 that class - Mondrian in the sense Sun et al. 2017 introduced
                 for imbalanced bioactivity data. A test molecule's set admits
                 label y when 1 - p_y(x) <= q_y, so the construction needs no
                 knowledge of the test label.

Efficiency for sets is set size, singleton rate and empty rate. An empty set is
reported, never suppressed: it is the classification analogue of an infinite
interval and lock condition 5 requires it to be visible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal import core as C

MIN_PER_CLASS = 20


def _sets(p1_test, q0: float, q1: float):
    """Which labels each test molecule's set admits."""
    p1 = np.asarray(p1_test, dtype=float)
    in0 = (1.0 - (1.0 - p1)) <= q0      # score for label 0 is 1 - p0 = p1
    in1 = (1.0 - p1) <= q1
    return in0, in1


def run_pair(pred: pd.DataFrame, alpha: float) -> list[dict]:
    d = pred[pred.censored == 0]
    cal, test = d[d.partition == "cal"], d[d.partition == "test"]
    if len(cal) < MIN_PER_CLASS * 2 or len(test) < 20:
        return []
    y_cal = cal.y_true.to_numpy()
    p1_cal = cal.y_pred.to_numpy()
    y_test = test.y_true.to_numpy()
    p1_test = test.y_pred.to_numpy()

    base = {"endpoint_id": d.endpoint_id.iloc[0], "split": d.split.iloc[0],
            "model": d.model.iloc[0], "seed": int(d.seed.iloc[0]),
            "alpha": alpha, "n_cal": len(cal), "n_test": len(test),
            "prevalence_cal": float((y_cal >= 0.5).mean())}
    out = []

    # --- marginal: one quantile over scores on the true label ---------------
    s_cal = np.where(y_cal >= 0.5, 1.0 - p1_cal, p1_cal)
    q = C.threshold(s_cal, alpha)
    in0, in1 = _sets(p1_test, q, q)
    out.append({**base, "variant": "marginal", **_summarise(y_test, in0, in1),
                "q0": q, "q1": q, "n_cal_class0": int((y_cal < 0.5).sum()),
                "n_cal_class1": int((y_cal >= 0.5).sum())})

    # --- class-conditional (Mondrian) --------------------------------------
    m0, m1 = y_cal < 0.5, y_cal >= 0.5
    if m0.sum() >= MIN_PER_CLASS and m1.sum() >= MIN_PER_CLASS:
        q0 = C.threshold(p1_cal[m0], alpha)            # 1 - p0 = p1
        q1 = C.threshold(1.0 - p1_cal[m1], alpha)
        a0, a1 = _sets(p1_test, q0, q1)
        out.append({**base, "variant": "class_cond",
                    **_summarise(y_test, a0, a1), "q0": q0, "q1": q1,
                    "n_cal_class0": int(m0.sum()), "n_cal_class1": int(m1.sum())})
    return out


def _summarise(y_test, in0, in1) -> dict:
    size = in0.astype(int) + in1.astype(int)
    truth_in = np.where(y_test >= 0.5, in1, in0)
    cov0 = float(truth_in[y_test < 0.5].mean()) if (y_test < 0.5).any() else np.nan
    cov1 = float(truth_in[y_test >= 0.5].mean()) if (y_test >= 0.5).any() else np.nan
    return {"coverage": float(truth_in.mean()),
            "coverage_class0": cov0, "coverage_class1": cov1,
            "mean_set_size": float(size.mean()),
            "singleton_rate": float((size == 1).mean()),
            "empty_rate": float((size == 0).mean()),
            "full_rate": float((size == 2).mean())}


def main() -> None:
    rows = []
    files = sorted((paths.RESULTS / "predictions").glob("*__predictions.parquet"))
    for i, f in enumerate(files):
        p = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "task", "partition", "y_true", "y_pred",
                                        "censored"])
        if p.task.iloc[0] != "classification":
            continue
        for a in C.ALPHAS:
            rows.extend(run_pair(p, a))
        if (i + 1) % 800 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(paths.RESULTS / "conformal" / "classification_sets.csv", index=False)
    ORDER = ["random", "scaffold", "butina", "umap"]

    print(f"\ncells: {len(r):,}  runs: {r.groupby(['endpoint_id','split','model','seed']).ngroups}")
    print(f"endpoints: {r.endpoint_id.nunique()}   "
          f"class-conditional available: {int((r.variant=='class_cond').sum())}")
    print(f"empty sets anywhere: {int((r.empty_rate > 0).sum())} cells "
          f"(max rate {r.empty_rate.max():.4f})")

    s = r[r.alpha == 0.10]
    print("\n=== COVERAGE AT NOMINAL 0.90 ===")
    print(s.pivot_table(index="split", columns="variant", values="coverage",
                        aggfunc="mean").reindex(ORDER).round(4).to_string())

    print("\n=== COVERAGE BY CLASS - the point of class-conditional ===")
    for v in ("marginal", "class_cond"):
        sv = s[s.variant == v]
        if not len(sv):
            continue
        print(f"\n  {v}:")
        print(sv.groupby("split")[["coverage_class0", "coverage_class1"]]
                .mean().reindex(ORDER).round(4).to_string())

    print("\n=== EFFICIENCY AT 0.90 (set size, singleton rate, empty rate) ===")
    print(s.groupby("variant")[["mean_set_size", "singleton_rate",
                                "empty_rate", "full_rate"]]
           .mean().round(4).to_string())
    print(f"\nmean class prevalence in calibration: {s.prevalence_cal.mean():.3f}")
    print(f"\nwrote results/conformal/classification_sets.csv")


if __name__ == "__main__":
    main()
