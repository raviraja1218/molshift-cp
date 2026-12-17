"""Phase 7.5: the H4 verdict, with confidence intervals.

Paired by endpoint and split: the same molecules, the same splits, the same
calibration set - only the model differs. Bootstrapped over ENDPOINTS, the unit
of independence, as H1 and H3 were.

H4 asks whether a pre-trained chemical language model is better CALIBRATED out
of distribution than a fingerprint baseline. Accuracy is reported beside it and
never folded in, because the plan's stated most-interesting outcome is a
dissociation between the two.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths

SRC = paths.RESULTS / "metrics" / "h4_scale_vs_calibration.csv"
OUT = paths.RESULTS / "metrics" / "h4_verdict.csv"
LM = ("chemberta", "molformer")
CLASSICAL = ("rf", "xgb", "dmpnn")
ORDER = ["random", "scaffold", "temporal", "butina", "umap"]
RNG = np.random.default_rng(0)
N_BOOT = 2000


def boot_ci(values, clusters, n_boot=N_BOOT, alpha=0.05):
    v, c = np.asarray(values, float), np.asarray(clusters)
    keep = np.isfinite(v)
    v, c = v[keep], c[keep]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    uniq = np.unique(c)
    idx = {u: np.where(c == u)[0] for u in uniq}
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        means[b] = np.mean(np.concatenate([v[idx[u]] for u in pick]))
    return float(np.mean(v)), float(np.quantile(means, alpha / 2)), float(
        np.quantile(means, 1 - alpha / 2))


def main() -> None:
    t = pd.read_csv(SRC)
    have = {m: set(g.endpoint_id) for m, g in t.groupby("model")}
    shared = set.intersection(*have.values())
    t = t[t.endpoint_id.isin(shared) & t.seed.isin([0, 1, 2])]
    print(f"paired over {len(shared)} endpoints, seeds 0-2, {len(t):,} cells\n")

    # average over seeds within each endpoint-split-model, then pair
    cell = (t.groupby(["endpoint_id", "split", "model"])
             [["rmse", "coverage_0.10", "width_0.10", "ence"]].mean().reset_index())
    base = (cell[cell.model.isin(CLASSICAL)]
            .groupby(["endpoint_id", "split"])
            [["rmse", "coverage_0.10", "width_0.10", "ence"]].mean()
            .reset_index())

    rows = []
    for lm in LM:
        a = cell[cell.model == lm]
        j = a.merge(base, on=["endpoint_id", "split"], suffixes=("_lm", "_base"))
        for split in ORDER + ["ALL"]:
            s = j if split == "ALL" else j[j.split == split]
            if not len(s):
                continue
            for metric, label in (("coverage_0.10", "coverage"), ("rmse", "rmse"),
                                  ("width_0.10", "width"), ("ence", "ence")):
                d = s[f"{metric}_lm"] - s[f"{metric}_base"]
                mean, lo, hi = boot_ci(d, s.endpoint_id)
                rows.append({"model": lm, "split": split, "metric": label,
                             "delta": mean, "ci_lo": lo, "ci_hi": hi,
                             "excludes_zero": bool(lo > 0 or hi < 0),
                             "n_endpoints": s.endpoint_id.nunique()})
    r = pd.DataFrame(rows)
    r.to_csv(OUT, index=False)

    print("=== LANGUAGE MODEL minus CLASSICAL MEAN, 95% CI over endpoints ===")
    print("    coverage: positive = the LM covers more. The question H4 asks.\n")
    for metric in ("coverage", "rmse", "width", "ence"):
        print(f"--- {metric} ---")
        for lm in LM:
            s = r[(r.model == lm) & (r.metric == metric)].set_index("split").reindex(ORDER + ["ALL"])
            line = "  ".join(f"{sp[:4]:>4s} {v.delta:+.4f}" for sp, v in s.iterrows()
                             if v.delta == v.delta)
            print(f"  {lm:10s} {line}")
        for lm in LM:
            a = r[(r.model == lm) & (r.metric == metric) & (r.split == "ALL")].iloc[0]
            print(f"    {lm:10s} pooled {a.delta:+.4f} [{a.ci_lo:+.4f}, {a.ci_hi:+.4f}]"
                  f"  {'DISTINGUISHABLE' if a.excludes_zero else 'indistinguishable from zero'}")
        print()

    print("=== THE SPREAD ACROSS ALL FIVE FAMILIES, coverage at 0.90 ===")
    w = cell.pivot_table(index=["endpoint_id", "split"], columns="model",
                         values="coverage_0.10")
    sp = (w.max(axis=1) - w.min(axis=1)).groupby(level="split").mean().reindex(ORDER)
    print(sp.round(4).rename("mean within-cell spread").to_string())
    byreg = cell.groupby(["split", "model"])["coverage_0.10"].mean()
    span = byreg.groupby(level="split").agg(lambda x: x.max() - x.min())
    print("\n  across-family span of the regime mean:")
    print(span.reindex(ORDER).round(4).to_string())
    print(f"  worst any regime: {span.max():.4f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
