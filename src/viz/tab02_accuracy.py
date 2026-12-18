"""Table 2 - point accuracy by model family and split regime, with CIs.

Regression rows are RMSE relative to the same endpoint's random-split value
(absolute RMSE cannot be pooled across endpoints on different label scales).
Classification rows are AUROC. Bootstrap resamples endpoints.
Language-model rows come from h4_scale_vs_calibration.csv, matched to seeds 0-2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.common import paths

N_BOOT, RNG = 2000, np.random.default_rng(0)
ORDER = ["random", "scaffold", "butina", "umap", "temporal"]
NICE = {"random": "Random", "scaffold": "Scaffold", "butina": "Butina",
        "umap": "UMAP", "temporal": "Temporal"}
MNAME = {"rf": "Random forest", "xgb": "XGBoost", "dmpnn": "D-MPNN",
         "chemberta": "ChemBERTa-2", "molformer": "MoLFormer-XL"}


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if v.size < 3:
        return np.nan, np.nan, np.nan
    dr = np.array([RNG.choice(v, v.size, True).mean() for _ in range(N_BOOT)])
    return float(v.mean()), *np.percentile(dr, [2.5, 97.5])


def main() -> None:
    M = paths.RESULTS / "metrics"
    d = pd.read_csv(M / "p4_accuracy.csv")
    g = (d.groupby(["endpoint_id", "split", "model", "task"], as_index=False)
           .agg(rmse=("rmse_measured", "mean"), auroc=("auroc_measured", "mean")))

    lm = pd.read_csv(M / "h4_scale_vs_calibration.csv")
    lm = lm[(lm.seed.isin([0, 1, 2])) & (lm.family == "language model")]
    lm = (lm.groupby(["endpoint_id", "split", "model"], as_index=False)["rmse"].mean())
    lm["task"] = "regression"

    # language-model classification, derived in p7_accuracy_lm.py from the
    # frozen Phase 7 predictions (never aggregated during Phase 7 itself)
    f_clf = M / "p7_accuracy_lm.csv"
    parts = [g, lm]
    if f_clf.exists():
        c = pd.read_csv(f_clf)
        c = (c.groupby(["endpoint_id", "split", "model"], as_index=False)
               .agg(auroc=("auroc_measured", "mean")))
        c["task"] = "classification"
        parts.append(c)
    else:
        print("WARNING: p7_accuracy_lm.csv absent - LM classification cells empty")
    g = pd.concat(parts, ignore_index=True)

    reg = g[g.task == "regression"].copy()
    base = (reg[reg["split"] == "random"]
            .groupby(["endpoint_id", "model"], as_index=False)["rmse"].mean()
            .rename(columns={"rmse": "rmse_random"}))
    reg = reg.merge(base, on=["endpoint_id", "model"], how="left")
    reg["ratio"] = reg["rmse"] / reg["rmse_random"]
    clf = g[g.task == "classification"]

    rows = []
    for m in MNAME:
        for sp in ORDER:
            r = reg[(reg.model == m) & (reg["split"] == sp)]
            c = clf[(clf.model == m) & (clf["split"] == sp)]
            if r.empty and c.empty:
                continue
            rr = ci(r.groupby("endpoint_id")["ratio"].mean()) if not r.empty else (np.nan,)*3
            ra = ci(r.groupby("endpoint_id")["rmse"].mean()) if not r.empty else (np.nan,)*3
            ca = ci(c.groupby("endpoint_id")["auroc"].mean()) if not c.empty else (np.nan,)*3
            rows.append({
                "model": MNAME[m], "split": NICE[sp],
                "n_endpoints_reg": r.endpoint_id.nunique(),
                "rmse_ratio": rr[0],
                "rmse_ratio_lo": rr[1], "rmse_ratio_hi": rr[2],
                "n_endpoints_clf": c.endpoint_id.nunique(),
                "auroc": ca[0], "auroc_lo": ca[1], "auroc_hi": ca[2]})
    t = pd.DataFrame(rows)

    out = paths.RESULTS / "tables"; out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "table2__accuracy.csv", index=False)

    def fmt(r):
        rr = (f"{r.rmse_ratio:.3f} [{r.rmse_ratio_lo:.3f}, {r.rmse_ratio_hi:.3f}]"
              if np.isfinite(r.rmse_ratio) else "--")
        au = (f"{r.auroc:.3f} [{r.auroc_lo:.3f}, {r.auroc_hi:.3f}]"
              if np.isfinite(r.auroc) else "--")
        return f"{r.model} & {r['split']} & {rr} & {au} \\\\"

    tex = ["\\begin{tabular}{llrr}", "\\toprule",
           "Model & Split & RMSE / random-split & AUROC \\\\", "\\midrule"]
    last = None
    for _, r in t.iterrows():
        if last is not None and r.model != last:
            tex.append("\\midrule")
        tex.append(fmt(r)); last = r.model
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "table2__accuracy.tex").write_text("\n".join(tex) + "\n")

    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {out/'table2__accuracy.csv'} and .tex")


if __name__ == "__main__":
    main()
