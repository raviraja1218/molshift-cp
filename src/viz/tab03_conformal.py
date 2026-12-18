"""Table 3 - conformal validity and efficiency by model, split and variant.

Coverage is poolable across endpoints; interval WIDTH is not - endpoints sit
on different label scales and two are on raw scales (the raw_scale flag).
Width is therefore reported relative to the vanilla variant on the same
(endpoint, split, model, seed) cell, which is scale-free.

Reported at the headline nominal level only; all three levels go to the
supplementary table.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from src.common import paths

ALPHA, N_BOOT, RNG = 0.10, 2000, np.random.default_rng(0)
ORDER = ["random", "scaffold", "butina", "umap", "temporal"]
NICE = {"random": "Random", "scaffold": "Scaffold", "butina": "Butina",
        "umap": "UMAP", "temporal": "Temporal"}
MNAME = {"rf": "Random forest", "xgb": "XGBoost", "dmpnn": "D-MPNN"}


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if v.size < 3:
        return np.nan, np.nan, np.nan
    dr = np.array([RNG.choice(v, v.size, True).mean() for _ in range(N_BOOT)])
    return float(v.mean()), *np.percentile(dr, [2.5, 97.5])



def weighted_rows(alpha: float) -> list[dict]:
    """Covariate-shift-weighted conformal, from results/weighted/.

    These live outside results/conformal/ because that directory was already
    frozen read-only when Phase 6.4 produced them (decision D24). Omitting
    them would leave the one variant that abstains out of the validity table.

    q_weighted is the interval half-width; an infinite q is an abstention.
    covered_w counts an infinite interval as covering, so coverage and
    cov_finite are both reported.
    """
    recs = []
    for f in sorted(glob.glob(str(paths.RESULTS / "weighted" / "*__weighted.parquet"))):
        eid, sp, _ = Path(f).name.rsplit("__", 2)
        d = pd.read_parquet(f)
        d = d[np.isclose(d.alpha, alpha)]
        if d.empty:
            continue
        for (m, seed), g in d.groupby(["model", "seed"]):
            fin = np.isfinite(g.q_weighted)
            recs.append({
                "endpoint_id": eid, "split": sp, "model": m, "seed": int(seed),
                "coverage": float(g.covered_w.mean()),
                "cov_finite": float(g.covered_w[fin].mean()) if fin.any() else np.nan,
                "width_ratio": float((g.q_weighted[fin] / g.q_vanilla[fin]).mean())
                               if fin.any() else np.nan,
                "n_infinite": int((~fin).sum()),
            })
    return recs


def main() -> None:
    C = paths.RESULTS / "conformal"
    cov = pd.read_csv(C / "coverage.csv")
    eff = pd.read_csv(C / "efficiency.csv")
    cov = cov[np.isclose(cov.alpha, ALPHA)]
    eff = eff[np.isclose(eff.alpha, ALPHA)]
    print(f"variants: {sorted(cov.variant.unique())}")
    print(f"raw_scale endpoints: "
          f"{sorted(eff[eff.raw_scale].endpoint_id.unique())}")

    key = ["endpoint_id", "split", "model", "seed"]
    base = (eff[eff.variant == "vanilla"][key + ["mean_width"]]
            .rename(columns={"mean_width": "width_vanilla"}))
    eff = eff.merge(base, on=key, how="left")
    eff["width_ratio"] = eff["mean_width"] / eff["width_vanilla"]

    rows = []
    for v in sorted(cov.variant.unique()):
        for m in MNAME:
            for sp in ORDER:
                c = cov[(cov.variant == v) & (cov.model == m) & (cov["split"] == sp)]
                e = eff[(eff.variant == v) & (eff.model == m) & (eff["split"] == sp)]
                if c.empty:
                    continue
                cm, clo, chi = ci(c.groupby("endpoint_id")["coverage"].mean())
                wm, wlo, whi = ci(e.groupby("endpoint_id")["width_ratio"].mean())
                rows.append({
                    "variant": v, "model": MNAME[m], "split": NICE[sp],
                    "n_endpoints": c.endpoint_id.nunique(),
                    "coverage": cm, "cov_lo": clo, "cov_hi": chi,
                    "width_ratio": wm, "width_lo": wlo, "width_hi": whi,
                    "n_infinite": int(e.n_infinite_width.sum())})
    # weighted conformal, sourced from results/weighted/ (see D24)
    w = pd.DataFrame(weighted_rows(ALPHA))
    if not w.empty:
        for m in MNAME:
            for sp in ORDER:
                c = w[(w.model == m) & (w["split"] == sp)]
                if c.empty:
                    continue
                cm, clo, chi = ci(c.groupby("endpoint_id")["coverage"].mean())
                wm, wlo, whi = ci(c.groupby("endpoint_id")["width_ratio"].mean())
                rows.append({
                    "variant": "weighted", "model": MNAME[m], "split": NICE[sp],
                    "n_endpoints": c.endpoint_id.nunique(),
                    "coverage": cm, "cov_lo": clo, "cov_hi": chi,
                    "width_ratio": wm, "width_lo": wlo, "width_hi": whi,
                    "n_infinite": int(c.n_infinite.sum())})
        print(f"weighted: {len(w)} runs, {int(w.n_infinite.sum()):,} infinite intervals")
    else:
        print("WARNING: no weighted parquets found")

    t = pd.DataFrame(rows).sort_values(["variant", "model", "split"])

    out = paths.RESULTS / "tables"; out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "table3__conformal.csv", index=False)

    tex = ["\\begin{tabular}{lllrr}", "\\toprule",
           "Variant & Model & Split & Coverage & Width / vanilla \\\\",
           "\\midrule"]
    last = None
    for _, r in t.iterrows():
        if last is not None and r.variant != last:
            tex.append("\\midrule")
        tex.append(
            f"{r.variant.replace('_', chr(92)+'_')} & {r.model} & {r['split']} & "
            f"{r.coverage:.4f} [{r.cov_lo:.4f}, {r.cov_hi:.4f}] & "
            f"{r.width_ratio:.3f} \\\\")
        last = r.variant
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "table3__conformal.tex").write_text("\n".join(tex) + "\n")

    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n{len(t)} rows | wrote {out/'table3__conformal.csv'} and .tex")


if __name__ == "__main__":
    main()
