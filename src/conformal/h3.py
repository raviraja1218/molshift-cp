"""Phase 6.5: H3 - do the repair variants recover coverage, and at what cost?

One table over every regression variant: marginal coverage, conditional
coverage spread across within-split shift deciles, interval-width inflation
against vanilla split conformal, and the fraction of test molecules left with
no finite interval at all.

That last column is the one the plan's lock condition on cost does not name but
needs. A variant can buy coverage by refusing to predict: Phase 6.4 found umap
weighted coverage reads +0.0161 over vanilla while 19% of test molecules
receive an infinite interval, and among the molecules that did get an interval
the same variant is -0.0117. Reporting coverage without the infinite fraction
beside it reports abstention as repair.

Deciles use `decile_within_split` as stored in the Phase 3 shift parquets - the
same column Phase 6.1 binned on, joined by row_index rather than recomputed, so
the variants are compared on identical bins.
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from src.common import paths

OUT = paths.RESULTS / "metrics" / "h3_repair.csv"
DECILES = paths.RESULTS / "metrics" / "coverage_by_shift_decile.csv"
ORDER = ["random", "scaffold", "temporal", "butina", "umap"]
REG_VARIANTS = ("vanilla", "ens_sd", "shift_k5", "guo_sim", "mondrian_shift")


def weighted_deciles() -> pd.DataFrame:
    """Per-decile coverage for the weighted variant, on Phase 6.1's bins."""
    rows = []
    for f in sorted(glob.glob(str(paths.RESULTS / "weighted" / "*__weighted.parquet"))):
        stem = f.split("/")[-1].replace("__weighted.parquet", "")
        eid, split = stem.rsplit("__", 1)
        sh = pd.read_parquet(
            paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
            columns=["row_index", "decile_within_split"])
        w = pd.read_parquet(f).merge(sh, on="row_index", how="left")
        w = w[w.decile_within_split >= 0]
        g = (w.groupby(["model", "seed", "alpha", "decile_within_split"])
               .agg(n=("covered_w", "size"), n_covered=("covered_w", "sum"))
               .reset_index()
               .rename(columns={"decile_within_split": "decile"}))
        g["endpoint_id"], g["split"], g["variant"] = eid, split, "weighted"
        g["decile_convention"] = "within_split"
        rows.append(g)
    d = pd.concat(rows, ignore_index=True)
    d["coverage"] = d.n_covered / d.n
    return d


def main() -> None:
    cov = pd.read_csv(paths.RESULTS / "conformal" / "coverage.csv")
    eff = pd.read_csv(paths.RESULTS / "conformal" / "efficiency.csv")
    cov = cov[(cov.task == "regression") & cov.variant.isin(REG_VARIANTS)]
    eff = eff[eff.variant.isin(REG_VARIANTS)]
    key = ["endpoint_id", "split", "model", "seed", "variant", "alpha"]
    m = cov[key + ["n_test", "coverage"]].merge(
        eff[key + ["mean_width", "n_infinite_width"]], on=key, validate="one_to_one")

    wd = pd.read_csv(paths.RESULTS / "metrics" / "weight_diagnostics.csv")
    wd = wd.assign(variant="weighted", n_infinite_width=wd.n_infinite_q)[
        key + ["n_test", "coverage", "mean_width", "n_infinite_width"]]
    m = pd.concat([m, wd], ignore_index=True)
    m["frac_inf"] = m.n_infinite_width / m.n_test
    m["cov_finite"] = np.where(
        m.n_test > m.n_infinite_width,
        (m.coverage * m.n_test - m.n_infinite_width) / (m.n_test - m.n_infinite_width),
        np.nan)

    dec = pd.read_csv(DECILES)
    dec = dec[dec.decile_convention == "within_split"]
    dec = pd.concat([dec, weighted_deciles()[dec.columns]], ignore_index=True)
    pooled = (dec.groupby(["variant", "split", "alpha", "decile"])
                 [["n", "n_covered"]].sum().reset_index())
    pooled["coverage"] = pooled.n_covered / pooled.n
    wide = pooled.pivot_table(index=["variant", "split", "alpha"],
                              columns="decile", values="coverage")
    spread = (wide[0] - wide[9]).rename("cond_spread").reset_index()
    nearest = wide[0].rename("cov_decile0").reset_index()
    far = wide[9].rename("cov_decile9").reset_index()

    agg = (m.groupby(["variant", "split", "alpha"])
             .agg(coverage=("coverage", "mean"),
                  cov_finite=("cov_finite", "mean"),
                  frac_inf=("frac_inf", "median"),
                  mean_width=("mean_width", "median"),
                  n_cells=("coverage", "size")).reset_index())
    van = agg[agg.variant == "vanilla"][["split", "alpha", "coverage", "mean_width"]]
    van = van.rename(columns={"coverage": "cov_vanilla", "mean_width": "width_vanilla"})
    t = (agg.merge(van, on=["split", "alpha"])
            .merge(spread, on=["variant", "split", "alpha"], how="left")
            .merge(nearest, on=["variant", "split", "alpha"], how="left")
            .merge(far, on=["variant", "split", "alpha"], how="left"))
    t["gain_as_reported"] = t.coverage - t.cov_vanilla
    t["gain_among_finite"] = t.cov_finite - t.cov_vanilla
    t["width_ratio"] = t.mean_width / t.width_vanilla
    t["split"] = pd.Categorical(t.split, ORDER, ordered=True)
    t = t.sort_values(["alpha", "variant", "split"])
    t.to_csv(OUT, index=False)

    for a in (0.20, 0.10, 0.05):
        s = t[t.alpha == a]
        print(f"\n=== H3 REPAIR TABLE, nominal coverage {1-a:.2f} ===")
        print(s[["variant", "split", "coverage", "gain_as_reported",
                 "gain_among_finite", "cond_spread", "width_ratio", "frac_inf"]]
              .to_string(index=False, float_format=lambda x: f"{x:7.4f}"))

    print("\n=== CONDITIONAL SPREAD, POOLED OVER SPLITS (the headline axis) ===")
    ps = (dec.groupby(["variant", "alpha", "decile"])[["n", "n_covered"]]
             .sum().reset_index())
    ps["coverage"] = ps.n_covered / ps.n
    pw = ps.pivot_table(index=["variant", "alpha"], columns="decile", values="coverage")
    pw["spread"] = pw[0] - pw[9]
    print(pw[[0, 9, "spread"]].round(4).to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
