"""Phase 4.3e: better label-free predictors of miscoverage.

4.3d showed the pre-registered statistic - mean test shift - has no predictive
value (rho +0.061, p 0.41), and that a difference of mean shifts does weakly
(+0.283). But exchangeability is a statement about DISTRIBUTIONS, and a
difference of means is a crude summary of one. Conformal validity needs the
test molecules' shift distribution to look like the calibration molecules'; the
natural statistics are therefore two-sample distances between those two
distributions, all computable on unlabelled molecules.

Also tested: a time-based statistic for the temporal regime, where every
similarity statistic so far has the wrong sign.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance

from src.common import paths

ORDER = ["random", "scaffold", "temporal", "butina", "umap"]


def main() -> None:
    cov = pd.read_csv(paths.RESULTS / "metrics" / "p4_coverage_vs_shift.csv")
    rows = []
    for r in cov.itertuples():
        t = pd.read_parquet(paths.RESULTS / "shift" /
                            f"{r.endpoint_id}__{r.split}__shift.parquet",
                            columns=["shift_k5", "max_sim_to_train"])
        c = pd.read_parquet(paths.RESULTS / "shift_cal" /
                            f"{r.endpoint_id}__{r.split}__cal_shift.parquet",
                            columns=["shift_k5", "max_sim_to_train"])
        ts, cs = t.shift_k5.to_numpy(), c.shift_k5.to_numpy()

        rec = {"endpoint_id": r.endpoint_id, "split": r.split,
               "ks_stat": float(ks_2samp(cs, ts).statistic),
               "wasserstein": float(wasserstein_distance(cs, ts)),
               "q50_gap": float(np.quantile(ts, .50) - np.quantile(cs, .50)),
               "q90_gap": float(np.quantile(ts, .90) - np.quantile(cs, .90)),
               "q10_gap": float(np.quantile(ts, .10) - np.quantile(cs, .10)),
               "sd_ratio": float(ts.std() / cs.std()) if cs.std() > 0 else np.nan}

        # fraction of test molecules beyond the calibration set's own 90th pct
        thr = float(np.quantile(cs, 0.90))
        rec["frac_test_beyond_cal_q90"] = float((ts > thr).mean())

        # time-based statistic, for the regime similarity cannot rank
        try:
            yr = pd.read_parquet(paths.PROCESSED / "v2" /
                                 f"{r.endpoint_id}.parquet",
                                 columns=["year_first"]).year_first
            ci = pd.read_parquet(paths.RESULTS / "shift_cal" /
                                 f"{r.endpoint_id}__{r.split}__cal_shift.parquet",
                                 columns=["row_index"]).row_index
            ti = pd.read_parquet(paths.RESULTS / "shift" /
                                 f"{r.endpoint_id}__{r.split}__shift.parquet",
                                 columns=["row_index"]).row_index
            rec["year_gap"] = float(yr.iloc[ti].mean() - yr.iloc[ci].mean())
        except Exception:
            rec["year_gap"] = np.nan
        rows.append(rec)

    s = pd.DataFrame(rows).merge(cov, on=["endpoint_id", "split"])
    s.to_csv(paths.RESULTS / "metrics" / "p4_shift_stats.csv", index=False)

    CANDS = [("mean shift gap (4.3d)", "shift_gap"),
             ("KS(cal, test) on shift", "ks_stat"),
             ("Wasserstein(cal, test)", "wasserstein"),
             ("q90 shift gap", "q90_gap"),
             ("q50 shift gap", "q50_gap"),
             ("frac test beyond cal q90", "frac_test_beyond_cal_q90"),
             ("sd ratio test/cal", "sd_ratio"),
             ("test shift alone (pre-reg)", "test_shift")]

    print("=" * 76)
    print(f"LABEL-FREE PREDICTORS vs MISCOVERAGE @ 90%   (n = {len(s)} pairs)")
    print("=" * 76)
    print(f"{'statistic':<30} {'pooled rho':>11} {'p':>11}   per-regime rho")
    print("-" * 76)
    for name, col in CANDS:
        v = s[[col, "miscoverage_90", "split"]].dropna()
        rho, p = spearmanr(v[col], v.miscoverage_90)
        per = []
        for sp in [o for o in ORDER if o in v.split.unique()]:
            q = v[v.split == sp]
            per.append(f"{spearmanr(q[col], q.miscoverage_90).statistic:+.2f}"
                       if len(q) >= 8 else "  . ")
        print(f"{name:<30} {rho:>+11.3f} {p:>11.2e}   {' '.join(per)}")
    print(f"{'':<30} {'':>11} {'':>11}   "
          f"{' '.join(f'{o[:4]:>5}' for o in ORDER)}")

    print("\n" + "=" * 76)
    print("TEMPORAL ONLY - does a time statistic do what similarity cannot?")
    print("=" * 76)
    tmp = s[s.split == "temporal"].dropna(subset=["year_gap"])
    if len(tmp) >= 8:
        for name, col in [("year gap (test - cal)", "year_gap"),
                          ("KS on shift", "ks_stat"),
                          ("mean shift gap", "shift_gap"),
                          ("test shift alone", "test_shift")]:
            rho, p = spearmanr(tmp[col], tmp.miscoverage_90)
            print(f"  {name:24} rho {rho:+.3f}  p {p:.3f}   (n={len(tmp)})")
        print(f"\n  mean year gap: {tmp.year_gap.mean():+.2f} years")

    print("\n" + "=" * 76)
    print("COVERAGE DISTRIBUTION - the mean hides the tail")
    print("=" * 76)
    pc = s.groupby("split").cov_90.describe(percentiles=[.05, .10, .25, .50])
    print(pc[["count", "mean", "5%", "10%", "25%", "50%", "min"]]
          .reindex([o for o in ORDER if o in s.split.unique()]).round(4).to_string())

    print(f"\nworst 12 pairs by coverage at nominal 0.90:")
    w = s.nsmallest(12, "cov_90")[["endpoint_id", "split", "cov_90",
                                   "test_shift", "shift_gap", "ks_stat"]]
    print(w.round(4).to_string(index=False))
    print(f"\npairs below 0.85: {int((s.cov_90 < 0.85).sum())} / {len(s)}"
          f"   below 0.80: {int((s.cov_90 < 0.80).sum())}")
    print("\nwrote results/metrics/p4_shift_stats.csv")


if __name__ == "__main__":
    main()
