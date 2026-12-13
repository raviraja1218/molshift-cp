"""Phase 4.3d: empirical split-conformal coverage, computed from Phase 4
residuals before Phase 5 builds the conformal layer properly.

The 4.3c comparison used a ratio of MEAN absolute errors, which is a proxy for
the wrong statistic: a conformal interval is sized by a QUANTILE of calibration
residuals, so the quantity that matters is whether the cal quantile covers the
test residuals at the nominal rate. That is one line of arithmetic per run and
needs nothing retrained.

Interval half-width is the standard finite-sample split-conformal quantile,
    q = ceil((n_cal + 1) * (1 - alpha)) / n_cal
taken of |cal residual|; coverage is the fraction of test residuals at or below
it. Censored rows are excluded from both sides - a residual on a censored label
is not a prediction error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common import paths

ALPHAS = (0.20, 0.10, 0.05)
ORDER = ["random", "scaffold", "temporal", "butina", "umap"]


def conformal_coverage(cal: np.ndarray, test: np.ndarray, alpha: float):
    n = len(cal)
    if n == 0 or len(test) == 0:
        return np.nan, np.nan
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:                       # too few cal points for this alpha
        return np.nan, np.inf
    q = float(np.quantile(cal, level, method="higher"))
    return float((test <= q).mean()), q


def main() -> None:
    rows = []
    for f in sorted((paths.RESULTS / "residuals").glob("*__residuals.parquet")):
        d = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "partition", "abs_residual", "censored",
                                        "score_kind"])
        d = d[d.censored == 0]
        cal = d.abs_residual[d.partition == "cal"].to_numpy()
        test = d.abs_residual[d.partition == "test"].to_numpy()
        rec = {"endpoint_id": d.endpoint_id.iloc[0], "split": d.split.iloc[0],
               "model": d.model.iloc[0], "seed": int(d.seed.iloc[0]),
               "score_kind": d.score_kind.iloc[0],
               "n_cal": len(cal), "n_test": len(test)}
        for a in ALPHAS:
            cov, q = conformal_coverage(cal, test, a)
            rec[f"cov_{int((1-a)*100)}"] = cov
            rec[f"width_{int((1-a)*100)}"] = q
        rows.append(rec)

    runs = pd.DataFrame(rows)
    runs.to_csv(paths.RESULTS / "metrics" / "p4_coverage_preview.csv", index=False)
    reg = runs[runs.score_kind == "signed_error"]

    print("=" * 74)
    print(f"EMPIRICAL SPLIT-CONFORMAL COVERAGE  ({len(reg):,} regression runs, "
          f"{reg.groupby(['endpoint_id','split']).ngroups} pairs)")
    print("=" * 74)
    g = reg.groupby("split").agg(
        n=("cov_90", "size"),
        cov_80=("cov_80", "mean"), cov_90=("cov_90", "mean"),
        cov_95=("cov_95", "mean"), width_90=("width_90", "median")
    ).reindex([o for o in ORDER if o in reg.split.unique()])
    print(g.round(4).to_string())
    print("\n  nominal 0.80 / 0.90 / 0.95. Shortfall is the exchangeability")
    print("  assumption failing - this IS the H1 result.")

    print(f"\n{'regime':<10} {'mean cov@90':>12} {'shortfall':>10} "
          f"{'pairs under 0.85':>18}")
    print("-" * 74)
    for split in [o for o in ORDER if o in reg.split.unique()]:
        s = reg[reg.split == split]
        per_pair = s.groupby(["endpoint_id"]).cov_90.mean()
        print(f"{split:<10} {s.cov_90.mean():>12.4f} "
              f"{0.90 - s.cov_90.mean():>+10.4f} "
              f"{f'{(per_pair < 0.85).sum()} / {len(per_pair)}':>18}")

    # per-pair coverage against the two candidate predictors
    pair = reg.groupby(["endpoint_id", "split"]).agg(
        cov_90=("cov_90", "mean"), cov_80=("cov_80", "mean"),
        cov_95=("cov_95", "mean")).reset_index()
    gap = pd.read_csv(paths.RESULTS / "metrics" / "p4_shift_gap.csv")
    m = pair.merge(gap, on=["endpoint_id", "split"], how="inner")
    m["miscoverage_90"] = 0.90 - m.cov_90
    m.to_csv(paths.RESULTS / "metrics" / "p4_coverage_vs_shift.csv", index=False)

    print("\n" + "=" * 74)
    print(f"WHAT PREDICTS MISCOVERAGE?  Spearman vs (0.90 - coverage), "
          f"n = {len(m)} pairs")
    print("=" * 74)
    for name, col in [("test shift alone", "test_shift"),
                      ("cal shift alone", "cal_shift"),
                      ("test - cal shift GAP", "shift_gap"),
                      ("near-duplicate gap", "near_dup_gap"),
                      ("MAE ratio (4.3c proxy)", "mae_ratio")]:
        rho, p = spearmanr(m[col], m.miscoverage_90)
        print(f"  pooled   {name:24} rho {rho:+.3f}  p {p:.2e}")
    print()
    for split in [o for o in ORDER if o in m.split.unique()]:
        s = m[m.split == split]
        if len(s) < 8:
            continue
        print(f"  within {split:9} (n={len(s):3d})  "
              f"test_shift {spearmanr(s.test_shift, s.miscoverage_90).statistic:+.3f}   "
              f"gap {spearmanr(s.shift_gap, s.miscoverage_90).statistic:+.3f}   "
              f"mean cov {s.cov_90.mean():.3f}")

    print(f"\nwrote p4_coverage_preview.csv, p4_coverage_vs_shift.csv")


if __name__ == "__main__":
    main()
