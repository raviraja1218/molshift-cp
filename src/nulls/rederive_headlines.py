"""Lock condition 4: re-derive the headline numbers from raw residuals.

THE POINT IS INDEPENDENCE. This module imports NOTHING from src.conformal.
It recomputes the split-conformal threshold, the coverage, the decile
gradient and the conditional spread from results/residuals/ with its own
arithmetic, and compares the result against the locked files.

If it reused conformal_threshold() it would prove only that the code agrees
with itself. The finite-sample rank k = ceil((n+1)(1-alpha)) has been wrong
three times in this project - in the base implementation, in the weighted
quantile's tie handling, and in an off-by-one from cumulative-sum drift -
and every one was caught by an independent recomputation, not by review.

Deliberate differences from the main pipeline:
  - the order statistic is taken with np.sort and an integer index, never
    np.quantile (which interpolates and would hide an off-by-one)
  - the rank is written out longhand rather than called
  - the slope is a plain weighted least squares written here
"""
from __future__ import annotations

import glob
import math

import numpy as np
import pandas as pd

from src.common import paths

ALPHAS = (0.20, 0.10, 0.05)
LOCKED_SLOPE = -0.015114
LOCKED_RUNS = 2790
CLASSICAL = ("rf", "xgb", "dmpnn")
POOLED = {i: [0, 0] for i in range(10)}   # decile -> [n, n_covered]


def threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """k-th smallest calibration score, k = ceil((n+1)(1-alpha)).

    Written longhand on purpose. If k exceeds n the interval is unbounded.
    """
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return np.inf
    return float(s[k - 1])          # 1-indexed rank -> 0-indexed position


def wls(x, y, w) -> float:
    x = np.asarray(x, float); y = np.asarray(y, float); w = np.asarray(w, float)
    ok = np.isfinite(y) & (w > 0)
    if ok.sum() < 3:
        return np.nan
    x, y, w = x[ok], y[ok], w[ok]
    xb = np.average(x, weights=w); yb = np.average(y, weights=w)
    den = np.sum(w * (x - xb) ** 2)
    return float(np.sum(w * (x - xb) * (y - yb)) / den) if den > 0 else np.nan


def main() -> None:
    files = sorted(glob.glob(str(paths.RESULTS / "residuals" / "*.parquet")))
    print(f"{len(files):,} residual files")

    cov_rows, slope_rows = [], []
    for i, f in enumerate(files, 1):
        d = pd.read_parquet(f)
        if d.score_kind.iloc[0] != "signed_error":
            continue                              # regression only
        # Drop censored rows, as src/conformal/core.py:86 does for every
        # variant: a censored label is not a prediction error (Phase 2
        # decision). Omitting this is what made 360 of 8,370 cells differ,
        # all of them in the only two censored endpoints.
        d = d[d.censored == 0]
        if d.empty:
            continue
        eid = d.endpoint_id.iloc[0]; sp = d["split"].iloc[0]
        m = d.model.iloc[0]; seed = int(d.seed.iloc[0])
        cal = d.loc[d.partition == "cal", "abs_residual"].to_numpy(np.float64)
        te = d.loc[d.partition == "test"].copy()
        if cal.size < 20 or te.empty:
            continue

        q = {a: threshold(cal, a) for a in ALPHAS}
        for a in ALPHAS:
            cov_rows.append({"endpoint_id": eid, "split": sp, "model": m,
                             "seed": seed, "alpha": a, "n_cal": cal.size,
                             "coverage_mine": float((te.abs_residual <= q[a]).mean())})

        if m in CLASSICAL:
            sf = paths.RESULTS / "shift" / f"{eid}__{sp}__shift.parquet"
            if sf.exists():
                dec = pd.read_parquet(sf, columns=["row_index", "decile_within_split"])
                t = te.merge(dec, on="row_index", how="inner")
                if len(t) > 50:
                    t["covered"] = t.abs_residual <= q[0.10]
                    g = t.groupby("decile_within_split").agg(
                        n=("covered", "size"), k=("covered", "sum"))
                    g["cov"] = g.k / g.n
                    for dd, rr in g.iterrows():
                        POOLED[int(dd)][0] += int(rr["n"])
                        POOLED[int(dd)][1] += int(rr["k"])
                    slope_rows.append({
                        "endpoint_id": eid, "split": sp, "model": m, "seed": seed,
                        "slope": wls(g.index.to_numpy(), g["cov"], g["n"]),
                        "cov_d0": float(g["cov"].iloc[0]),
                        "cov_d9": float(g["cov"].iloc[-1])})
        if i % 800 == 0:
            print(f"  {i:,}/{len(files):,}", flush=True)

    mine = pd.DataFrame(cov_rows)
    sl = pd.DataFrame(slope_rows)

    # --- 1. marginal coverage against results/conformal/coverage.csv --------
    locked = pd.read_csv(paths.RESULTS / "conformal" / "coverage.csv")
    locked = locked[locked.variant == "vanilla"][
        ["endpoint_id", "split", "model", "seed", "alpha", "coverage"]]
    j = mine.merge(locked, on=["endpoint_id", "split", "model", "seed", "alpha"],
                   how="inner")
    j["diff"] = (j.coverage_mine - j.coverage).abs()
    print("\n" + "=" * 66)
    print(f"1. MARGINAL COVERAGE   {len(j):,} cells matched")
    print(f"   max |difference|    {j['diff'].max():.3e}")
    print(f"   cells over 1e-9     {int((j['diff'] > 1e-9).sum())}")
    for a in ALPHAS:
        s = j[np.isclose(j.alpha, a)]
        print(f"   alpha {a:.2f}  mine {s.coverage_mine.mean():.6f}  "
              f"locked {s.coverage.mean():.6f}")

    # --- 2. the headline slope ---------------------------------------------
    got = float(np.nanmean(sl.slope))
    print(f"\n2. COVERAGE-VS-SHIFT SLOPE")
    print(f"   runs                {len(sl):,}  (locked {LOCKED_RUNS:,})")
    print(f"   mean slope          {got:+.6f}  (locked {LOCKED_SLOPE:+.6f})")
    print(f"   |difference|        {abs(got - LOCKED_SLOPE):.2e}")

    # --- 3. conditional spread ---------------------------------------------
    # Two estimators. h3.py:114-120 pools n and n_covered across every run and
    # split per decile, then takes decile 0 minus decile 9 - molecule-weighted.
    # The mean of per-run differences is a different statistic, not a check on
    # the same one.
    per_run = float((sl.cov_d0 - sl.cov_d9).mean())
    cov0 = POOLED[0][1] / POOLED[0][0]
    cov9 = POOLED[9][1] / POOLED[9][0]
    print(f"\n3. CONDITIONAL SPREAD (decile 0 - decile 9)")
    print(f"   pooled (h3 convention)  {cov0 - cov9:+.4f}  (locked +0.1656)")
    print(f"     decile 0 coverage     {cov0:.4f}   n={POOLED[0][0]:,}")
    print(f"     decile 9 coverage     {cov9:.4f}   n={POOLED[9][0]:,}")
    print(f"   mean of per-run diffs   {per_run:+.4f}  (a different estimator)")
    print("=" * 66)

    out = paths.RESULTS / "metrics" / "rederived_headlines.csv"
    j.to_csv(out, index=False)
    sl.to_csv(paths.RESULTS / "metrics" / "rederived_slopes.csv", index=False)
    print(f"wrote {out} and rederived_slopes.csv")


if __name__ == "__main__":
    main()
