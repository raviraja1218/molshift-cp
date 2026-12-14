"""Phase 5.2: validate the from-scratch module against independent libraries.

Two checks of different strength.

crepes calibrates from residuals directly - the same input our module takes -
so agreement can be EXACT, to floating point, rather than within Monte Carlo
error. Any disagreement is a bug in our code until proven otherwise.

MAPIE calibrates from a fitted estimator, so its check is end-to-end and
agreement is only expected within Monte Carlo error: with n test molecules the
standard error on empirical coverage is sqrt(p(1-p)/n), which at p = 0.9 and
n = 700 is 1.1 percentage points.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal import core as C

CONF = {0.20: 0.80, 0.10: 0.90, 0.05: 0.95}


def mc_error(p: float, n: int) -> float:
    return float(np.sqrt(p * (1 - p) / n)) if n else float("nan")


def crepes_threshold(cal_scores, alpha: float) -> float:
    """Half-width crepes assigns, from the same calibration residuals.

    crepes wants signed residuals (y - yhat) and returns an interval around a
    point prediction; feeding zeros as the prediction makes the returned upper
    endpoint the half-width itself.
    """
    from crepes import ConformalRegressor
    cr = ConformalRegressor()
    cr.fit(residuals=np.asarray(cal_scores, dtype=float))
    out = cr.predict_int(y_hat=np.zeros(1), confidence=CONF[alpha])
    return float(out[0, 1])


def main(n_pairs: int = 40) -> None:
    resid = sorted((paths.RESULTS / "residuals").glob("*__random__*__residuals.parquet"))
    rows = []
    for f in resid:
        d = pd.read_parquet(f)
        if d.score_kind.iloc[0] != "signed_error":
            continue
        d = d[d.censored == 0]
        cal = d.residual[d.partition == "cal"].to_numpy()     # signed, for crepes
        cal_abs = d.abs_residual[d.partition == "cal"].to_numpy()
        test_abs = d.abs_residual[d.partition == "test"].to_numpy()
        if len(cal) == 0 or len(test_abs) == 0:
            continue
        for a in C.ALPHAS:
            ours = C.calibrate(cal_abs, test_abs, a)
            theirs = crepes_threshold(cal, a)
            rows.append({
                "endpoint_id": d.endpoint_id.iloc[0], "model": d.model.iloc[0],
                "seed": int(d.seed.iloc[0]), "alpha": a,
                "q_ours": ours["threshold"], "q_crepes": theirs,
                "abs_diff": abs(ours["threshold"] - theirs),
                "rel_diff": abs(ours["threshold"] - theirs) / max(theirs, 1e-12),
                "coverage": ours["coverage"], "n_cal": ours["n_cal"],
                "n_test": ours["n_test"],
                "mc_error": mc_error(1 - a, ours["n_test"]),
            })
        if len({r["endpoint_id"] for r in rows}) >= n_pairs:
            break

    v = pd.DataFrame(rows)
    v.to_csv(paths.RESULTS / "metrics" / "p5_validation_crepes.csv", index=False)

    print("=" * 72)
    print(f"CREPES AGREEMENT - exact comparison, {len(v)} cells, "
          f"{v.endpoint_id.nunique()} endpoints")
    print("=" * 72)
    g = v.groupby("alpha").agg(
        n=("abs_diff", "size"), max_abs_diff=("abs_diff", "max"),
        median_abs_diff=("abs_diff", "median"),
        exact=("abs_diff", lambda x: int((x < 1e-9).sum())))
    print(g.to_string())
    print(f"\n  cells agreeing to 1e-9 : {int((v.abs_diff < 1e-9).sum())} / {len(v)}")
    print(f"  largest disagreement   : {v.abs_diff.max():.3e} "
          f"({v.rel_diff.max():.3e} relative)")

    bad = v[v.abs_diff >= 1e-9]
    if len(bad):
        print(f"\n  DISAGREEMENTS ({len(bad)}):")
        print(bad.nlargest(8, "abs_diff")[
            ["endpoint_id", "model", "seed", "alpha", "q_ours", "q_crepes",
             "abs_diff", "n_cal"]].to_string(index=False))

    print("\n" + "=" * 72)
    print("COVERAGE ON RANDOM SPLITS vs NOMINAL, against Monte Carlo error")
    print("=" * 72)
    c = v.groupby("alpha").agg(
        mean_coverage=("coverage", "mean"), n_cells=("coverage", "size"),
        mean_n_test=("n_test", "mean"), mean_mc_error=("mc_error", "mean"))
    c["nominal"] = 1 - c.index
    c["deviation"] = c.mean_coverage - c.nominal
    c["within_1_mc"] = c.deviation.abs() < c.mean_mc_error
    print(c.round(4).to_string())
    print("\n  This is the shape of Phase 5's lock condition 1, on vanilla only.")
    print(f"\nwrote results/metrics/p5_validation_crepes.csv")


if __name__ == "__main__":
    main()
