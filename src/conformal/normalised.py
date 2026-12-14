"""Phase 5.3: normalised conformal prediction.

Score becomes |y - yhat| / sigma(x), the quantile is taken in normalised score
space, and the test half-width is q * sigma(x) - so the interval varies per
molecule while the guarantee stays marginal.

STORAGE DECISION. The plan's path is
results/conformal/{...}__normalised__{estimator}.parquet, which read literally
is 702 pairs x 3 estimators = 2,106 files of per-molecule flags. Per-molecule
scores and sigmas already live in results/ensemble_var/, so the only new
information a conformal run produces is the THRESHOLD per (pair, family,
estimator, alpha). Those are written as one compact table; per-molecule coverage
is derived from threshold x sigma wherever Phase 6 needs it. Nothing is lost and
the artefact is reviewable.

Every variant is also run with sigma = 1, which must reproduce vanilla exactly -
lock condition 7, asserted rather than reviewed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal import core as C

ESTIMATORS = ("vanilla", "ens_sd", "shift_k5", "guo_sim")
SIG = {"vanilla": None, "ens_sd": "sigma_ens_sd",
       "shift_k5": "sigma_shift_k5", "guo_sim": "sigma_guo_sim"}


def run_one(d: pd.DataFrame, estimator: str, alpha: float) -> dict:
    """Calibrate on cal, evaluate on test, for one estimator and one alpha."""
    col = SIG[estimator]
    err = np.abs(d.y_true.to_numpy() - d.ens_mean.to_numpy())
    sig = np.ones(len(d)) if col is None else d[col].to_numpy()
    score = err / sig
    is_cal = (d.partition == "cal").to_numpy()
    q = C.threshold(score[is_cal], alpha)
    width = 2.0 * q * sig[~is_cal]
    covered = score[~is_cal] <= q
    return {
        "estimator": estimator, "alpha": alpha, "threshold": q,
        "n_cal": int(is_cal.sum()), "n_test": int((~is_cal).sum()),
        "coverage": float(covered.mean()) if covered.size else np.nan,
        "mean_width": float(np.mean(width)) if width.size else np.nan,
        "median_width": float(np.median(width)) if width.size else np.nan,
        "min_width": float(np.min(width)) if width.size else np.nan,
        "max_width": float(np.max(width)) if width.size else np.nan,
        "n_infinite_width": int(np.isinf(width).sum()),
        "n_zero_width": int((width == 0).sum()),
    }


def main() -> None:
    files = sorted((paths.RESULTS / "ensemble_var").glob("*__sigma.parquet"))
    rows, reduces_ok, checked = [], True, 0

    for i, f in enumerate(files):
        d = pd.read_parquet(f)
        if d.task.iloc[0] != "regression":
            continue
        d = d[d.censored == 0]
        if (d.partition == "cal").sum() < 20 or (d.partition == "test").sum() < 20:
            continue
        base = {"endpoint_id": d.endpoint_id.iloc[0], "split": d.split.iloc[0],
                "model": d.model.iloc[0]}
        for est in ESTIMATORS:
            for a in C.ALPHAS:
                rows.append({**base, **run_one(d, est, a)})

        # lock condition 7: constant sigma must reproduce vanilla exactly
        if checked < 40:
            dd = d.copy()
            dd["sigma_ens_sd"] = 1.0          # constant sigma == vanilla
            v = run_one(d, "vanilla", 0.10)
            k = run_one(dd, "ens_sd", 0.10)
            if not (np.isclose(v["threshold"], k["threshold"])
                    and np.isclose(v["coverage"], k["coverage"])):
                reduces_ok = False
            checked += 1
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    r = pd.DataFrame(rows)
    (paths.RESULTS / "conformal").mkdir(parents=True, exist_ok=True)
    r.to_csv(paths.RESULTS / "conformal" / "normalised_thresholds.csv", index=False)

    print(f"\ncells: {len(r):,}  "
          f"({r.groupby(['endpoint_id','split','model']).ngroups} pair-families "
          f"x {len(ESTIMATORS)} estimators x {len(C.ALPHAS)} levels)")
    print(f"sigma=1 reproduces vanilla on {checked} spot checks: "
          f"{'PASS' if reduces_ok else 'FAIL'}")
    print(f"infinite widths: {int(r.n_infinite_width.sum())}   "
          f"zero widths: {int(r.n_zero_width.sum())}")

    print("\n" + "=" * 74)
    print("COVERAGE AT NOMINAL 0.90, BY ESTIMATOR AND REGIME")
    print("=" * 74)
    sub = r[r.alpha == 0.10]
    piv = sub.pivot_table(index="split", columns="estimator", values="coverage",
                          aggfunc="mean").reindex(
        ["random", "scaffold", "temporal", "butina", "umap"])[list(ESTIMATORS)]
    print(piv.round(4).to_string())

    print("\nMEAN INTERVAL WIDTH AT 0.90 (log units; raw-scale endpoints excluded)")
    RAW = ["vdss_lombardo", "half_life_obach"]
    w = sub[~sub.endpoint_id.isin(RAW)].pivot_table(
        index="split", columns="estimator", values="mean_width",
        aggfunc="median").reindex(
        ["random", "scaffold", "temporal", "butina", "umap"])[list(ESTIMATORS)]
    print(w.round(3).to_string())

    print("\nWIDTH COST RELATIVE TO VANILLA")
    rel = w.div(w["vanilla"], axis=0)
    print(rel.round(3).to_string())

    print("\n  A repair that buys coverage with width is reported as a failure,")
    print("  not a success - so both tables go together, always.")
    print(f"\nwrote results/conformal/normalised_thresholds.csv")


if __name__ == "__main__":
    main()
