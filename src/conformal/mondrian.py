"""Phase 5.4: Mondrian conformal, shift-decile-conditional, with cross-conformal.

Each region gets its own calibration quantile, so the conditional gradient is
flattened BY CONSTRUCTION rather than by a difficulty estimator whose rank
correlation with error is only 0.18 (step 5.3).

Two design points that decide whether the method is deployable:

  Bin edges come from the CALIBRATION shift distribution. Phase 3's
  `decile_within_split` is computed on test rows, so using it would require
  knowing the test distribution to place a test molecule in a region - fine for
  analysis, useless in deployment, and a leak. Edges from cal mean a new
  molecule is assigned from its own shift value and nothing else.

  Region count is capped by the 20-per-region floor: n_regions =
  min(10, n_cal // 20), and any region still short of 20 falls back to the
  global quantile. Phase 3 recorded that 33 of 234 pairs cannot support ten
  regions; the realised count is written per pair rather than assumed.

Cross-conformal (K=5) estimates each region's quantile on five leave-one-fold-out
subsets of the calibration set. Per-target calibration sets are hundreds of
molecules and Mondrian divides them by ten, so the across-fold spread of the
threshold is the honest measure of how much of any result is quantile noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal import core as C

MIN_PER_REGION = 20
MAX_REGIONS = 10
K_FOLDS = 5
RNG = np.random.default_rng(0)


def assign_regions(cal_shift, test_shift, n_regions: int):
    """Equal-frequency bins on the CALIBRATION shift distribution."""
    if n_regions <= 1:
        return (np.zeros(len(cal_shift), dtype=int),
                np.zeros(len(test_shift), dtype=int), np.array([]))
    edges = np.quantile(cal_shift, np.linspace(0, 1, n_regions + 1))[1:-1]
    return (np.digitize(cal_shift, edges), np.digitize(test_shift, edges), edges)


def mondrian(cal_score, cal_region, test_score, test_region, alpha: float,
             n_regions: int) -> dict:
    """Per-region quantile, global fallback for regions below the floor."""
    q_global = C.threshold(cal_score, alpha)
    q = np.full(n_regions, np.nan)
    fallback = 0
    for b in range(n_regions):
        s = cal_score[cal_region == b]
        if len(s) >= MIN_PER_REGION:
            qb = C.threshold(s, alpha)
            q[b] = q_global if not np.isfinite(qb) else qb
            if not np.isfinite(qb):
                fallback += 1
        else:
            q[b] = q_global
            fallback += 1
    q_test = q[np.clip(test_region, 0, n_regions - 1)]
    return {"covered": test_score <= q_test, "q_test": q_test,
            "q_global": q_global, "n_fallback_regions": fallback,
            "region_q": q}


def cross_conformal_spread(cal_score, cal_region, alpha: float,
                           n_regions: int) -> float:
    """Across-fold SD of the per-region threshold, averaged over regions."""
    idx = RNG.permutation(len(cal_score))
    folds = np.array_split(idx, K_FOLDS)
    per_region = []
    for b in range(n_regions):
        qs = []
        for k in range(K_FOLDS):
            keep = np.concatenate([f for j, f in enumerate(folds) if j != k])
            s = cal_score[keep][cal_region[keep] == b]
            if len(s) >= MIN_PER_REGION:
                qb = C.threshold(s, alpha)
                if np.isfinite(qb):
                    qs.append(qb)
        if len(qs) >= 2:
            per_region.append(float(np.std(qs, ddof=1)))
    return float(np.mean(per_region)) if per_region else np.nan


def main() -> None:
    rows, mol_parts, cache = [], [], {}
    files = sorted((paths.RESULTS / "ensemble_var").glob("*__sigma.parquet"))

    for i, f in enumerate(files):
        d = pd.read_parquet(f)
        if d.task.iloc[0] != "regression":
            continue
        d = d[d.censored == 0]
        eid, split, fam = d.endpoint_id.iloc[0], d.split.iloc[0], d.model.iloc[0]
        cal, test = d[d.partition == "cal"], d[d.partition == "test"]
        if len(cal) < MIN_PER_REGION * 2 or len(test) < 20:
            continue

        n_regions = int(min(MAX_REGIONS, len(cal) // MIN_PER_REGION))
        cal_sh = cal.shift_k5.to_numpy()
        test_sh = test.shift_k5.to_numpy()
        cal_sc = np.abs(cal.y_true.to_numpy() - cal.ens_mean.to_numpy())
        test_sc = np.abs(test.y_true.to_numpy() - test.ens_mean.to_numpy())
        cr, tr, _ = assign_regions(cal_sh, test_sh, n_regions)

        key = (eid, split)
        if key not in cache:
            cache.clear()
            cache[key] = pd.read_parquet(
                paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
                columns=["row_index", "decile_within_split"])
        dec = test.merge(cache[key], on="row_index",
                         how="left").decile_within_split.to_numpy()

        for a in C.ALPHAS:
            m = mondrian(cal_sc, cr, test_sc, tr, a, n_regions)
            width = 2.0 * m["q_test"]
            rows.append({
                "endpoint_id": eid, "split": split, "model": fam,
                "estimator": "mondrian_shift", "alpha": a,
                "n_regions": n_regions, "n_cal": len(cal), "n_test": len(test),
                "n_fallback_regions": m["n_fallback_regions"],
                "coverage": float(m["covered"].mean()),
                "mean_width": float(np.mean(width)),
                "median_width": float(np.median(width)),
                "n_infinite_width": int(np.isinf(width).sum()),
                "n_zero_width": int((width == 0).sum()),
                "xconf_threshold_sd": cross_conformal_spread(cal_sc, cr, a,
                                                             n_regions),
                "q_global": m["q_global"],
            })
            if a == 0.10:
                mol_parts.append(pd.DataFrame({
                    "split": split, "model": fam, "decile": dec,
                    "mondrian_shift": m["covered"].astype(np.int8)}))
        if (i + 1) % 250 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(paths.RESULTS / "conformal" / "mondrian_thresholds.csv", index=False)
    mol = pd.concat(mol_parts, ignore_index=True)
    mol.to_parquet(paths.RESULTS / "metrics" / "p5_mondrian_molecules.parquet",
                   index=False)

    ORDER = ["random", "scaffold", "temporal", "butina", "umap"]
    print(f"\ncells: {len(r):,}   molecules: {len(mol):,}")
    print(f"infinite widths: {int(r.n_infinite_width.sum())}   "
          f"zero widths: {int(r.n_zero_width.sum())}")

    print("\n=== REGION COUNTS (20-per-region floor) ===")
    print(r[r.alpha == 0.10].n_regions.value_counts().sort_index().to_string())
    print(f"  pairs below 10 regions: "
          f"{int((r[r.alpha==0.10].n_regions < 10).sum())} / "
          f"{int((r.alpha==0.10).sum())}")
    print(f"  regions falling back to the global quantile: "
          f"{int(r[r.alpha==0.10].n_fallback_regions.sum())}")

    print("\n=== CONDITIONAL COVERAGE BY SHIFT DECILE, nominal 0.90 ===")
    piv = mol.groupby("decile").mondrian_shift.mean()
    print(piv.round(4).to_string())
    print(f"\n  near {piv.iloc[0]:.4f}  far {piv.iloc[-1]:.4f}  "
          f"spread {piv.iloc[0]-piv.iloc[-1]:+.4f}")
    print(f"  vanilla was +0.1660, ens_sd +0.0545, guo_sim -0.1503")

    print("\n=== MARGINAL COVERAGE AND WIDTH, nominal 0.90 ===")
    s = r[r.alpha == 0.10]
    print(s.groupby("split").agg(coverage=("coverage", "mean"),
                                 width=("mean_width", "median"),
                                 xconf_sd=("xconf_threshold_sd", "median")
                                 ).reindex(ORDER).round(4).to_string())
    print("\n  xconf_sd is the across-fold SD of the per-region threshold:")
    print("  how much of each region's quantile is estimation noise.")
    print(f"\nwrote results/conformal/mondrian_thresholds.csv")


if __name__ == "__main__":
    main()
