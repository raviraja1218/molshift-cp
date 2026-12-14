"""Phase 6.2: H1 - does coverage degrade with shift?

Coverage gap against shift decile, per model family, with the fitted slope and a
95% interval, plus the shift-permutation null control.

PRIMARY CONVENTION: within-split deciles. Under vanilla conformal the interval
width is constant within a (pair, seed), so a within-split decile measures a
molecule's position relative to its own calibration set and nothing else. Global
deciles pool pairs with different widths - a global decile 9 is mostly umap and
butina molecules whose intervals are wide because their calibration sets are
themselves shifted - which flattens the gradient to +0.1434 and makes it
non-monotone. Global is reported as a secondary check.

THE NULL CONTROL. Permuting shift values within a run, holding the covered
vector fixed, is exactly a random partition of that run's covered molecules into
bins of the observed sizes. That is a multivariate hypergeometric draw, so the
permutation null is simulated exactly from each run's (n, n_covered) per decile
without touching per-molecule data.

UNIT OF INDEPENDENCE: the endpoint. Runs within an endpoint share molecules,
splits and a target, so the bootstrap resamples endpoints, not runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths

RNG = np.random.default_rng(0)
N_BOOT = 2000
N_NULL = 200


def wls_slope(decile, coverage, weights) -> float:
    """Weighted least-squares slope of coverage on decile."""
    x = np.asarray(decile, dtype=float)
    y = np.asarray(coverage, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(y) & (w > 0)
    if ok.sum() < 3:
        return np.nan
    x, y, w = x[ok], y[ok], w[ok]
    xb = np.average(x, weights=w)
    yb = np.average(y, weights=w)
    den = np.sum(w * (x - xb) ** 2)
    return float(np.sum(w * (x - xb) * (y - yb)) / den) if den > 0 else np.nan


def run_slopes(df: pd.DataFrame) -> pd.DataFrame:
    """One slope per (endpoint, split, model, seed)."""
    out = []
    for key, g in df.groupby(["endpoint_id", "split", "model", "seed"]):
        g = g.sort_values("decile")
        out.append({
            "endpoint_id": key[0], "split": key[1], "model": key[2],
            "seed": key[3],
            "slope": wls_slope(g.decile, g.coverage, g.n),
            "coverage": g.n_covered.sum() / g.n.sum(),
            "n_test": int(g.n.sum()),
            "near": float(g.coverage.iloc[0]), "far": float(g.coverage.iloc[-1]),
        })
    return pd.DataFrame(out)


def null_slopes(df: pd.DataFrame, n_draws: int = N_NULL) -> np.ndarray:
    """Permutation null: random partition of covered molecules into the same bins."""
    slopes = []
    for _, g in df.groupby(["endpoint_id", "split", "model", "seed"]):
        g = g.sort_values("decile")
        sizes = g.n.to_numpy()
        total, covered = int(sizes.sum()), int(g.n_covered.sum())
        for _ in range(max(1, n_draws // 200)):
            # multivariate hypergeometric: deal `covered` successes into bins
            remaining_cov, remaining_tot, drawn = covered, total, []
            for s in sizes:
                c = RNG.hypergeometric(remaining_cov,
                                       remaining_tot - remaining_cov, int(s))
                drawn.append(c)
                remaining_cov -= c
                remaining_tot -= int(s)
            drawn = np.asarray(drawn, dtype=float)
            slopes.append(wls_slope(g.decile, drawn / sizes, sizes))
    return np.asarray(slopes, dtype=float)


def cluster_boot_ci(values, clusters, n_boot=N_BOOT, alpha=0.05):
    """Bootstrap over endpoints, the unit of independence."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    keep = np.isfinite(v)
    v, c = v[keep], c[keep]
    if len(v) < 3:
        return np.nan, np.nan
    uniq = np.unique(c)
    idx = {u: np.where(c == u)[0] for u in uniq}
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        means[b] = np.mean(np.concatenate([v[idx[u]] for u in pick]))
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def main() -> None:
    r = pd.read_csv(paths.RESULTS / "metrics" / "coverage_by_shift_decile.csv")
    r = r[(r.decile_convention == "within_split") & (r.alpha == 0.10)]
    rows = []

    print("=" * 76)
    print("H1: FITTED SLOPE OF COVERAGE ON SHIFT DECILE, nominal 0.90")
    print("=" * 76)
    print(f"{'variant':16} {'family':7} {'slope':>9} {'95% CI':>20} "
          f"{'null mean':>10} {'null 95%':>20}")
    print("-" * 76)

    for variant in ("vanilla", "mondrian_shift"):
        v = r[r.variant == variant]
        nulls = null_slopes(v)
        nlo, nhi = float(np.quantile(nulls, 0.025)), float(np.quantile(nulls, 0.975))
        for fam in ["all", "rf", "xgb", "dmpnn"]:
            sub = v if fam == "all" else v[v.model == fam]
            sl = run_slopes(sub)
            lo, hi = cluster_boot_ci(sl.slope, sl.endpoint_id)
            m = float(np.nanmean(sl.slope))
            rows.append({"variant": variant, "family": fam, "n_runs": len(sl),
                         "slope": m, "ci_lo": lo, "ci_hi": hi,
                         "null_mean": float(np.nanmean(nulls)),
                         "null_lo": nlo, "null_hi": nhi,
                         "excludes_zero": bool(hi < 0 or lo > 0),
                         "outside_null": bool(hi < nlo or lo > nhi)})
            print(f"{variant:16} {fam:7} {m:>9.5f} "
                  f"[{lo:>8.5f},{hi:>8.5f}] {np.nanmean(nulls):>10.5f} "
                  f"[{nlo:>8.5f},{nhi:>8.5f}]")

    h1 = pd.DataFrame(rows)
    h1.to_csv(paths.RESULTS / "metrics" / "h1_coverage_decay.csv", index=False)

    print("\n" + "=" * 76)
    print("NULL CONTROL: is the real slope distinguishable from permuted shift?")
    print("=" * 76)
    for _, x in h1[h1.family == "all"].iterrows():
        print(f"  {x.variant:16} real {x.slope:+.5f} "
              f"[{x.ci_lo:+.5f}, {x.ci_hi:+.5f}]   "
              f"null {x.null_mean:+.5f} [{x.null_lo:+.5f}, {x.null_hi:+.5f}]   "
              f"{'DISTINGUISHABLE' if x.outside_null else 'not distinguishable'}")
    print("\n  A permuted-shift slope near zero confirms the real slope is not a")
    print("  binning artefact. This control was in the manuscript plan and had")
    print("  not been run.")

    print("\n=== PER REGIME, vanilla ===")
    v = r[r.variant == "vanilla"]
    for sp in ["random", "scaffold", "temporal", "butina", "umap"]:
        sub = v[v.split == sp]
        if not len(sub):
            continue
        sl = run_slopes(sub)
        lo, hi = cluster_boot_ci(sl.slope, sl.endpoint_id)
        print(f"  {sp:9} slope {np.nanmean(sl.slope):+.5f} [{lo:+.5f}, {hi:+.5f}]"
              f"   coverage {sl.coverage.mean():.4f}   n_runs {len(sl)}")
    print(f"\nwrote results/metrics/h1_coverage_decay.csv")


if __name__ == "__main__":
    main()
