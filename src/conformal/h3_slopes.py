"""Phase 6.5: the H1 coverage-vs-shift slope for every repair variant.

Step 6.2 fitted the slope for vanilla and Mondrian only. H3 asks whether a
repair flattens the curve, which is the same measurement applied to each
variant, so all five are fitted here on identical within-split deciles and
against the same exact permutation null (multivariate hypergeometric over the
observed bin sizes). Confidence intervals bootstrap over ENDPOINTS, the unit of
independence - 39 endpoints, not 2,790 runs.

A slope inside the null band means the curve is indistinguishable from one with
no shift dependence at all. That, not a smaller marginal gap, is what H3 should
mean by repair.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal.h1 import cluster_boot_ci, null_slopes, run_slopes
from src.conformal.h3 import weighted_deciles

ALPHA = 0.10
OUT = paths.RESULTS / "metrics" / "h3_slopes.csv"


def main() -> None:
    dec = pd.read_csv(paths.RESULTS / "metrics" / "coverage_by_shift_decile.csv")
    dec = dec[(dec.decile_convention == "within_split") & (dec.alpha == ALPHA)]
    w = weighted_deciles()
    w = w[w.alpha == ALPHA][dec.columns]
    dec = pd.concat([dec, w], ignore_index=True)

    rows = []
    for variant in ("vanilla", "weighted", "mondrian_shift", "shift_k5", "guo_sim"):
        g = dec[dec.variant == variant]
        if g.empty:
            continue
        s = run_slopes(g)
        lo, hi = cluster_boot_ci(s.slope, s.endpoint_id)
        nul = null_slopes(g)
        nlo, nhi = float(np.quantile(nul, 0.025)), float(np.quantile(nul, 0.975))
        slope = float(np.nanmean(s.slope))
        rows.append({
            "variant": variant, "n_runs": len(s), "n_endpoints": s.endpoint_id.nunique(),
            "slope": slope, "ci_lo": lo, "ci_hi": hi,
            "null_mean": float(np.nanmean(nul)), "null_lo": nlo, "null_hi": nhi,
            "excludes_zero": bool(lo > 0 or hi < 0),
            "outside_null": bool(hi < nlo or lo > nhi),
            "near_decile0": float(np.nanmean(s.near)),
            "far_decile9": float(np.nanmean(s.far)),
        })
        print(f"  {variant:15s} slope {slope:+.5f} [{lo:+.5f}, {hi:+.5f}]  "
              f"null [{nlo:+.5f}, {nhi:+.5f}]  "
              f"{'INSIDE NULL' if not (hi < nlo or lo > nhi) else 'distinguishable'}",
              flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False)

    # ens_sd has no endpoint_id in the Phase 5 artefact, so it gets a pooled
    # spread rather than per-run slopes; provenance stated in the lock report.
    p = pd.read_parquet(paths.RESULTS / "metrics" / "p5_conditional_by_estimator.parquet")
    pool = p.groupby("decile")[["vanilla", "ens_sd", "shift_k5", "guo_sim"]].mean()
    print("\n=== pooled conditional coverage by decile (Phase 5.3 artefact) ===")
    print(pool.round(4).to_string())
    print("\nspread (decile 0 - decile 9):")
    for c in pool.columns:
        print(f"  {c:10s} {pool[c].iloc[0] - pool[c].iloc[-1]:+.4f}")
    print(f"\n  cross-check: vanilla spread here must match the H3 table's "
          f"pooled +0.1656 at alpha=0.10")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
