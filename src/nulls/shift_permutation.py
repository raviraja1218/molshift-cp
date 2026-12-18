"""Phase 8.2: shift-decile permutation null control.

The objection this answers: the coverage-versus-shift slope could be an artefact
of the decile binning rather than evidence about shift.

The test permutes the decile LABELS attached to each run's ten bins, leaving
every bin's (n, n_covered) exactly as observed, and refits the slope. The
binning procedure, the bin sizes and the coverage within each bin are all
preserved; only the ORDERING is destroyed. If the slope were manufactured by
binning, it would survive that. If it comes from shift, it must collapse.

This is deliberately a different null from the Phase 6 one, which dealt covered
molecules into fixed bins under a multivariate hypergeometric. That assumes
independence within a bin; this assumes nothing, because it reuses the observed
bins untouched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal.h1 import wls_slope

OUT = paths.RESULTS / "metrics" / "null_shift_permutation.csv"
ALPHA = 0.10
N_PERM = 200
RNG = np.random.default_rng(0)
PHASE6_NULL = (-0.00827, 0.00879)
PHASE6_OBSERVED = -0.01511


def main() -> None:
    dec = pd.read_csv(paths.RESULTS / "metrics" / "coverage_by_shift_decile.csv")
    dec = dec[(dec.decile_convention == "within_split") & (dec.alpha == ALPHA)
              & (dec.variant == "vanilla")]
    runs = list(dec.groupby(["endpoint_id", "split", "model", "seed"]))
    print(f"  {len(runs)} runs, {N_PERM} permutations each", flush=True)

    obs, perm_means, rows = [], [], []
    for (eid, split, model, seed), g in runs:
        g = g.sort_values("decile")
        n = g.n.to_numpy(float)
        cov = (g.n_covered / g.n).to_numpy(float)
        dcl = g.decile.to_numpy(float)
        s_obs = wls_slope(dcl, cov, n)
        obs.append(s_obs)
        ps = np.empty(N_PERM)
        for b in range(N_PERM):
            p = RNG.permutation(len(dcl))
            ps[b] = wls_slope(dcl, cov[p], n[p])
        perm_means.append(float(np.nanmean(ps)))
        rows.append({"endpoint_id": eid, "split": split, "model": model,
                     "seed": seed, "slope_observed": s_obs,
                     "slope_permuted_mean": float(np.nanmean(ps)),
                     "slope_permuted_sd": float(np.nanstd(ps)),
                     "perm_lo": float(np.nanquantile(ps, 0.025)),
                     "perm_hi": float(np.nanquantile(ps, 0.975))})
    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False)

    o = np.nanmean(obs)
    p = np.nanmean(perm_means)
    plo = float(np.nanquantile(t.slope_permuted_mean, 0.025))
    phi = float(np.nanquantile(t.slope_permuted_mean, 0.975))
    print(f"\n=== SHIFT-DECILE PERMUTATION, nominal {1-ALPHA:.2f} ===")
    print(f"  observed slope, pooled over {len(t):,} runs : {o:+.5f}")
    print(f"  permuted slope, pooled                     : {p:+.5f}")
    print(f"  permuted 95% range across runs             : [{plo:+.5f}, {phi:+.5f}]")
    print(f"  Phase 6 permutation null band              : "
          f"[{PHASE6_NULL[0]:+.5f}, {PHASE6_NULL[1]:+.5f}]")
    print(f"  Phase 6 observed slope                     : {PHASE6_OBSERVED:+.5f}")

    c1 = plo <= 0 <= phi
    c2 = PHASE6_NULL[0] <= p <= PHASE6_NULL[1]
    c3 = not (PHASE6_NULL[0] <= o <= PHASE6_NULL[1])
    print(f"\n  permuted slope's range contains zero          : {'PASS' if c1 else 'FAIL'}")
    print(f"  permuted slope inside the Phase 6 null band   : {'PASS' if c2 else 'FAIL'}")
    print(f"  observed slope OUTSIDE that band              : {'PASS' if c3 else 'FAIL'}")
    print(f"\n  8.2 VERDICT: {'PASS' if (c1 and c2 and c3) else 'FAIL'}")
    print(f"\n  collapse factor: {abs(o / p):.1f}x" if p else "")
    print("\n  by split:")
    print(t.groupby("split")[["slope_observed", "slope_permuted_mean"]]
           .mean().round(5).to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
