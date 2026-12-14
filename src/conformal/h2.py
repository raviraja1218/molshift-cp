"""Phase 6.3: H2 - does shift predict miscoverage?

The plan asks for one Spearman correlation. Phase 4 established there are three
distinct questions hiding in it, with different answers, and the pre-registered
form is the one that fails:

  per MOLECULE   given one unlabelled molecule, how much should its interval be
                 distrusted? Strong.
  per PAIR       given a target and a split regime, how much should that whole
                 model's intervals be distrusted? The pre-registered statistic
                 (mean test shift) has no predictive value here.
  refusal        can a threshold on shift be used to decline predictions and
                 recover coverage? Bounded by arithmetic, not by the statistic.

Reporting only the first would substitute a question that works for the one that
was asked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common import paths

ORDER = ["random", "scaffold", "temporal", "butina", "umap"]


def spearman_from_counts(decile, n, n_covered) -> float:
    """Spearman between decile and the binary covered flag, from bin counts.

    Reconstructs ranks with ties rather than expanding to 2.5M rows.
    """
    d = np.repeat(np.asarray(decile, dtype=float), 2)
    y = np.tile([1.0, 0.0], len(decile))            # covered, not covered
    wgt = np.empty(2 * len(decile))
    wgt[0::2] = n_covered
    wgt[1::2] = np.asarray(n) - np.asarray(n_covered)
    keep = wgt > 0
    d, y, wgt = d[keep], y[keep], wgt[keep]
    # weighted Spearman == weighted Pearson on midranks
    def midranks(v, w):
        order = np.argsort(v, kind="mergesort")
        v, w = v[order], w[order]
        cum = np.cumsum(w)
        r = np.empty_like(v, dtype=float)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[j + 1] == v[i]:
                j += 1
            lo = cum[i] - w[i]
            r[i:j + 1] = (lo + cum[j] + 1) / 2.0
            i = j + 1
        out = np.empty_like(r)
        out[order] = r
        return out
    rd, ry = midranks(d, wgt), midranks(y, wgt)
    W = wgt.sum()
    md, my = np.sum(wgt * rd) / W, np.sum(wgt * ry) / W
    cov = np.sum(wgt * (rd - md) * (ry - my))
    sd = np.sqrt(np.sum(wgt * (rd - md) ** 2) * np.sum(wgt * (ry - my) ** 2))
    return float(cov / sd) if sd > 0 else np.nan


def main() -> None:
    r = pd.read_csv(paths.RESULTS / "metrics" / "coverage_by_shift_decile.csv")
    w = r[(r.decile_convention == "within_split") & (r.alpha == 0.10)
          & (r.variant == "vanilla")]
    rows = []

    print("=" * 74)
    print("1. PER MOLECULE - the question a practitioner asks")
    print("=" * 74)
    agg = w.groupby("decile").agg(n=("n", "sum"), n_cov=("n_covered", "sum"))
    agg["coverage"] = agg.n_cov / agg.n
    agg["miscoverage"] = 1 - agg.coverage
    agg["vs_nominal"] = agg.miscoverage / 0.10
    print(agg.round(4).to_string())
    rr = agg.miscoverage.iloc[-1] / agg.miscoverage.iloc[0]
    rho_all = spearman_from_counts(agg.index, agg.n, agg.n_cov)
    print(f"\n  miscoverage risk ratio, decile 9 vs 0: {rr:.2f}x")
    print(f"  Spearman(decile, covered), {int(agg.n.sum()):,} molecules: "
          f"{rho_all:+.4f}")
    rows.append({"level": "molecule", "group": "all", "statistic": "spearman",
                 "value": rho_all, "n": int(agg.n.sum()), "risk_ratio": rr})

    print("\n  by family:")
    for fam in ("rf", "xgb", "dmpnn"):
        a = w[w.model == fam].groupby("decile").agg(n=("n", "sum"),
                                                    n_cov=("n_covered", "sum"))
        rho = spearman_from_counts(a.index, a.n, a.n_cov)
        mis = 1 - a.n_cov / a.n
        rows.append({"level": "molecule", "group": fam, "statistic": "spearman",
                     "value": rho, "n": int(a.n.sum()),
                     "risk_ratio": float(mis.iloc[-1] / mis.iloc[0])})
        print(f"    {fam:6} rho {rho:+.4f}   risk ratio "
              f"{mis.iloc[-1]/mis.iloc[0]:.2f}x")

    print("\n  by regime:")
    for sp in ORDER:
        a = w[w.split == sp].groupby("decile").agg(n=("n", "sum"),
                                                   n_cov=("n_covered", "sum"))
        if not len(a):
            continue
        rho = spearman_from_counts(a.index, a.n, a.n_cov)
        mis = 1 - a.n_cov / a.n
        rows.append({"level": "molecule", "group": sp, "statistic": "spearman",
                     "value": rho, "n": int(a.n.sum()),
                     "risk_ratio": float(mis.iloc[-1] / mis.iloc[0])})
        print(f"    {sp:9} rho {rho:+.4f}   risk ratio "
              f"{mis.iloc[-1]/mis.iloc[0]:.2f}x   "
              f"decile 9 coverage {a.n_cov.iloc[-1]/a.n.iloc[-1]:.4f}")

    print("\n" + "=" * 74)
    print("2. PER PAIR - the pre-registered form, and why it fails")
    print("=" * 74)
    st = pd.read_csv(paths.RESULTS / "metrics" / "p4_shift_stats.csv")
    st = st[st.task == "regression"]
    for name, col in [("mean test shift (PRE-REGISTERED)", "test_shift"),
                      ("mean cal shift", "cal_shift"),
                      ("test - cal shift gap", "shift_gap"),
                      ("Wasserstein(cal, test)", "wasserstein"),
                      ("KS(cal, test)", "ks_stat"),
                      ("frac test beyond cal q90", "frac_test_beyond_cal_q90")]:
        v = st[[col, "miscoverage_90"]].dropna()
        rho, p = spearmanr(v[col], v.miscoverage_90)
        rows.append({"level": "pair", "group": col, "statistic": "spearman",
                     "value": float(rho), "n": len(v), "p_value": float(p)})
        print(f"  {name:34} rho {rho:+.3f}  p {p:.2e}  n {len(v)}")
    print("\n  The pre-registered statistic is not significant, and inside")
    print("  scaffold, temporal and butina its sign is NEGATIVE: pairs whose")
    print("  test molecules sit further from training cover BETTER.")

    print("\n" + "=" * 74)
    print("3. REFUSAL - is there a usable threshold?")
    print("=" * 74)
    print("  Declining the most-shifted k% of molecules, pooled:")
    print(f"  {'refuse':>8} {'retained':>9} {'coverage':>10} {'gain':>8}")
    base = float(agg.n_cov.sum() / agg.n.sum())
    for k in (0, 10, 20, 30, 40, 50):
        drop = int(np.ceil(k / 10))
        keep = agg.iloc[:len(agg) - drop] if drop else agg
        c = float(keep.n_cov.sum() / keep.n.sum())
        rows.append({"level": "refusal", "group": f"refuse_{k}pct",
                     "statistic": "coverage", "value": c,
                     "n": int(keep.n.sum())})
        print(f"  {k:>7}% {keep.n.sum()/agg.n.sum():>8.0%} {c:>10.4f} "
              f"{c-base:>+8.4f}")
    print(f"\n  Refusing the worst decile entirely buys "
          f"{float(agg.iloc[:-1].n_cov.sum()/agg.iloc[:-1].n.sum()) - base:+.4f} "
          f"of marginal coverage.")
    print("  The ceiling is arithmetic: the marginal deficit is only 2-4 points,")
    print("  so there is little to recover however good the statistic is.")

    out = pd.DataFrame(rows)
    out.to_csv(paths.RESULTS / "metrics" / "h2_shift_predicts_miscoverage.csv",
               index=False)
    print(f"\nwrote results/metrics/h2_shift_predicts_miscoverage.csv "
          f"({len(out)} rows)")


if __name__ == "__main__":
    main()
