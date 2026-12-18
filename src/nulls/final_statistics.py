"""Phase 8.5: final statistics, confirmatory and exploratory separated.

Wilcoxon signed-rank paired across ENDPOINTS - the unit of independence used
throughout this project - with Holm-Bonferroni correction. The correction
method is written into the output file, not only into this code, because lock
condition 5 asks for exactly that.

The three tiers come from reports/preregistration_retrospective.md and are not
negotiable after the fact:

  confirmatory            hypothesis AND primary statistic fixed before the
                          data were seen. Exactly one test qualifies: H2's
                          pre-registered statistic. It failed.
  prespecified-hypothesis hypothesis named in the repository before any model
                          was trained, statistic chosen during analysis.
  exploratory             both chosen after seeing data, including H2's
                          per-molecule result - the one that worked.

Correction is applied across the confirmatory and prespecified-hypothesis
tiers together. Exploratory results carry uncorrected p-values and are never
described in confirmatory language.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.common import paths
from src.conformal.h1 import wls_slope

OUT = paths.RESULTS / "metrics" / "final_statistics.csv"
ALPHA = 0.10
CORRECTION = "holm-bonferroni"


def rank_biserial(x, y=None) -> float:
    """Effect size for a signed-rank test: r = 1 - 2*(sum of negative ranks)/T."""
    d = np.asarray(x) if y is None else np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if len(d) < 2:
        return np.nan
    r = stats.rankdata(np.abs(d))
    pos, neg = r[d > 0].sum(), r[d < 0].sum()
    return float((pos - neg) / r.sum())


def wilcoxon(a, b=None, alt="two-sided"):
    d = np.asarray(a, float) if b is None else np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < 6 or np.allclose(d, 0):
        return np.nan, np.nan, len(d)
    s, p = stats.wilcoxon(d, alternative=alt)
    return float(s), float(p), len(d)


def per_endpoint_slopes(dec, variant):
    g = dec[dec.variant == variant]
    out = {}
    for eid, gg in g.groupby("endpoint_id"):
        sl = []
        for _, run in gg.groupby(["split", "model", "seed"]):
            run = run.sort_values("decile")
            sl.append(wls_slope(run.decile, run.n_covered / run.n, run.n))
        out[eid] = float(np.nanmean(sl))
    return pd.Series(out, name=variant)


def per_endpoint_spread(dec, variant):
    g = dec[dec.variant == variant].groupby(["endpoint_id", "decile"])[["n", "n_covered"]].sum()
    g["cvg"] = g.n_covered / g.n          # NOT "cov": DataFrame.cov shadows it
    w = g["cvg"].unstack("decile")
    return (w[0] - w[9]).rename(variant)


def main() -> None:
    dec = pd.read_csv(paths.RESULTS / "metrics" / "coverage_by_shift_decile.csv")
    dec = dec[(dec.decile_convention == "within_split") & (dec.alpha == ALPHA)]
    from src.conformal.h3 import weighted_deciles
    w = weighted_deciles()
    dec = pd.concat([dec, w[w.alpha == ALPHA][dec.columns]], ignore_index=True)

    rows = []

    # --- CONFIRMATORY: the one statistic fixed before the data -----------
    h2 = pd.read_csv(paths.RESULTS / "metrics" / "h2_shift_predicts_miscoverage.csv")
    # the pre-registered form: endpoint-PAIR level, mean TEST SHIFT against
    # marginal miscoverage. The `statistic` column holds the test name
    # ("spearman"); the quantity is in `group`.
    pre = h2[(h2.level == "pair") & (h2.group == "test_shift")]
    assert len(pre) == 1, f"expected one pre-registered row, found {len(pre)}"
    r0 = pre.iloc[0]
    rho, p2, n2 = float(r0.value), float(r0.p_value), int(r0.n)
    rows.append({"id": "C1", "tier": "confirmatory", "hypothesis": "H2",
                 "comparison": "endpoint-level Spearman: mean test shift vs "
                               "marginal miscoverage",
                 "test": "spearman", "n": n2,
                 "statistic": rho, "effect_size": rho, "p_raw": p2,
                 "direction": "pre-registered; FAILED"})

    # --- PRESPECIFIED HYPOTHESIS ----------------------------------------
    sl = per_endpoint_slopes(dec, "vanilla")
    s, p, n = wilcoxon(sl.to_numpy(), alt="less")
    rows.append({"id": "P1", "tier": "prespecified-hypothesis", "hypothesis": "H1",
                 "comparison": "coverage-vs-shift slope below zero, per endpoint",
                 "test": "wilcoxon signed-rank (one-sample)", "n": n,
                 "statistic": s, "effect_size": rank_biserial(sl.to_numpy()),
                 "p_raw": p, "direction": f"median slope {np.nanmedian(sl):+.5f}"})

    # distance from zero is the quantity H3 is about: a repair drives the
    # conditional spread toward 0, and overshooting past it is not a repair.
    van = per_endpoint_spread(dec, "vanilla")
    for i, (variant, label) in enumerate(
            [("mondrian_shift", "Mondrian"), ("weighted", "weighted"),
             ("shift_k5", "normalised (shift)"), ("guo_sim", "normalised (Guo)")], start=2):
        v = per_endpoint_spread(dec, variant)
        j = pd.concat([van, v], axis=1).dropna().abs()
        s, p, n = wilcoxon(j[variant].to_numpy(), j["vanilla"].to_numpy())
        rows.append({"id": f"P{i}", "tier": "prespecified-hypothesis", "hypothesis": "H3",
                     "comparison": f"{label}: |conditional spread| vs vanilla, per endpoint",
                     "test": "wilcoxon signed-rank (paired)", "n": n, "statistic": s,
                     "effect_size": rank_biserial(j[variant], j["vanilla"]),
                     "p_raw": p,
                     "direction": f"median {np.nanmedian(j[variant] - j['vanilla']):+.4f}"})

    h4 = pd.read_csv(paths.RESULTS / "metrics" / "h4_scale_vs_calibration.csv")
    h4 = h4[h4.seed.isin([0, 1, 2])]
    shared = set.intersection(*[set(g.endpoint_id) for _, g in h4.groupby("model")])
    h4 = h4[h4.endpoint_id.isin(shared)]
    base = (h4[h4.model.isin(["rf", "xgb", "dmpnn"])]
            .groupby("endpoint_id")["coverage_0.10"].mean())
    for i, lm in enumerate(["chemberta", "molformer"], start=6):
        a = h4[h4.model == lm].groupby("endpoint_id")["coverage_0.10"].mean()
        j = pd.concat([a.rename("lm"), base.rename("base")], axis=1).dropna()
        s, p, n = wilcoxon(j.lm.to_numpy(), j.base.to_numpy())
        rows.append({"id": f"P{i}", "tier": "prespecified-hypothesis", "hypothesis": "H4",
                     "comparison": f"{lm} coverage vs classical mean, per endpoint",
                     "test": "wilcoxon signed-rank (paired)", "n": n, "statistic": s,
                     "effect_size": rank_biserial(j.lm, j.base), "p_raw": p,
                     "direction": f"median {np.nanmedian(j.lm - j.base):+.5f}"})

    # --- EXPLORATORY ------------------------------------------------------
    pooled = dec[dec.variant == "vanilla"].groupby("decile")[["n", "n_covered"]].sum()
    pooled["cvg"] = pooled.n_covered / pooled.n
    rows.append({"id": "E1", "tier": "exploratory", "hypothesis": "H2",
                 "comparison": "per-molecule miscoverage risk, decile 9 vs decile 0",
                 "test": "risk ratio (descriptive)", "n": int(pooled.n.sum()),
                 "statistic": float((1 - pooled["cvg"].iloc[9]) / (1 - pooled["cvg"].iloc[0])),
                 "effect_size": float((1 - pooled["cvg"].iloc[9]) / (1 - pooled["cvg"].iloc[0])),
                 "p_raw": np.nan,
                 "direction": "chosen AFTER the pre-registered form failed"})

    t = pd.DataFrame(rows)

    # --- Holm-Bonferroni over the corrected tiers ------------------------
    mask = t.tier.isin(["confirmatory", "prespecified-hypothesis"]) & t.p_raw.notna()
    fam = t[mask].sort_values("p_raw")
    m = len(fam)
    adj, running = [], 0.0
    for rank, (_, r) in enumerate(fam.iterrows()):
        v = min(1.0, (m - rank) * r.p_raw)
        running = max(running, v)
        adj.append(running)
    t.loc[fam.index, "p_corrected"] = adj
    t["correction"] = np.where(mask, CORRECTION, "none (exploratory)")
    t["family_size"] = np.where(mask, m, np.nan)
    t["significant_at_0.05"] = t.p_corrected < 0.05
    t.to_csv(OUT, index=False)

    print(f"=== FINAL STATISTICS: {len(t)} comparisons, "
          f"family of {m} corrected by {CORRECTION} ===\n")
    show = ["id", "tier", "hypothesis", "n", "effect_size", "p_raw",
            "p_corrected", "significant_at_0.05"]
    print(t[show].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\n  comparisons by tier:")
    print(t.tier.value_counts().to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
