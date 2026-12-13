"""Phase 4.3g: is the decile effect real within pairs, or pooled heterogeneity?

4.3f found coverage falling 0.947 -> 0.787 across per-molecule shift deciles,
pooled over endpoints. Pooling can manufacture a trend: if high-shift deciles
are filled disproportionately by endpoints that are simply harder, the slope is
between-endpoint heterogeneity and not a per-molecule effect at all.

Tests the slope WITHIN each endpoint-split pair, across three nominal levels,
and separately per model family.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common import paths

ORDER = ["random", "scaffold", "temporal", "butina", "umap"]
ALPHAS = (0.20, 0.10, 0.05)


def main() -> None:
    cache, parts = {}, []
    files = sorted((paths.RESULTS / "residuals").glob("*__residuals.parquet"))
    for i, f in enumerate(files):
        d = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "partition", "row_index", "abs_residual",
                                        "censored", "score_kind"])
        if d.score_kind.iloc[0] != "signed_error":
            continue
        d = d[d.censored == 0]
        eid, split = d.endpoint_id.iloc[0], d.split.iloc[0]
        cal = d.abs_residual[d.partition == "cal"].to_numpy()
        test = d[d.partition == "test"]
        if len(cal) == 0 or len(test) == 0:
            continue
        key = (eid, split)
        if key not in cache:
            cache.clear()
            cache[key] = pd.read_parquet(
                paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
                columns=["row_index", "shift_k5", "decile_within_split"])
        m = test.merge(cache[key], on="row_index", how="inner")
        rec = m[["endpoint_id", "split", "model", "seed", "shift_k5",
                 "decile_within_split"]].copy()
        for a in ALPHAS:
            lvl = np.ceil((len(cal) + 1) * (1 - a)) / len(cal)
            thr = np.inf if lvl > 1 else float(np.quantile(cal, lvl, method="higher"))
            rec[f"cov{int((1-a)*100)}"] = (m.abs_residual <= thr).astype(np.int8)
        parts.append(rec)
        if (i + 1) % 600 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    mol = pd.concat(parts, ignore_index=True)
    print(f"\npooled molecules: {len(mol):,}\n")

    print("=" * 76)
    print("WITHIN-PAIR SLOPE: is the trend there inside single endpoint-splits?")
    print("=" * 76)
    rows = []
    for (eid, split), g in mol.groupby(["endpoint_id", "split"]):
        per_dec = g.groupby("decile_within_split").cov90.mean()
        if len(per_dec) < 5:
            continue
        rho = spearmanr(per_dec.index, per_dec.values).statistic
        rows.append({"endpoint_id": eid, "split": split, "rho": rho,
                     "near": float(per_dec.iloc[0]), "far": float(per_dec.iloc[-1]),
                     "near_far_drop": float(per_dec.iloc[0] - per_dec.iloc[-1])})
    sl = pd.DataFrame(rows)
    print(f"  pairs tested            : {len(sl)}")
    print(f"  negative slope (decline): {int((sl.rho < 0).sum())} / {len(sl)} "
          f"({(sl.rho < 0).mean():.1%})")
    print(f"  rho <= -0.6             : {int((sl.rho <= -0.6).sum())} / {len(sl)}")
    print(f"  median within-pair rho  : {sl.rho.median():+.3f}")
    print(f"  median near-far drop    : {sl['near_far_drop'].median():+.4f}")
    print(f"\n  by regime:")
    print(sl.groupby("split").agg(n=("rho", "size"), median_rho=("rho", "median"),
                                  median_drop=("near_far_drop", "median"),
                                  frac_declining=("rho", lambda x: (x < 0).mean()))
          .reindex([o for o in ORDER if o in sl.split.unique()]).round(4).to_string())

    print("\n" + "=" * 76)
    print("ACROSS NOMINAL LEVELS (pooled, by decile)")
    print("=" * 76)
    tab = mol.groupby("decile_within_split")[["cov80", "cov90", "cov95"]].mean()
    tab.columns = ["nominal 0.80", "nominal 0.90", "nominal 0.95"]
    print(tab.round(4).to_string())
    for c, nom in zip(tab.columns, (0.80, 0.90, 0.95)):
        print(f"  {c}: {tab[c].iloc[0]:.4f} -> {tab[c].iloc[-1]:.4f}  "
              f"(spread {tab[c].iloc[0]-tab[c].iloc[-1]:+.4f}, "
              f"far-end deficit {nom - tab[c].iloc[-1]:+.4f})")

    print("\n" + "=" * 76)
    print("BY MODEL FAMILY - same phenomenon in both?")
    print("=" * 76)
    fam = mol.pivot_table(index="decile_within_split", columns="model",
                          values="cov90", aggfunc="mean")
    print(fam.round(4).to_string())

    print("\n" + "=" * 76)
    print("RELIABILITY DISCLOSURE: true coverage of an interval sold as 0.90")
    print("=" * 76)
    print(f"{'decile':>7} {'coverage':>10} {'error rate':>12} {'vs nominal':>12}")
    print("-" * 76)
    for dec, cov in mol.groupby("decile_within_split").cov90.mean().items():
        print(f"{dec:>7} {cov:>10.4f} {1-cov:>12.4f} {(1-cov)/0.10:>11.2f}x")

    sl.to_csv(paths.RESULTS / "metrics" / "p4_within_pair_slopes.csv", index=False)
    print(f"\nwrote results/metrics/p4_within_pair_slopes.csv")


if __name__ == "__main__":
    main()
