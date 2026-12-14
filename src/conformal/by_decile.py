"""Phase 6.1: coverage joined to per-molecule shift, binned into deciles.

Reported POOLED and PER ENDPOINT, with the molecule count in every bin - lock
condition 1 requires sparse bins to be visible, and per-endpoint bins are small:
a 400-molecule test partition gives 40 per decile.

Runs at seed level. Phase 4's analysis pooled over seeds, which cannot support
the across-seed confidence intervals lock condition 2 of step 6.2 requires.

Both decile conventions are carried. `decile_within_split` ranks a molecule
against the other test molecules of its own pair, so decile 9 under random is
far closer to training in absolute terms than decile 9 under umap.
`decile_global` uses the Phase 3 global edges, which are comparable across
regimes. The two answer different questions and the plan's H1 regresses on the
continuous shift, so both are kept rather than one chosen here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal import core as C
from src.conformal.difficulty import GUO_FLOOR, SIGMA_FLOOR
from src.conformal.mondrian import (MAX_REGIONS, MIN_PER_REGION, assign_regions,
                                    mondrian)

OUT = paths.RESULTS / "metrics" / "coverage_by_shift_decile.csv"
VARIANTS = ("vanilla", "shift_k5", "guo_sim", "mondrian_shift")


def shift_for(eid: str, split: str) -> pd.DataFrame:
    t = pd.read_parquet(paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
                        columns=["row_index", "shift_k5", "max_sim_to_train",
                                 "decile_within_split", "decile_global"])
    c = pd.read_parquet(paths.RESULTS / "shift_cal" /
                        f"{eid}__{split}__cal_shift.parquet",
                        columns=["row_index", "shift_k5", "max_sim_to_train"])
    t["partition"], c["partition"] = "test", "cal"
    c["decile_within_split"], c["decile_global"] = -1, -1
    return pd.concat([c, t], ignore_index=True)


def main() -> None:
    rows, cache = [], {}
    files = [f for f in sorted((paths.RESULTS / "predictions")
                               .glob("*__predictions.parquet"))
             if "dmpnn_ens" not in f.name]

    for i, f in enumerate(files):
        p = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "task", "partition", "row_index",
                                        "y_true", "y_pred", "censored"])
        if p.task.iloc[0] != "regression":
            continue
        eid, split = p.endpoint_id.iloc[0], p.split.iloc[0]
        key = (eid, split)
        if key not in cache:
            cache.clear()
            cache[key] = shift_for(eid, split)
        d = p[p.censored == 0].merge(cache[key], on=["row_index", "partition"],
                                     how="inner")
        cal, test = d[d.partition == "cal"], d[d.partition == "test"]
        if len(cal) < MIN_PER_REGION * 2 or len(test) < 20:
            continue

        err_c = np.abs(cal.y_true.to_numpy() - cal.y_pred.to_numpy())
        err_t = np.abs(test.y_true.to_numpy() - test.y_pred.to_numpy())
        sig = {
            "vanilla": (np.ones(len(cal)), np.ones(len(test))),
            "shift_k5": (np.maximum(SIGMA_FLOOR, cal.shift_k5.to_numpy()),
                         np.maximum(SIGMA_FLOOR, test.shift_k5.to_numpy())),
            "guo_sim": (np.maximum(GUO_FLOOR, 1 - cal.max_sim_to_train.to_numpy()),
                        np.maximum(GUO_FLOOR, 1 - test.max_sim_to_train.to_numpy())),
        }
        n_reg = int(min(MAX_REGIONS, len(cal) // MIN_PER_REGION))
        cr, tr, _ = assign_regions(cal.shift_k5.to_numpy(),
                                   test.shift_k5.to_numpy(), n_reg)
        dw = test.decile_within_split.to_numpy()
        dg = test.decile_global.to_numpy()
        base = {"endpoint_id": eid, "split": split, "model": p.model.iloc[0],
                "seed": int(p.seed.iloc[0])}

        for a in C.ALPHAS:
            covered = {}
            for name, (sc, st) in sig.items():
                q = C.threshold(err_c / sc, a)
                covered[name] = (err_t / st <= q)
            covered["mondrian_shift"] = mondrian(err_c, cr, err_t, tr, a,
                                                 n_reg)["covered"]
            for name in VARIANTS:
                cv = covered[name]
                for conv, dec in (("within_split", dw), ("global", dg)):
                    g = pd.DataFrame({"decile": dec,
                                      "is_covered": cv.astype(np.int8)})
                    agg = g.groupby("decile")["is_covered"].agg(["size", "sum"])
                    for decile, (n, s) in agg.iterrows():
                        rows.append({**base, "variant": name, "alpha": a,
                                     "decile_convention": conv,
                                     "decile": int(decile), "n": int(n),
                                     "n_covered": int(s),
                                     "coverage": float(s) / int(n)})
        if (i + 1) % 400 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(OUT, index=False)
    print(f"\nrows: {len(r):,}  ->  {OUT.relative_to(paths.RESULTS.parent)}")
    print(f"runs: {r.groupby(['endpoint_id','split','model','seed']).ngroups}  "
          f"endpoints: {r.endpoint_id.nunique()}")

    w = r[(r.decile_convention == "within_split") & (r.alpha == 0.10)]
    print("\n=== POOLED: coverage by decile, nominal 0.90 ===")
    pooled = (w.groupby(["variant", "decile"])
               .apply(lambda g: g.n_covered.sum() / g.n.sum(), include_groups=False)
               .unstack(0)[list(VARIANTS)])
    print(pooled.round(4).to_string())

    print("\n=== MOLECULES PER DECILE (lock condition 1: sparse bins visible) ===")
    nb = w[w.variant == "vanilla"].groupby("decile").n.agg(["sum", "min", "median"])
    nb.columns = ["pooled", "min_per_run", "median_per_run"]
    print(nb.to_string())

    print("\n=== PER-ENDPOINT: how sparse do the bins get? ===")
    pe = (w[w.variant == "vanilla"].groupby(["endpoint_id", "split", "decile"]).n
           .sum().reset_index())
    print(f"  endpoint-split-decile cells: {len(pe):,}")
    print(f"  cells with fewer than 40 molecules: {int((pe.n < 40).sum())} "
          f"({(pe.n < 40).mean():.1%})")
    print(f"  cells with fewer than 20: {int((pe.n < 20).sum())} "
          f"({(pe.n < 20).mean():.1%})")
    print(f"  smallest cell: {int(pe.n.min())} molecules")

    print("\n=== PER MODEL FAMILY, vanilla, nominal 0.90 ===")
    fam = (w[w.variant == "vanilla"].groupby(["model", "decile"])
            .apply(lambda g: g.n_covered.sum() / g.n.sum(), include_groups=False)
            .unstack(0))
    print(fam.round(4).to_string())


if __name__ == "__main__":
    main()
