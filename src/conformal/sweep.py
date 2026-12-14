"""Phase 5.5: coverage and efficiency for every cell in the inventory.

Runs PER SEED, not on the ensemble mean. Phase 6's lock condition 3 requires
confidence intervals over at least five seeds, which cannot be computed from
ensemble-level cells, so every variant that does not structurally need the
ensemble is evaluated per seed:

  vanilla         per seed
  shift_k5        per seed   (sigma from the frozen Phase 3 shift values)
  guo_sim         per seed   (sigma = max(0.15, 1 - max Tanimoto similarity))
  mondrian_shift  per seed   (regions from the CALIBRATION shift distribution)
  ens_sd          ENSEMBLE ONLY - the spread of five seeds cannot normalise one
                  of those same seeds. Documented, not silently mixed in.

Classification cells come from the class-conditional arm, which is already per
seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal import core as C
from src.conformal.difficulty import GUO_FLOOR, SIGMA_FLOOR
from src.conformal.mondrian import (MAX_REGIONS, MIN_PER_REGION, assign_regions,
                                    mondrian)

RAW_SCALE = ("vdss_lombardo", "half_life_obach")


def shift_for(eid: str, split: str) -> pd.DataFrame:
    t = pd.read_parquet(paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
                        columns=["row_index", "shift_k5", "max_sim_to_train"])
    c = pd.read_parquet(paths.RESULTS / "shift_cal" /
                        f"{eid}__{split}__cal_shift.parquet",
                        columns=["row_index", "shift_k5", "max_sim_to_train"])
    t["partition"], c["partition"] = "test", "cal"
    return pd.concat([c, t], ignore_index=True)


def _metrics(covered, width) -> dict:
    return {"coverage": float(covered.mean()) if covered.size else np.nan,
            "mean_width": float(np.mean(width)) if width.size else np.nan,
            "median_width": float(np.median(width)) if width.size else np.nan,
            "n_infinite_width": int(np.isinf(width).sum()),
            "n_zero_width": int((width == 0).sum())}


def main() -> None:
    rows, cache = [], {}
    files = sorted((paths.RESULTS / "predictions").glob("*__predictions.parquet"))
    files = [f for f in files if "dmpnn_ens" not in f.name]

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
        base = {"endpoint_id": eid, "split": split, "model": p.model.iloc[0],
                "seed": int(p.seed.iloc[0]), "task": "regression",
                "n_cal": len(cal), "n_test": len(test),
                "raw_scale": eid in RAW_SCALE}

        for name, (sc, st) in sig.items():
            for a in C.ALPHAS:
                q = C.threshold(err_c / sc, a)
                rows.append({**base, "variant": name, "alpha": a,
                             "threshold": q, "n_regions": 1,
                             **_metrics(err_t / st <= q, 2.0 * q * st)})

        n_reg = int(min(MAX_REGIONS, len(cal) // MIN_PER_REGION))
        cr, tr, _ = assign_regions(cal.shift_k5.to_numpy(),
                                   test.shift_k5.to_numpy(), n_reg)
        for a in C.ALPHAS:
            m = mondrian(err_c, cr, err_t, tr, a, n_reg)
            rows.append({**base, "variant": "mondrian_shift", "alpha": a,
                         "threshold": m["q_global"], "n_regions": n_reg,
                         **_metrics(m["covered"], 2.0 * m["q_test"])})
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    reg = pd.DataFrame(rows)

    # ens_sd stays at ensemble level; mark it so the seed column is never faked
    ens = pd.read_csv(paths.RESULTS / "conformal" / "normalised_thresholds.csv")
    ens = ens[ens.estimator == "ens_sd"].rename(columns={"estimator": "variant"})
    ens["seed"] = -1
    ens["task"], ens["n_regions"] = "regression", 1
    ens["raw_scale"] = ens.endpoint_id.isin(RAW_SCALE)

    cls = pd.read_csv(paths.RESULTS / "conformal" / "classification_sets.csv")
    cls["task"], cls["n_regions"], cls["raw_scale"] = "classification", 1, False
    cls["mean_width"] = cls.mean_set_size
    cls["median_width"] = cls.mean_set_size
    cls["n_infinite_width"] = 0
    cls["n_zero_width"] = (cls.empty_rate > 0).astype(int)

    keep = ["endpoint_id", "split", "model", "seed", "task", "variant", "alpha",
            "n_cal", "n_test", "n_regions", "raw_scale", "coverage",
            "mean_width", "median_width", "n_infinite_width", "n_zero_width"]
    allc = pd.concat([reg[keep], ens.reindex(columns=keep),
                      cls.reindex(columns=keep)], ignore_index=True)

    allc[[c for c in keep if c not in ("mean_width", "median_width",
                                       "n_infinite_width", "n_zero_width")]
         ].to_csv(paths.RESULTS / "conformal" / "coverage.csv", index=False)
    allc[["endpoint_id", "split", "model", "seed", "task", "variant", "alpha",
          "raw_scale", "mean_width", "median_width", "n_infinite_width",
          "n_zero_width"]].to_csv(paths.RESULTS / "conformal" / "efficiency.csv",
                                 index=False)

    print(f"\ncells: {len(allc):,}")
    print(allc.groupby(["task", "variant"]).size().rename("cells").to_string())
    print(f"\nper-seed regression cells: "
          f"{int(((allc.task=='regression') & (allc.seed >= 0)).sum()):,}")
    print(f"ensemble-only cells (seed = -1): {int((allc.seed == -1).sum()):,}")
    print(f"\nnulls in coverage : {int(allc.coverage.isna().sum())}")
    print(f"infinite widths   : {int(allc.n_infinite_width.sum())}")
    print(f"zero widths       : {int(allc.n_zero_width.sum())}")

    print("\n=== COVERAGE AT 0.90, regression, by variant and regime ===")
    s = allc[(allc.alpha == 0.10) & (allc.task == "regression")]
    print(s.pivot_table(index="split", columns="variant", values="coverage",
                        aggfunc="mean").reindex(
        ["random", "scaffold", "temporal", "butina", "umap"]).round(4).to_string())
    print("\n=== LOCK CONDITION 1 SHAPE: random splits, all variants ===")
    rnd = s[s.split == "random"]
    for a in C.ALPHAS:
        sub = allc[(allc.alpha == a) & (allc.task == "regression")
                   & (allc.split == "random")]
        mc = float(np.sqrt((1-a)*a / sub.n_test.mean()))
        g = sub.groupby("variant").coverage.mean()
        flags = {k: ("PASS" if abs(v - (1-a)) < 2*mc else "CHECK")
                 for k, v in g.items()}
        print(f"  nominal {1-a:.2f} (2 MC = {2*mc:.4f}): "
              + "  ".join(f"{k} {v:.4f} {flags[k]}" for k, v in g.items()))
    print(f"\nwrote results/conformal/coverage.csv and efficiency.csv")


if __name__ == "__main__":
    main()
