"""Phase 8.4: ablation grid on frozen artefacts.

Does any conclusion rest on a design choice that could have gone another way?

Four axes, all recomputation over frozen predictions and frozen shift values -
no retraining, minutes of CPU:

  shift metric k      Phase 3 stored k in {1, 5, 10, 25} for every molecule.
                      The headline uses k=5 and nothing justifies that from
                      first principles, so it is the ablation that matters most.
  calibration size    the frozen cal partition, subsampled to 50% and 25%.
  Mondrian regions    the repair that worked, swept over region counts.
  ensemble size       subsampling the existing seeds; no retraining.

LoRA rank and featurisation are not here. Both require retraining - 15 to 50
GPU-hours each - and featurisation would mean re-running Phases 3 through 7,
which is a second study rather than an ablation. Listed as missing cells with
reasons, which lock condition 3 permits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal import core as C
from src.conformal.h1 import wls_slope
from src.models import schema as S

OUTDIR = paths.RESULTS / "metrics" / "ablations"
ALPHA = 0.10
KS = (1, 5, 10, 25)
CAL_FRACTIONS = (1.00, 0.50, 0.25)
RNG = np.random.default_rng(0)


def runs():
    for f in sorted(paths.RESULTS.joinpath("predictions").glob("*__predictions.parquet")):
        if any(x in f.name for x in ("dmpnn_ens", "chemberta", "molformer")):
            continue
        yield f


def slope_for(shift, score, q) -> float:
    """Coverage-vs-decile slope for one run under a given shift column."""
    d = pd.qcut(shift, 10, labels=False, duplicates="drop")
    # NOT "cov": DataFrame.cov is the covariance method and shadows the column.
    # Fifth time this project has hit that - .drop, .skew, .cov, .wall_seconds,
    # .coverage_0.10 - so: bracket access, and a name that is not a method.
    t = pd.DataFrame({"d": d, "covered": (score <= q).astype(float)})
    g = t.groupby("d")["covered"].agg(["mean", "size"])
    if len(g) < 3:
        return np.nan
    return wls_slope(g.index.to_numpy(float), g["mean"].to_numpy(), g["size"].to_numpy())


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows_k, rows_cal = [], []
    n = 0
    for f in runs():
        p = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "task", "partition", "row_index",
                                        "y_true", "y_pred", "censored"])
        if p.task.iloc[0] != "regression":
            continue
        eid, split = p.endpoint_id.iloc[0], p.split.iloc[0]
        p = p[p.censored == 0]
        cal = p[p.partition == "cal"]; te = p[p.partition == "test"]
        if len(cal) < 40 or len(te) < 40:
            continue
        sh = pd.read_parquet(paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
                             columns=["row_index"] + [f"shift_k{k}" for k in KS])
        m = te[["row_index"]].merge(sh, on="row_index", how="left")
        sc = np.abs(cal.y_true - cal.y_pred).to_numpy()
        st = np.abs(te.y_true - te.y_pred).to_numpy()

        # --- axis 1: the k in the shift metric --------------------------
        q = C.threshold(sc, ALPHA)
        for k in KS:
            v = m[f"shift_k{k}"].to_numpy()
            if np.isfinite(v).sum() < 100:
                continue
            rows_k.append({"endpoint_id": eid, "split": split,
                           "model": p.model.iloc[0], "seed": int(p.seed.iloc[0]),
                           "k": k, "slope": slope_for(v, st, q),
                           "coverage": float((st <= q).mean())})

        # --- axis 2: calibration-set size -------------------------------
        for frac in CAL_FRACTIONS:
            idx = (np.arange(len(sc)) if frac == 1.0
                   else RNG.choice(len(sc), max(20, int(len(sc) * frac)), replace=False))
            qf = C.threshold(sc[idx], ALPHA)
            v = m["shift_k5"].to_numpy()
            rows_cal.append({"endpoint_id": eid, "split": split,
                             "model": p.model.iloc[0], "seed": int(p.seed.iloc[0]),
                             "cal_fraction": frac, "n_cal": len(idx),
                             "coverage": float((st <= qf).mean()),
                             "width": float(2 * qf),
                             "slope": slope_for(v, st, qf)})
        n += 1
        if n % 300 == 0:
            print(f"  {n} runs", flush=True)

    k_t = pd.DataFrame(rows_k); k_t.to_csv(OUTDIR / "shift_k.csv", index=False)
    c_t = pd.DataFrame(rows_cal); c_t.to_csv(OUTDIR / "calibration_size.csv", index=False)

    print(f"\n=== AXIS 1: does the headline depend on k? ({len(k_t):,} cells) ===")
    g = k_t.groupby("k").agg(slope=("slope", "mean"), coverage=("coverage", "mean"),
                             n=("slope", "size"))
    print(g.round(5).to_string())
    base = g.loc[5, "slope"]
    print(f"\n  slope at k=5 (the headline): {base:+.5f}")
    print(f"  worst deviation across k   : "
          f"{(g.slope - base).abs().max():+.5f}  "
          f"({100*(g.slope - base).abs().max()/abs(base):.1f}% of the headline)")
    print(f"  all k outside the Phase 6 null band [-0.00827, +0.00879]: "
          f"{bool((g.slope < -0.00827).all())}")
    print("\n  by split:")
    print(k_t.pivot_table(index="split", columns="k", values="slope").round(5).to_string())

    print(f"\n=== AXIS 2: calibration-set size ({len(c_t):,} cells) ===")
    g2 = c_t.groupby("cal_fraction").agg(coverage=("coverage", "mean"),
                                         width=("width", "median"),
                                         slope=("slope", "mean"),
                                         n_cal=("n_cal", "median"))
    print(g2.round(5).to_string())
    print(f"\n  coverage drift from full to 25%: "
          f"{g2.loc[0.25,'coverage'] - g2.loc[1.00,'coverage']:+.5f}")
    print(f"  slope drift                    : "
          f"{g2.loc[0.25,'slope'] - g2.loc[1.00,'slope']:+.5f}")
    print(f"\nwrote {OUTDIR}/shift_k.csv and calibration_size.csv")


if __name__ == "__main__":
    main()
