"""Phase 5.3 inputs: per-molecule difficulty estimates sigma(x).

Normalised conformal divides the nonconformity score by sigma(x), so sigma must
be available for calibration AND test molecules, computed the same way for both,
or exchangeability is broken by the normalisation itself.

Three estimators are built here; all read frozen Phase 4 and Phase 3 artefacts
and none retrains a model. Phase 4's predictions and residuals are frozen
read-only, so everything written here goes to results/ensemble_var/.

  ens_sd      across-seed standard deviation of the 5 seeds of one family.
              Applies to the ENSEMBLE MEAN prediction, not to an individual
              seed: using the spread of 5 seeds to normalise one of those same
              seeds would use the molecule's own prediction twice.
  shift_k5    the Phase 3 shift metric itself. Note this makes the difficulty
              estimator and the Phase 6 analysis variable the same quantity -
              a circularity the lock report must state.
  guo_sim     max(0.15, 1 - max Tanimoto similarity to training), the formula
              in Guo 2026 section 2.4, included so our numbers are directly
              comparable to the closest published benchmark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths

OUT = paths.RESULTS / "ensemble_var"
SEEDS = (0, 1, 2, 3, 4)
FAMILIES = ("rf", "xgb", "dmpnn")
GUO_FLOOR = 0.15          # Guo 2026, section 2.4
SIGMA_FLOOR = 1e-3        # keeps sigma strictly positive; lock condition 5


def ensemble_frame(eid: str, split: str, family: str) -> pd.DataFrame | None:
    """Mean and across-seed SD over the 5 seeds, for cal and test rows."""
    frames = []
    for seed in SEEDS:
        f = (paths.RESULTS / "predictions" /
             f"{eid}__{split}__{family}__seed{seed:02d}__predictions.parquet")
        if not f.exists():
            return None
        frames.append(pd.read_parquet(
            f, columns=["row_index", "partition", "y_true", "y_pred",
                        "censored", "task"]).sort_values("row_index")
            .reset_index(drop=True))
    ref = frames[0]
    if not all((fr.row_index.to_numpy() == ref.row_index.to_numpy()).all()
               for fr in frames):
        return None
    mat = np.column_stack([fr.y_pred.to_numpy() for fr in frames])
    return pd.DataFrame({
        "endpoint_id": eid, "split": split, "model": family,
        "task": ref.task.iloc[0], "partition": ref.partition.to_numpy(),
        "row_index": ref.row_index.to_numpy(), "y_true": ref.y_true.to_numpy(),
        "censored": ref.censored.to_numpy(),
        "ens_mean": mat.mean(axis=1), "ens_sd": mat.std(axis=1, ddof=1),
        "n_members": len(SEEDS),
    })


def shift_frame(eid: str, split: str) -> pd.DataFrame:
    """Per-molecule shift for cal and test, from the two frozen shift sets."""
    t = pd.read_parquet(paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
                        columns=["row_index", "shift_k5", "max_sim_to_train"])
    c = pd.read_parquet(paths.RESULTS / "shift_cal" /
                        f"{eid}__{split}__cal_shift.parquet",
                        columns=["row_index", "shift_k5", "max_sim_to_train"])
    t["partition"], c["partition"] = "test", "cal"
    return pd.concat([c, t], ignore_index=True)


def sigmas(df: pd.DataFrame) -> pd.DataFrame:
    """Attach one column per difficulty estimator, all strictly positive."""
    out = df.copy()
    out["sigma_ens_sd"] = np.maximum(SIGMA_FLOOR, out.ens_sd.to_numpy())
    out["sigma_shift_k5"] = np.maximum(SIGMA_FLOOR, out.shift_k5.to_numpy())
    out["sigma_guo_sim"] = np.maximum(
        GUO_FLOOR, 1.0 - out.max_sim_to_train.to_numpy())
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    pairs = sizes[sizes.n_units.notna()][["endpoint_id", "split"]]
    made, skipped, rows = 0, [], []

    for pair in pairs.itertuples():
        try:
            sh = shift_frame(pair.endpoint_id, pair.split)
        except FileNotFoundError:
            skipped.append(f"{pair.endpoint_id}/{pair.split}: no shift file")
            continue
        for fam in FAMILIES:
            ens = ensemble_frame(pair.endpoint_id, pair.split, fam)
            if ens is None:
                skipped.append(f"{pair.endpoint_id}/{pair.split}/{fam}")
                continue
            d = ens.merge(sh, on=["row_index", "partition"], how="inner")
            if len(d) != len(ens):
                skipped.append(f"{pair.endpoint_id}/{pair.split}/{fam}: "
                               f"join {len(d)} vs {len(ens)}")
                continue
            d = sigmas(d)
            d.to_parquet(OUT / f"{pair.endpoint_id}__{pair.split}__{fam}"
                               f"__sigma.parquet", index=False)
            made += 1
            rows.append({"endpoint_id": pair.endpoint_id, "split": pair.split,
                         "model": fam, "n": len(d),
                         **{c: float(d[c].mean()) for c in
                            ("sigma_ens_sd", "sigma_shift_k5", "sigma_guo_sim")}})
        if made % 150 == 0 and made:
            print(f"  {made} files", flush=True)

    s = pd.DataFrame(rows)
    s.to_csv(paths.RESULTS / "metrics" / "p5_sigma_summary.csv", index=False)
    print(f"\nsigma files: {made} (expected 234 x 3 = 702)")
    print(f"skipped    : {len(skipped)}")
    for x in skipped[:6]:
        print(f"  {x}")
    print(f"\nmean sigma by regime:")
    print(s.groupby("split")[["sigma_ens_sd", "sigma_shift_k5", "sigma_guo_sim"]]
           .mean().round(4).to_string())
    print(f"\nmean sigma by family:")
    print(s.groupby("model")[["sigma_ens_sd", "sigma_shift_k5", "sigma_guo_sim"]]
           .mean().round(4).to_string())


if __name__ == "__main__":
    main()
