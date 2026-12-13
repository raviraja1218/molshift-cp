"""Phase 4.1: the full run inventory, written before a single model is fitted.

234 split pairs x 3 families x 5 seeds. Writing it up front means the sweep can
be resumed, audited and counted without inferring intent from whatever files
happen to be on disk.

Order is (family, endpoint, split, seed) so that one endpoint's feature matrix,
which costs more to build than a tree costs to fit, serves 25 consecutive runs.
"""
from __future__ import annotations

import gzip
import json

import pandas as pd

from src.common import paths
from src.models import config as C
from src.models import schema as S

OUT = paths.RESULTS / "metrics" / "p4_run_manifest.csv"


def build() -> pd.DataFrame:
    sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    sizes = sizes[sizes.n_units.notna()].copy()
    cfgs = C.all_configs()
    common = C.load_common()
    val_frac = float(common["validation"]["fraction"])

    tasks = {}
    for f in (paths.PROCESSED / "v2").glob("*.parquet"):
        tasks[f.stem] = pd.read_parquet(f, columns=["task"]).task.iloc[0]

    rows = []
    for family in C.FAMILIES:
        cfg = cfgs[family]
        needs_val = bool(cfg["needs_validation_set"])
        for pair in sizes.sort_values(["endpoint_id", "split"]).itertuples():
            for seed in S.SEEDS:
                n_val = int(round(pair.n_train * val_frac))
                rows.append({
                    "endpoint_id": pair.endpoint_id,
                    "split": pair.split,
                    "model": family,
                    "seed": seed,
                    "task": tasks.get(pair.endpoint_id, "unknown"),
                    "n_train": int(pair.n_train),
                    "n_train_fit_planned": int(pair.n_train) - n_val,
                    "n_train_val_planned": n_val,
                    "n_cal": int(pair.n_cal),
                    "n_test": int(pair.n_test),
                    "n_pred_rows": int(pair.n_cal) + int(pair.n_test),
                    "consults_val": needs_val,
                    "config_sha256": cfg["config_sha256"],
                    "predictions": S.prediction_path(
                        pair.endpoint_id, pair.split, family, seed).name,
                    "residuals": S.residual_path(
                        pair.endpoint_id, pair.split, family, seed).name,
                    "status": "pending",
                })
    df = pd.DataFrame(rows)
    df.insert(0, "run_order", range(1, len(df) + 1))
    return df


def main() -> None:
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    print(f"wrote {OUT.relative_to(paths.RESULTS.parent)}  ({len(df):,} runs)")
    print(f"\nby family:\n{df.model.value_counts().sort_index().to_string()}")
    print(f"\nby task:\n{df.task.value_counts().to_string()}")
    print(f"\nunique endpoint-split pairs : {df.groupby(['endpoint_id','split']).ngroups}")
    print(f"unique prediction filenames : {df.predictions.nunique():,}")
    print(f"duplicate filenames         : {int(df.predictions.duplicated().sum())}")
    print(f"unknown task                : {int((df.task == 'unknown').sum())}")
    print(f"\nmolecules to be fitted (all runs) : {int(df.n_train_fit_planned.sum()):,}")
    print(f"predictions to be written         : {int(df.n_pred_rows.sum()):,}"
          f"  (cal {int(df.n_cal.sum()):,} + test {int(df.n_test.sum()):,})")
    print(f"\nconfig hashes:")
    for f, cfg in C.all_configs().items():
        print(f"  {f:6} {cfg['config_sha256'][:16]}  val={cfg['needs_validation_set']}")
    print(f"\nlargest runs by fit size:")
    big = df[(df.model == "rf") & (df.seed == 0)].nlargest(5, "n_train_fit_planned")
    print(big[["endpoint_id", "split", "n_train_fit_planned", "n_test"]].to_string(index=False))


if __name__ == "__main__":
    main()
