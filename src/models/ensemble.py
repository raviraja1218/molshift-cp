"""Phase 4.4: deep-ensemble predictions from the existing five seeds.

Five seeds of one architecture IS a deep ensemble, so this costs no training -
only an aggregation pass. Per the plan: the five largest ChEMBL endpoints, so
the arm covers the temporal regime (the TDC endpoints carry no document years).

The ensemble's across-seed standard deviation is written to a SEPARATE file
rather than added as a column, because lock condition 9 requires the prediction
schema to be identical across families and Phase 7 depends on that. Phase 5
needs the variance as one of its three difficulty estimators for normalised
conformal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.models import schema as S

ENDPOINTS = ["CHEMBL279_IC50", "CHEMBL240_IC50", "CHEMBL205_Ki",
             "CHEMBL217_Ki", "CHEMBL4822_IC50"]
REGIMES = ["random", "scaffold", "butina", "umap", "temporal"]
BASE = "dmpnn"


def main() -> None:
    sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    built = set(zip(sizes[sizes.n_units.notna()].endpoint_id,
                    sizes[sizes.n_units.notna()].split))
    made, skipped = 0, []

    for eid in ENDPOINTS:
        for split in REGIMES:
            if (eid, split) not in built:
                skipped.append(f"{eid}/{split}: pair not built")
                continue
            frames = []
            for seed in S.SEEDS:
                f = S.prediction_path(eid, split, BASE, seed)
                if not f.exists():
                    break
                frames.append(pd.read_parquet(f))
            if len(frames) != len(S.SEEDS):
                skipped.append(f"{eid}/{split}: only {len(frames)}/5 seeds")
                continue

            ref = frames[0].sort_values("row_index").reset_index(drop=True)
            mat = np.column_stack([
                fr.sort_values("row_index").y_pred.to_numpy() for fr in frames])
            if not all((fr.sort_values("row_index").row_index.to_numpy()
                        == ref.row_index.to_numpy()).all() for fr in frames):
                skipped.append(f"{eid}/{split}: seed row_index mismatch")
                continue

            pred = S.make_prediction_frame(
                endpoint=eid, split=split, model=f"{BASE}_ens", seed=-1,
                task=ref.task.iloc[0],
                partition=ref.partition.to_numpy(),
                row_index=ref.row_index.to_numpy(),
                y_true=ref.y_true.to_numpy(), y_pred=mat.mean(axis=1),
                censored=ref.censored.to_numpy(),
                split_sha256=ref.split_sha256.iloc[0],
                config_sha256=ref.config_sha256.iloc[0])
            spec = S.load_split(eid, split)
            problems = S.validate_predictions(pred, spec)
            if problems:
                raise RuntimeError(f"{eid}/{split}: {problems}")

            pred.to_parquet(S.prediction_path(eid, split, f"{BASE}_ens", -1),
                            index=False, compression="zstd")
            S.residuals_from_predictions(pred).to_parquet(
                S.residual_path(eid, split, f"{BASE}_ens", -1),
                index=False, compression="zstd")

            pd.DataFrame({
                "endpoint_id": eid, "split": split,
                "row_index": ref.row_index.to_numpy(),
                "partition": ref.partition.to_numpy(),
                "ens_mean": mat.mean(axis=1), "ens_sd": mat.std(axis=1, ddof=1),
                "n_members": len(S.SEEDS),
            }).to_parquet(paths.RESULTS / "ensemble_var" /
                          f"{eid}__{split}__ens_var.parquet", index=False)
            made += 1
            print(f"  {eid:18} {split:9} {len(pred):5d} rows  "
                  f"mean sd {mat.std(axis=1, ddof=1).mean():.4f}")

    print(f"\nensemble files: {made} (expected 25)")
    for s in skipped:
        print(f"  skipped {s}")

    if made:
        v = pd.concat([pd.read_parquet(f) for f in
                       (paths.RESULTS / "ensemble_var").glob("*.parquet")])
        print(f"\nacross-seed SD by regime (the Phase 5 difficulty estimator):")
        print(v.groupby(["split", "partition"]).ens_sd.mean()
               .unstack().round(4).to_string())


if __name__ == "__main__":
    main()
