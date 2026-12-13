"""Phase 4.3b: shift of the CALIBRATION partition against train.

Phase 3 computed shift for test molecules only, because the protocol framed
shift as a property of the thing being predicted. The 4.3 audit shows that the
quantity which actually predicts interval mis-sizing is the ASYMMETRY between
cal and test: the umap regime has the highest test shift of all five and yet a
nearly benign cal/test error ratio, because its cal molecules are just as far
from train as its test molecules, so an interval sized on cal fits test.

Writes to results/shift_cal/, leaving Phase 3's frozen results/shift/ alone.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.common import paths
from src.models import schema as S
from src.splits import similarity as SIM

FEAT = paths.ARTIFACTS / "features"
OUT = paths.RESULTS / "shift_cal"
KS = (1, 5, 10, 25)


def _bits(eid: str) -> np.ndarray:
    side = json.loads((FEAT / f"{eid}__features.json").read_text())
    packed = np.load(FEAT / f"{eid}__ecfp4.npy")
    return np.unpackbits(packed, axis=1, bitorder="big")[:, :side["n_bits"]]


def _normalise(res, n_rows: int) -> pd.DataFrame:
    df = pd.DataFrame(res) if not isinstance(res, pd.DataFrame) else res
    ren = {}
    for c in df.columns:
        lc = str(c)
        if lc in ("k1", "k5", "k10", "k25"):
            ren[c] = f"shift_{lc}"
        elif lc.startswith("max_sim"):
            ren[c] = "max_sim_to_train"
    return df.rename(columns=ren)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.perf_counter()
    eids = sorted(f.stem for f in (paths.PROCESSED / "v2").glob("*.parquet"))

    for eid in eids:
        bits = _bits(eid)
        for split in ("random", "scaffold", "butina", "umap", "temporal"):
            f = paths.RESULTS / "splits" / f"{eid}__{split}__indices.json.gz"
            if not f.exists():
                continue
            spec = S.load_split(eid, split)
            tr = np.asarray(spec["indices"]["train"])
            cal = np.asarray(spec["indices"]["cal"])
            if len(tr) == 0 or len(cal) == 0:
                continue
            res = _normalise(SIM.knn_distance(bits[cal], bits[tr], ks=KS), len(cal))
            res.insert(0, "row_index", cal)
            if "n_train" not in res.columns:      # knn_distance reports the
                res["n_train"] = len(tr)          # EFFECTIVE count; keep it
            res.to_parquet(OUT / f"{eid}__{split}__cal_shift.parquet", index=False)
            rows.append({"endpoint_id": eid, "split": split, "n_cal": len(cal),
                         **{f"cal_mean_{k}": float(res[f"shift_{k}"].mean())
                            for k in ("k1", "k5", "k10", "k25")},
                         "cal_frac_above_0.9_sim":
                             float((res.max_sim_to_train > 0.9).mean())})
        del bits

    man = pd.DataFrame(rows)
    man.to_csv(paths.RESULTS / "metrics" / "cal_shift_summary.csv", index=False)
    print(f"{len(man)} pairs in {time.perf_counter()-t0:.0f}s -> "
          f"results/shift_cal/ ({len(list(OUT.glob('*.parquet')))} files)")
    print(f"\nmean cal shift (k=5) by regime:")
    print(man.groupby("split").cal_mean_k5.agg(["count", "mean"]).round(4).to_string())


if __name__ == "__main__":
    main()
