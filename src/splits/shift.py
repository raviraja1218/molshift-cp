"""Phase 3.3: the shift metric, per test molecule, per split.

Mean Tanimoto DISTANCE to the k nearest training neighbours for k in 1, 5, 10,
25, plus the decile at k = 5. The same nearest-neighbour pass yields the maximum
similarity to any training molecule, which step 3.4 needs for its leakage count,
so it is computed once and stored rather than recomputed.

Two decile conventions are stored because Phase 6 pools coverage across
endpoints and a within-split decile is not comparable between endpoints. The
global convention is added by `finalise_global_deciles` once every file exists.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import paths  # noqa: E402
from src.splits import similarity as S  # noqa: E402

V2 = paths.PROCESSED / "v2"
FEAT = paths.ARTIFACTS / "features"
SPLITS = paths.RESULTS / "splits"
OUT = paths.RESULTS / "shift"
KS = (1, 5, 10, 25)
PRIMARY_K = 5


def shift_one(eid: str, split: str) -> dict:
    t0 = time.time()
    f = SPLITS / f"{eid}__{split}__indices.json.gz"
    if not f.exists():
        return dict(endpoint_id=eid, split=split, skipped="no split file")
    with gzip.open(f, "rt") as fh:
        spec = json.load(fh)

    df = pd.read_parquet(V2 / f"{eid}.parquet", columns=["label", "censored", "inchikey"])
    bits = S.unpack(np.load(FEAT / f"{eid}__ecfp4.npy"))
    tr = np.array(spec["indices"]["train"], dtype=int)
    te = np.array(spec["indices"]["test"], dtype=int)

    if len(te) == 0 or len(tr) == 0:
        return dict(endpoint_id=eid, split=split,
                    error=f"empty partition: train={len(tr)} test={len(te)}")

    res = S.knn_distance(bits[te], bits[tr], ks=KS)
    out = pd.DataFrame({"row_index": te})
    for k in KS:
        out[f"shift_k{k}"] = res[f"k{k}"]
    out["max_sim_to_train"] = res["max_sim"]
    out["n_train"] = res["n_train"]
    out["censored"] = df.censored.values[te]
    out["label"] = df.label.values[te]

    primary = out[f"shift_k{PRIMARY_K}"]
    out["decile_within_split"] = pd.qcut(
        primary.rank(method="first"), 10, labels=False).astype(np.int8)

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / f"{eid}__{split}__shift.parquet", index=False)

    return dict(endpoint_id=eid, split=split, n_test=len(te), n_train=len(tr),
                shift_median=round(float(primary.median()), 4),
                shift_q25=round(float(primary.quantile(0.25)), 4),
                shift_q75=round(float(primary.quantile(0.75)), 4),
                shift_min=round(float(primary.min()), 4),
                shift_max=round(float(primary.max()), 4),
                n_above_sim_0_9=int((out.max_sim_to_train > 0.9).sum()),
                pct_above_sim_0_9=round(100 * float((out.max_sim_to_train > 0.9).mean()), 2),
                n_nulls=int(out[[f"shift_k{k}" for k in KS]].isna().sum().sum()),
                seconds=round(time.time() - t0, 1))


def finalise_global_deciles() -> pd.DataFrame:
    """Pool every k=5 value across all endpoint-split pairs and add a global decile."""
    files = sorted(OUT.glob("*__shift.parquet"))
    pooled = np.concatenate([
        pd.read_parquet(f, columns=[f"shift_k{PRIMARY_K}"]).to_numpy().ravel()
        for f in files])
    edges = np.quantile(pooled, np.arange(0, 1.01, 0.1))
    edges[0], edges[-1] = -np.inf, np.inf
    pd.DataFrame({"decile": range(10),
                  "lower": edges[:-1], "upper": edges[1:]}).to_csv(
        paths.RESULTS / "metrics" / "shift_decile_edges.csv", index=False)

    for f in files:
        d = pd.read_parquet(f)
        d["decile_global"] = np.clip(
            np.digitize(d[f"shift_k{PRIMARY_K}"], edges[1:-1]), 0, 9).astype(np.int8)
        d.to_parquet(f, index=False)
    return pd.DataFrame({"n_pooled": [len(pooled)], "n_files": [len(files)]})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--finalise", action="store_true")
    a = ap.parse_args()

    man = pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")
    todo = man if not a.only else man[man.endpoint_id.isin(a.only.split(","))]
    rows = []
    for r in todo.itertuples():
        for split in ("random", "scaffold", "butina", "umap", "temporal"):
            try:
                res = shift_one(r.endpoint_id, split)
            except Exception as exc:                            # noqa: BLE001
                res = dict(endpoint_id=r.endpoint_id, split=split,
                           error=f"{type(exc).__name__}: {exc}")
            if "skipped" in res:
                continue
            if "error" in res:
                print(f"  {r.endpoint_id:30} {split:9} FAILED: {res['error']}", flush=True)
                rows.append(res)
                continue
            rows.append(res)
            print(f"  {res['endpoint_id']:30} {split:9} test={res['n_test']:<6} "
                  f"median_shift={res['shift_median']:.4f}  "
                  f">0.9sim={res['pct_above_sim_0_9']:>5.2f}%  {res['seconds']}s",
                  flush=True)
    # written before finalise so a failure there does not lose the audit
    frame = pd.DataFrame(rows)
    if rows:
        frame.to_csv(paths.RESULTS / "metrics" / "leakage_audit.csv", index=False)
    n_err = int(frame.get("error", pd.Series(dtype=object)).notna().sum()) if "error" in frame.columns else 0
    if n_err:
        print(f"\nFAILURES: {n_err}")
        print(frame[frame.error.notna()][["endpoint_id", "split", "error"]].to_string(index=False))
        return 1
    if a.finalise:
        print("\n", finalise_global_deciles().to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
