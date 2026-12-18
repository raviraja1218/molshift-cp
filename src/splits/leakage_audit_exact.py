"""Recompute the Phase 3 leakage audit with exact Tanimoto arithmetic.

Phase 3 wrote max_sim_to_train as float32 (src/splits/shift.py:48, counting
`> 0.9` strictly). The division inside similarity.tanimoto_block is the only
inexact step; see src/splits/similarity_exact.py for the analysis.

Nothing frozen is touched. results/shift/*.parquet and leakage_audit.csv are
read-only inputs; this writes two new files beside them.

Outputs
  results/metrics/leakage_audit_exact.csv  - per pair, float32 vs exact counts
  results/metrics/leakage_reversals.csv    - every molecule that crosses 0.9
"""
from __future__ import annotations

import gzip
import json
import time

import numpy as np
import pandas as pd

from src.common import paths
from src.splits import similarity as S
from src.splits.similarity_exact import max_sim_to_train_exact

V2 = paths.ROOT / "artifacts" / "processed" / "v2"
FEAT = paths.ROOT / "artifacts" / "features"
SPLITS = paths.RESULTS / "splits"
SHIFT = paths.RESULTS / "shift"
THRESHOLD = 0.9


def one(eid: str, split: str):
    f = SPLITS / f"{eid}__{split}__indices.json.gz"
    sf = SHIFT / f"{eid}__{split}__shift.parquet"
    if not f.exists() or not sf.exists():
        return None, None
    with gzip.open(f, "rt") as fh:
        spec = json.load(fh)
    tr = np.array(spec["indices"]["train"], dtype=int)
    te = np.array(spec["indices"]["test"], dtype=int)
    if len(tr) == 0 or len(te) == 0:
        return None, None

    stored = pd.read_parquet(sf, columns=["row_index", "max_sim_to_train"])
    bits = S.unpack(np.load(FEAT / f"{eid}__ecfp4.npy"))
    exact = max_sim_to_train_exact(bits[te], bits[tr])

    # align to the stored row order
    order = pd.Series(np.arange(len(te)), index=te).reindex(stored.row_index).to_numpy()
    exact = exact[order]
    f32 = stored.max_sim_to_train.to_numpy(dtype=np.float64)

    hi_f32 = f32 > THRESHOLD
    hi_exact = exact > THRESHOLD
    gained = ~hi_f32 & hi_exact          # exact finds a near-duplicate float32 missed
    lost = hi_f32 & ~hi_exact            # float32 raised a false positive

    rev = None
    if gained.any() or lost.any():
        m = gained | lost
        rev = pd.DataFrame({
            "endpoint_id": eid, "split": split,
            "row_index": stored.row_index.to_numpy()[m],
            "max_sim_float32": f32[m], "max_sim_exact": exact[m],
            "direction": np.where(gained[m], "missed_by_float32",
                                  "false_positive_float32")})

    row = dict(endpoint_id=eid, split=split, n_test=len(te), n_train=len(tr),
               n_above_float32=int(hi_f32.sum()),
               n_above_exact=int(hi_exact.sum()),
               n_missed_by_float32=int(gained.sum()),
               n_false_positive_float32=int(lost.sum()),
               pct_above_float32=round(100 * float(hi_f32.mean()), 4),
               pct_above_exact=round(100 * float(hi_exact.mean()), 4),
               max_abs_diff=float(np.abs(exact - f32).max()))
    return row, rev


def main() -> None:
    t0 = time.time()
    audit = pd.read_csv(paths.RESULTS / "metrics" / "leakage_audit.csv")
    rows, revs = [], []
    for i, (eid, sp) in enumerate(audit[["endpoint_id", "split"]].itertuples(index=False), 1):
        r, rv = one(eid, sp)
        if r is None:
            continue
        rows.append(r)
        if rv is not None:
            revs.append(rv)
        if i % 40 == 0:
            print(f"  {i}/{len(audit)} pairs, {time.time()-t0:.0f}s", flush=True)

    t = pd.DataFrame(rows)
    M = paths.RESULTS / "metrics"
    t.to_csv(M / "leakage_audit_exact.csv", index=False)
    rv = (pd.concat(revs, ignore_index=True) if revs
          else pd.DataFrame(columns=["endpoint_id", "split", "row_index",
                                     "max_sim_float32", "max_sim_exact", "direction"]))
    rv.to_csv(M / "leakage_reversals.csv", index=False)

    f32, ex = int(t.n_above_float32.sum()), int(t.n_above_exact.sum())
    print("\n" + "=" * 60)
    print(f"pairs audited          {len(t)}")
    print(f"flagged, float32       {f32:,}")
    print(f"flagged, exact         {ex:,}   ({100*(ex-f32)/max(f32,1):+.1f}%)")
    print(f"missed by float32      {int(t.n_missed_by_float32.sum())}")
    print(f"false positives        {int(t.n_false_positive_float32.sum())}")
    print(f"largest |difference|   {t.max_abs_diff.max():.3e}")
    print(f"pairs affected         {int((t.n_missed_by_float32 + t.n_false_positive_float32 > 0).sum())}")
    print("=" * 60)
    print(f"wrote {M/'leakage_audit_exact.csv'} and leakage_reversals.csv "
          f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
