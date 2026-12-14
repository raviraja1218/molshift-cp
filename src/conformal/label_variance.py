"""Phase 6.3b: local label variance as a competing predictor of miscoverage.

[Srivastava & Kassetty 2026](https://arxiv.org/abs/2611.01512) found that a
conformal abstention score tracks the variance of labels among the 10 nearest
training neighbours far more strongly than it tracks molecular novelty
(Spearman 0.309 and 0.528 against 0.184 and 0.158), and that controlling for
label variance removes the novelty association almost entirely. Their study
covers two datasets and one model family.

This tests the same competing predictor on 186 pairs and three families. Phase 3
stored k-NN distances but not the neighbour indices, so the neighbours are found
again from the frozen fingerprints - nothing is retrained and nothing frozen is
written to.

k = 10 matches their definition exactly, so agreement or disagreement is about
the finding and not about a parameter choice.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.common import paths
from src.models import schema as S
from src.splits.similarity import tanimoto_block

FEAT = paths.ARTIFACTS / "features"
OUT = paths.RESULTS / "label_variance"
K = 10
CHUNK = 1024


def bits_for(eid: str) -> np.ndarray:
    side = json.loads((FEAT / f"{eid}__features.json").read_text())
    packed = np.load(FEAT / f"{eid}__ecfp4.npy")
    return np.unpackbits(packed, axis=1, bitorder="big")[:, :side["n_bits"]]


def local_variance(test_bits, train_bits, train_y, k=K):
    """Variance and mean of labels among each test molecule's k nearest
    TRAINING neighbours, plus the mean similarity to them."""
    n = len(test_bits)
    kk = min(k, len(train_bits))
    lv = np.empty(n, dtype=np.float64)
    lm = np.empty(n, dtype=np.float64)
    ls = np.empty(n, dtype=np.float64)
    tr_pop, te_pop = train_bits.sum(1), test_bits.sum(1)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        sim = tanimoto_block(test_bits[s:e], train_bits, te_pop[s:e], tr_pop)
        idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        rows = np.arange(e - s)[:, None]
        lab = train_y[idx]
        lv[s:e] = lab.var(axis=1, ddof=1) if kk > 1 else 0.0
        lm[s:e] = lab.mean(axis=1)
        ls[s:e] = sim[rows, idx].mean(axis=1)
    return lv, lm, ls


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    pairs = sizes[sizes.n_units.notna()][["endpoint_id", "split"]]
    t0, made, skipped = time.perf_counter(), 0, []

    for pair in pairs.itertuples():
        eid, split = pair.endpoint_id, pair.split
        f = OUT / f"{eid}__{split}__lv.parquet"
        if f.exists():
            made += 1
            continue
        try:
            tab = pd.read_parquet(paths.PROCESSED / "v2" / f"{eid}.parquet",
                                  columns=["label", "task"])
            if tab.task.iloc[0] != "regression":
                skipped.append(f"{eid}: classification")
                continue
            spec = S.load_split(eid, split)
            bits = bits_for(eid)
            tr = np.asarray(spec["indices"]["train"])
            te = np.asarray(spec["indices"]["test"])
            y = tab.label.to_numpy(dtype=float)
            lv, lm, ls = local_variance(bits[te], bits[tr], y[tr])
            pd.DataFrame({"endpoint_id": eid, "split": split, "row_index": te,
                          "local_label_var": lv, "local_label_mean": lm,
                          "mean_sim_knn": ls, "k": K,
                          "n_train": len(tr)}).to_parquet(f, index=False)
            made += 1
            del bits
        except Exception as exc:
            skipped.append(f"{eid}/{split}: {type(exc).__name__}: {exc}")
        if made % 40 == 0 and made:
            print(f"  {made} pairs, {time.perf_counter()-t0:.0f}s", flush=True)

    print(f"\n{made} files in {time.perf_counter()-t0:.0f}s, "
          f"{len(skipped)} skipped")
    for s in skipped[:5]:
        print(f"  {s}")
    allf = sorted(OUT.glob("*__lv.parquet"))
    if allf:
        d = pd.concat([pd.read_parquet(f) for f in allf[:40]])
        print(f"\nsample of {len(d):,} test molecules:")
        print(f"  local_label_var : min {d.local_label_var.min():.4f} "
              f"median {d.local_label_var.median():.4f} "
              f"max {d.local_label_var.max():.4f}")
        print(f"  mean_sim_knn    : min {d.mean_sim_knn.min():.4f} "
              f"median {d.mean_sim_knn.median():.4f}")


if __name__ == "__main__":
    main()
