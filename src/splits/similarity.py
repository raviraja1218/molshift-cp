"""Tanimoto similarity and Butina clustering at a scale that fits 9 GB of RAM.

The largest endpoint has 13,039 molecules, so a full condensed distance list is
85 million entries - several gigabytes as Python floats, which is most of this
machine. Three facts make that avoidable:

  1. Tanimoto on binary fingerprints reduces to one integer matrix product.
     |A and B| = A @ B.T, and |A or B| = |A| + |B| - |A and B|. float32 holds
     every count exactly up to 2048, so BLAS does the work.
  2. Butina only ever inspects pairs inside the cutoff, so keeping just those
     pairs is exact rather than approximate.
  3. Stereoisomers share a constitution and therefore an achiral fingerprint, so
     clustering runs on one representative per constitution group.

Used by step 3.2 (Butina regime), 3.3 (shift metric) and 3.4 (leakage audit).
"""
from __future__ import annotations

import numpy as np

CHUNK = 1024


def unpack(packed: np.ndarray) -> np.ndarray:
    """Packed uint8 (n, nbits/8) -> float32 bits (n, nbits), ready for BLAS."""
    return np.unpackbits(packed, axis=1, bitorder="big").astype(np.float32)


def tanimoto_block(a: np.ndarray, b: np.ndarray,
                   a_pop: np.ndarray | None = None,
                   b_pop: np.ndarray | None = None) -> np.ndarray:
    """Dense (len(a), len(b)) Tanimoto. a, b are float32 bit matrices."""
    inter = a @ b.T
    ap = a.sum(1) if a_pop is None else a_pop
    bp = b.sum(1) if b_pop is None else b_pop
    union = ap[:, None] + bp[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out.astype(np.float32)


def neighbours_above(bits: np.ndarray, threshold: float,
                     chunk: int = CHUNK) -> list[np.ndarray]:
    """Indices of every molecule within `threshold` similarity, per molecule.

    Self is excluded. Exact: no pair above the threshold is missed.
    """
    n = len(bits)
    pop = bits.sum(1)
    out: list[list[np.ndarray]] = [[] for _ in range(n)]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sim = tanimoto_block(bits[s:e], bits, pop[s:e], pop)
        rows, cols = np.where(sim >= threshold)
        keep = (rows + s) != cols
        rows, cols = rows[keep], cols[keep]
        for r in np.unique(rows):
            out[s + int(r)].append(cols[rows == r])
    return [np.concatenate(p) if p else np.empty(0, dtype=np.int64) for p in out]


def butina(bits: np.ndarray, threshold: float,
           chunk: int = CHUNK) -> np.ndarray:
    """Butina sphere exclusion. Returns a cluster id per molecule.

    Taylor-Butina as published: repeatedly take the unassigned molecule with the
    most unassigned neighbours as a centroid, claim it and its unassigned
    neighbours, continue until nothing is left. `threshold` is a SIMILARITY, so
    0.40 means a distance cutoff of 0.60.
    """
    n = len(bits)
    nbrs = neighbours_above(bits, threshold, chunk)
    assigned = np.full(n, -1, dtype=np.int64)
    # Match RDKit's ordering exactly: it builds (len(neighbours), index) tuples
    # and sorts them with reverse=True, so among equal neighbour counts the
    # HIGHEST index is taken as centroid first. A different tie-break picks a
    # different centroid and cascades through every subsequent cluster.
    order = sorted(range(n), key=lambda i: (len(nbrs[i]), i), reverse=True)
    cid = 0
    for i in order:
        if assigned[i] != -1:
            continue
        free = nbrs[i][assigned[nbrs[i]] == -1] if len(nbrs[i]) else nbrs[i]
        assigned[i] = cid
        assigned[free] = cid
        cid += 1
    return assigned


def knn_distance(test_bits: np.ndarray, train_bits: np.ndarray,
                 ks: tuple[int, ...] = (1, 5, 10, 25),
                 chunk: int = CHUNK) -> dict[str, np.ndarray]:
    """Mean Tanimoto DISTANCE to the k nearest training neighbours, plus max similarity.

    Returns one array per k, keyed 'k1', 'k5', ..., and 'max_sim'. Where the
    training set is smaller than a requested k, that k uses all of it and the
    effective count is reported in 'n_train'.
    """
    n_tr = len(train_bits)
    tr_pop = train_bits.sum(1)
    te_pop = test_bits.sum(1)
    out = {f"k{k}": np.empty(len(test_bits), dtype=np.float32) for k in ks}
    out["max_sim"] = np.empty(len(test_bits), dtype=np.float32)

    kmax = min(max(ks), n_tr)
    for s in range(0, len(test_bits), chunk):
        e = min(s + chunk, len(test_bits))
        sim = tanimoto_block(test_bits[s:e], train_bits, te_pop[s:e], tr_pop)
        # partial sort once for the largest k, then slice
        idx = np.argpartition(-sim, kth=kmax - 1, axis=1)[:, :kmax]
        top = np.take_along_axis(sim, idx, axis=1)
        top.sort(axis=1)
        top = top[:, ::-1]                       # descending similarity
        out["max_sim"][s:e] = top[:, 0]
        for k in ks:
            kk = min(k, n_tr)
            out[f"k{k}"][s:e] = 1.0 - top[:, :kk].mean(axis=1)
    out["n_train"] = np.full(len(test_bits), n_tr, dtype=np.int32)
    return out
