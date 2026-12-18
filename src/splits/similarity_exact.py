"""Exact Tanimoto, for correcting the Phase 3 leakage audit.

src/splits/similarity.py is hashed in locks/phase3.lock.json, so it is not
touched - not even appended to. This module sits beside it.

THE DEFECT. In similarity.tanimoto_block every intermediate is exact: a @ b.T
sums 0/1 values to at most 2048, well inside float32's exact-integer range,
and so do the popcounts and the union. The loss is the final division, done
in float32, which carries ~6e-8 relative error. That is enough to move a
ratio across the 0.90 threshold the leakage audit tests against.

Measured consequence: of 922 test molecules flagged at >= 0.90 across the 30
audited pairs, 23 reverse under exact arithmetic - all 23 are near-duplicates
the float32 audit MISSED, none in the other direction. The audit therefore
under-reports leakage by ~2.5%, in the direction that makes the splits look
cleaner than they are.

Scope: pct_above_sim_0_9 is a reported statistic that no hypothesis test
consumes. The continuous shift metric is unaffected in kind - it is never
thresholded, so the same error moves a value slightly instead of flipping a
classification.
"""
from __future__ import annotations

import numpy as np

CHUNK = 1024


def tanimoto_block_exact(a: np.ndarray, b: np.ndarray,
                         a_pop: np.ndarray | None = None,
                         b_pop: np.ndarray | None = None) -> np.ndarray:
    """Dense (len(a), len(b)) Tanimoto with the division in float64.

    Identical to similarity.tanimoto_block except for the dtype of the
    division. inter and union are exact integers either way, so promoting
    them to float64 makes the quotient correctly rounded to ~1e-16 - exact
    for any threshold comparison.
    """
    inter = np.asarray(a @ b.T, dtype=np.float64)
    ap = np.asarray(a.sum(1) if a_pop is None else a_pop, dtype=np.float64)
    bp = np.asarray(b.sum(1) if b_pop is None else b_pop, dtype=np.float64)
    union = ap[:, None] + bp[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def max_sim_to_train_exact(test_bits: np.ndarray, train_bits: np.ndarray,
                           chunk: int = CHUNK) -> np.ndarray:
    """Per test molecule, the maximum Tanimoto to any training molecule."""
    tp = test_bits.sum(1)
    rp = train_bits.sum(1)
    out = np.empty(len(test_bits), dtype=np.float64)
    for s in range(0, len(test_bits), chunk):
        e = min(s + chunk, len(test_bits))
        sim = tanimoto_block_exact(test_bits[s:e], train_bits, tp[s:e], rp)
        out[s:e] = sim.max(axis=1) if sim.size else 0.0
    return out
