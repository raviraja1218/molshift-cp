"""Phase 5.1 known-answer tests for the conformal module.

Every expected value below is computed by hand from
k = ceil((n+1)(1-alpha)), then read off the sorted list 1..n. These are the
tests that caught the Phase 4 off-by-one, so they are written against the
formula rather than against whatever the implementation happens to return.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.conformal import core as C


# (n, alpha, expected k, expected threshold on scores 1..n)
KNOWN = [
    (5,   0.20, 5,  5.0),    # ceil(6*0.8)  = ceil(4.8)  = 5  -> 5th  = max
    (5,   0.10, 6,  np.inf), # ceil(6*0.9)  = ceil(5.4)  = 6  > 5   -> no finite q
    (5,   0.05, 6,  np.inf), # ceil(6*0.95) = ceil(5.7)  = 6  > 5
    (9,   0.10, 9,  9.0),    # ceil(10*0.9) = 9 exactly        -> 9th = max
    (10,  0.20, 9,  9.0),    # ceil(11*0.8) = ceil(8.8)  = 9
    (10,  0.10, 10, 10.0),   # ceil(11*0.9) = ceil(9.9)  = 10
    (19,  0.05, 19, 19.0),   # ceil(20*0.95)= 19 exactly
    (20,  0.20, 17, 17.0),   # ceil(21*0.8) = ceil(16.8) = 17
    (20,  0.10, 19, 19.0),   # ceil(21*0.9) = ceil(18.9) = 19
    (20,  0.05, 20, 20.0),   # ceil(21*0.95)= ceil(19.95)= 20
    (100, 0.10, 91, 91.0),   # ceil(101*0.9)= ceil(90.9) = 91
]


@pytest.mark.parametrize("n,alpha,want_k,want_q", KNOWN)
def test_rank_and_threshold_match_hand_computation(n, alpha, want_k, want_q):
    assert C.finite_sample_rank(n, alpha) == want_k
    q = C.threshold(np.arange(1.0, n + 1.0), alpha)
    if np.isinf(want_q):
        assert np.isinf(q)
    else:
        assert q == want_q


def test_threshold_is_not_np_quantile_higher():
    """The Phase 4 defect, pinned so it cannot return.

    np.quantile(v, k/n, method="higher") takes position q*(n-1) and rounds up,
    giving the (k+1)-th order statistic - one too wide.
    """
    v = np.arange(1.0, 21.0)
    k = C.finite_sample_rank(20, 0.10)
    wrong = float(np.quantile(v, k / len(v), method="higher"))
    assert wrong == 20.0
    assert C.threshold(v, 0.10) == 19.0


def test_threshold_is_order_statistic_not_interpolated():
    """Every threshold is a value that actually appears in the calibration set."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = rng.normal(size=rng.integers(30, 300))
        for a in C.ALPHAS:
            q = C.threshold(v, a)
            if np.isfinite(q):
                assert np.isclose(v, q).any()


def test_calibrate_reports_exact_coverage():
    cal = np.arange(1.0, 21.0)          # q = 19.0 at alpha 0.10
    test = np.array([1.0, 5.0, 19.0, 19.5, 100.0])
    r = C.calibrate(cal, test, 0.10)
    assert r["threshold"] == 19.0 and r["k"] == 19
    assert r["coverage"] == 3 / 5       # 1, 5, 19 are <= 19
    assert r["n_cal"] == 20 and r["n_test"] == 5


def test_an_empty_calibration_set_is_nan_not_zero():
    r = C.calibrate([], [1.0, 2.0], 0.10)
    assert np.isnan(r["threshold"]) and r["n_cal"] == 0


def test_interval_width_is_exactly_twice_the_threshold():
    lo, hi = C.intervals([1.0, 2.0, 3.0], 0.75)
    assert np.allclose(hi - lo, 1.5)
    assert np.allclose(lo, [0.25, 1.25, 2.25])


def test_prediction_set_membership():
    """A label is in the set when 1 - p(label) <= q, i.e. when p >= 1 - q.

    0.75 and 0.25 are exact binary fractions, so the boundary case is testable
    without a tolerance.
    """
    assert bool(C.in_prediction_set(0.80, 0.25))        # 1-0.80 = 0.20 <= 0.25
    assert bool(C.in_prediction_set(0.75, 0.25))        # 0.25 <= 0.25, boundary
    assert not bool(C.in_prediction_set(0.70, 0.25))    # 0.30 >  0.25
    got = C.in_prediction_set(np.array([0.9, 0.75, 0.7, 0.1]), 0.25)
    assert got.tolist() == [True, True, False, False]


def _frame(task="regression"):
    kind = C.SCORE_KIND[task]
    return pd.DataFrame({
        "endpoint_id": "X", "split": "random", "model": "rf", "seed": 0,
        "partition": ["cal"] * 20 + ["test"] * 5,
        "row_index": np.arange(25, dtype=np.int32),
        "residual": np.r_[np.arange(1.0, 21.0), [1.0, 5.0, 19.0, 19.5, 100.0]],
        "abs_residual": np.r_[np.arange(1.0, 21.0), [1.0, 5.0, 19.0, 19.5, 100.0]],
        "censored": np.zeros(25, dtype=np.int8),
        "score_kind": kind,
    })


def test_coverage_from_frame_agrees_with_calibrate():
    rows = C.coverage_from_frame(_frame(), alphas=(0.10,))
    assert len(rows) == 1
    assert rows[0]["coverage"] == 3 / 5
    assert rows[0]["threshold"] == 19.0
    assert rows[0]["variant"] == "vanilla"


def test_censored_rows_are_dropped_from_both_partitions():
    df = _frame()
    df.loc[df.index[:10], "censored"] = 1       # half the calibration set
    kept = C.coverage_from_frame(df, alphas=(0.10,))[0]
    assert kept["n_cal"] == 10
    dropped_none = C.coverage_from_frame(df, alphas=(0.10,), drop_censored=False)[0]
    assert dropped_none["n_cal"] == 20


def test_both_score_kinds_are_defined():
    assert C.SCORE_KIND["regression"] == "signed_error"
    assert C.SCORE_KIND["classification"] == "one_minus_p_true"


def test_the_module_imports_no_model_feature_or_split_code():
    """Lock condition 7: the conformal layer reads residuals and nothing else."""
    import pathlib
    src = pathlib.Path("src/conformal/core.py").read_text()
    for forbidden in ("src.models", "src.splits", "src.data", "src.viz"):
        assert forbidden not in src, f"{forbidden} imported by the conformal layer"
