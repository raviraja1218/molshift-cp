"""Phase 5.1: inductive split conformal, written from scratch.

Reads residual frames and nothing else. No import of model, feature or split
code - that separation is lock condition 7, and it is what lets Phase 7 drop
language-model predictions into this layer with no change.

The quantile is the finite-sample corrected rank: the k-th smallest calibration
score, k = ceil((n+1)(1-alpha)). Phase 4 shipped a version that used
np.quantile(scores, k/n, method="higher"), which computes a position of
q*(n-1), rounds up, and returns the (k+1)-th order statistic - one too wide,
biasing measured coverage upward by about 1/n_cal. A known-answer test caught
it. The arithmetic lives in one place here so it cannot drift again.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALPHAS = (0.20, 0.10, 0.05)

# nonconformity score per task, as Phase 4 materialised it
SCORE_KIND = {"regression": "signed_error", "classification": "one_minus_p_true"}


def finite_sample_rank(n: int, alpha: float) -> int:
    """k = ceil((n+1)(1-alpha)). Returns k > n when n is too small for alpha."""
    if n <= 0:
        raise ValueError("no calibration points")
    return int(np.ceil((n + 1) * (1.0 - alpha)))


def threshold(cal_scores, alpha: float) -> float:
    """The k-th smallest calibration score; inf when n is too small for alpha.

    An infinite threshold is returned rather than clipped: Phase 5's lock
    condition 5 requires infinite widths to be investigated, not hidden.
    """
    v = np.sort(np.asarray(cal_scores, dtype=float))
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return float("nan")
    k = finite_sample_rank(n, alpha)
    return float("inf") if k > n else float(v[k - 1])


def calibrate(cal_scores, test_scores, alpha: float) -> dict:
    """Threshold from calibration, empirical coverage on test."""
    q = threshold(cal_scores, alpha)
    t = np.asarray(test_scores, dtype=float)
    t = t[np.isfinite(t)]
    n_cal = int(np.isfinite(np.asarray(cal_scores, dtype=float)).sum())
    return {"alpha": alpha, "threshold": q, "n_cal": n_cal, "n_test": len(t),
            "k": finite_sample_rank(n_cal, alpha) if n_cal else -1,
            "coverage": float((t <= q).mean()) if len(t) else float("nan")}


def intervals(y_pred, q: float):
    """Symmetric regression interval. Width is 2q by construction."""
    p = np.asarray(y_pred, dtype=float)
    return p - q, p + q


def in_prediction_set(p_label: float | np.ndarray, q: float):
    """Classification: a label is in the set when 1 - p(label) <= q."""
    return (1.0 - np.asarray(p_label, dtype=float)) <= q


def score_columns(df: pd.DataFrame) -> np.ndarray:
    """The nonconformity score from a residual frame, for either task.

    Phase 4 already materialised it: abs_residual holds |y - yhat| for
    regression and 1 - p_true for classification, with score_kind saying which.
    """
    return df.abs_residual.to_numpy(dtype=float)


def coverage_from_frame(df: pd.DataFrame, alphas=ALPHAS,
                        drop_censored: bool = True) -> list[dict]:
    """Coverage at each alpha for one residual frame.

    Censored rows are dropped by default from both partitions: a residual on a
    censored label is not a prediction error (Phase 2 decision, carried in the
    `censored` column).
    """
    if drop_censored:
        df = df[df.censored == 0]
    cal = score_columns(df[df.partition == "cal"])
    test = score_columns(df[df.partition == "test"])
    base = {"endpoint_id": df.endpoint_id.iloc[0], "split": df.split.iloc[0],
            "model": df.model.iloc[0], "seed": int(df.seed.iloc[0]),
            "score_kind": df.score_kind.iloc[0], "variant": "vanilla"}
    return [{**base, **calibrate(cal, test, a)} for a in alphas]
