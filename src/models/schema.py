"""Phase 4.0: the prediction and residual schema, fixed before any model runs.

Phase 7's lock requires pre-trained models to produce files "in the identical
schema as Phase 4, so the conformal layer runs on them with no code changes". A
schema difference discovered there means regenerating this phase, so it is
defined here, in one place, and asserted rather than reviewed.

Design notes that are not obvious:

  y_pred is on the LABEL scale for both tasks - the predicted value for
  regression, P(y=1) for classification - so a single column serves both and
  Phase 5 never has to branch on task to read a point prediction.

  p_true is the predicted probability of the TRUE class, which is exactly what a
  classification conformal score needs (1 - p_true). Storing it here means Phase
  5 never recomputes it from y_pred and y_true, and never gets the branch wrong.

  Both the cal and test partitions are predicted in one file. Conformal
  prediction forms its quantile from calibration residuals, so a file holding
  only test rows is useless to Phase 5; partition says which is which.

  censored is carried through from the frozen tables. A residual on a censored
  row is not a prediction error, and Phase 5 should not have to go looking for
  the flag in another file.

  split_sha256 lets a prediction be proved to belong to the split it claims,
  the same guarantee Phase 3 gave features against the frozen parquet.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import paths

MODELS = ("rf", "xgb", "dmpnn")
SEEDS = (0, 1, 2, 3, 4)

PREDICTION_COLUMNS: dict[str, str] = {
    "endpoint_id": "string",
    "split": "string",
    "model": "string",
    "seed": "int16",
    "task": "string",
    "partition": "string",       # cal | test - BOTH are predicted; Phase 5 needs cal
    "row_index": "int32",        # positional into artifacts/processed/v2/{endpoint}.parquet
    "y_true": "float64",
    "y_pred": "float64",         # value (regression) or P(y=1) (classification)
    "p_true": "float64",         # P(true class); NaN for regression
    "censored": "int8",
    "split_sha256": "string",
    "config_sha256": "string",
}

RESIDUAL_COLUMNS: dict[str, str] = {
    "endpoint_id": "string",
    "split": "string",
    "model": "string",
    "seed": "int16",
    "partition": "string",
    "row_index": "int32",
    "residual": "float64",       # y_true - y_pred, or 1 - p_true
    "abs_residual": "float64",
    "censored": "int8",
    "score_kind": "string",      # signed_error | one_minus_p_true
}

RUN_RECORD_COLUMNS: dict[str, str] = {
    "endpoint_id": "string", "split": "string", "model": "string", "seed": "int16",
    "n_train_fit": "int32", "n_train_val": "int32", "n_cal": "int32", "n_test": "int32",
    "wall_seconds": "float64", "peak_vram_mb": "float64",
    "peak_rss_mb": "float64",
    "epochs_run": "int16", "early_stop_epoch": "int16",
    "status": "string", "error": "string",
}


def prediction_path(endpoint: str, split: str, model: str, seed: int) -> Path:
    return paths.RESULTS / "predictions" / paths.artifact_name(
        endpoint, split, model, seed, "predictions", "parquet")


def residual_path(endpoint: str, split: str, model: str, seed: int) -> Path:
    return paths.RESULTS / "residuals" / paths.artifact_name(
        endpoint, split, model, seed, "residuals", "parquet")


def load_split(endpoint: str, split: str) -> dict:
    f = paths.RESULTS / "splits" / f"{endpoint}__{split}__indices.json.gz"
    spec = json.loads(gzip.open(f, "rt").read())
    # hash of the split FILE, so a prediction can be proved to belong to the
    # exact indices it came from - not the source parquet's hash
    spec["_file_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    return spec


def make_prediction_frame(*, endpoint: str, split: str, model: str, seed: int,
                          task: str, partition, row_index, y_true, y_pred, censored,
                          split_sha256: str, config_sha256: str) -> pd.DataFrame:
    """Build a frame in the canonical schema. p_true is derived, never passed in."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if task == "classification":
        p_true = np.where(y_true >= 0.5, y_pred, 1.0 - y_pred)
    else:
        p_true = np.full(len(y_true), np.nan)
    df = pd.DataFrame({
        "endpoint_id": endpoint, "split": split, "model": model, "seed": seed,
        "task": task, "partition": np.asarray(partition, dtype=object),
        "row_index": np.asarray(row_index, dtype=np.int32),
        "y_true": y_true, "y_pred": y_pred, "p_true": p_true,
        "censored": np.asarray(censored, dtype=np.int8),
        "split_sha256": split_sha256, "config_sha256": config_sha256,
    })
    return df.astype(PREDICTION_COLUMNS)[list(PREDICTION_COLUMNS)]


def residuals_from_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    task = pred.task.iloc[0]
    if task == "classification":
        resid = 1.0 - pred.p_true.to_numpy()
        kind = "one_minus_p_true"
    else:
        resid = pred.y_true.to_numpy() - pred.y_pred.to_numpy()
        kind = "signed_error"
    df = pd.DataFrame({
        "endpoint_id": pred.endpoint_id, "split": pred.split, "model": pred.model,
        "seed": pred.seed, "partition": pred.partition,
        "row_index": pred.row_index,
        "residual": resid, "abs_residual": np.abs(resid),
        "censored": pred.censored, "score_kind": kind,
    })
    return df.astype(RESIDUAL_COLUMNS)[list(RESIDUAL_COLUMNS)]


def conformal_threshold(cal_scores, alpha: float) -> float:
    """The finite-sample split-conformal threshold: the k-th smallest
    calibration score, k = ceil((n+1)(1-alpha)).

    NOT np.quantile(scores, k/n, method="higher") - that computes a position of
    q*(n-1) and rounds up, which returns the (k+1)-th order statistic and makes
    every interval one order statistic too wide. With n_cal near 700 that biases
    measured coverage upward by about 1/n_cal.
    """
    import numpy as _np
    v = _np.sort(_np.asarray(cal_scores, dtype=float))
    n = len(v)
    if n == 0:
        return _np.nan
    k = int(_np.ceil((n + 1) * (1 - alpha)))
    if k > n:                      # too few calibration points for this alpha
        return _np.inf
    return float(v[k - 1])


RUN_RECORD_ORDER = list(RUN_RECORD_COLUMNS) + ["status", "error"]


def append_run_record(rec: dict, path) -> None:
    """Append one run record, conforming to whatever header the file already has.

    Two trainers appending to one CSV in different column orders corrupts it,
    which is exactly what happened when the D-MPNN sweep started writing to a
    ledger the classical sweep had created. The file's own header is the
    authority; a new file gets RUN_RECORD_ORDER.
    """
    import csv
    path = pathlib.Path(path)
    if path.exists():
        with open(path, newline="") as fh:
            cols = next(csv.reader(fh))
    else:
        cols = RUN_RECORD_ORDER
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fh:
            csv.writer(fh).writerow(cols)
    with open(path, "a", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_MINIMAL).writerow(
            ["" if rec.get(c) is None else rec.get(c, "") for c in cols])


def validate_predictions(df: pd.DataFrame, spec: dict | None = None) -> list[str]:
    """Every way a prediction file can be wrong, checked in one place."""
    problems: list[str] = []
    if list(df.columns) != list(PREDICTION_COLUMNS):
        problems.append(f"columns {list(df.columns)} != schema")
        return problems
    for col, dt in PREDICTION_COLUMNS.items():
        if str(df[col].dtype) != dt:
            problems.append(f"{col}: dtype {df[col].dtype} != {dt}")

    for col in ("row_index", "y_true", "y_pred", "censored"):
        if df[col].isna().any():
            problems.append(f"{col}: {int(df[col].isna().sum())} nulls")
    if df.row_index.duplicated().any():
        problems.append(f"row_index: {int(df.row_index.duplicated().sum())} duplicates")
    if not set(df.censored.unique()) <= {-1, 0, 1}:
        problems.append(f"censored outside -1/0/1: {sorted(df.censored.unique())}")

    task = df.task.iloc[0]
    if task == "classification":
        if not df.y_pred.between(0, 1).all():
            problems.append("classification y_pred outside [0, 1]")
        if df.p_true.isna().any():
            problems.append("classification p_true has nulls")
        expect = np.where(df.y_true >= 0.5, df.y_pred, 1.0 - df.y_pred)
        if not np.allclose(df.p_true, expect, equal_nan=True):
            problems.append("p_true inconsistent with y_true and y_pred")
        if not set(df.y_true.unique()) <= {0.0, 1.0}:
            problems.append("classification y_true not binary")
    elif not df.p_true.isna().all():
        problems.append("regression p_true should be all NaN")

    if not set(df.partition.unique()) <= {"cal", "test"}:
        problems.append(f"partition outside cal/test: {sorted(df.partition.unique())}")

    if spec is not None:
        for part in ("cal", "test"):
            want = sorted(spec["indices"][part])
            got = sorted(df.row_index[df.partition == part].tolist())
            if got != want:
                problems.append(f"{part} row_index does not match the split "
                                f"({len(got)} rows vs {len(want)})")
        want_hash = spec.get("_file_sha256")
        if want_hash and df.split_sha256.iloc[0] != want_hash:
            problems.append("split_sha256 does not match the split file")
    return problems
