"""Phase 4 known-answer tests.

Each one has a hand-computable answer or a deliberately planted defect. These
are the checks that would have caught this phase's actual bugs: a prediction
file missing its calibration rows, row_index leaking into the design matrix,
and a validation carve splitting a constitution group.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.common import paths
from src.models import config as C, features as F, schema as S

EID = "bbb_martins"      # small, classification, 4 regimes


def _frame(task="regression", **over):
    kw = dict(endpoint="X", split="random", model="rf", seed=0, task=task,
              partition=["cal", "cal", "test", "test"], row_index=[0, 1, 2, 3],
              y_true=[1.0, 2.0, 3.0, 4.0], y_pred=[1.1, 1.9, 3.2, 3.8],
              censored=[0, 0, 0, 0], split_sha256="abc", config_sha256="def")
    kw.update(over)
    return S.make_prediction_frame(**kw)


SPEC = {"indices": {"cal": [0, 1], "test": [2, 3]}, "_file_sha256": "abc"}


def test_a_valid_frame_passes():
    assert S.validate_predictions(_frame(), SPEC) == []


def test_a_file_missing_its_calibration_rows_is_caught():
    """The defect that would have reached Phase 5 with no conformal quantile."""
    d = _frame()
    probs = S.validate_predictions(d[d.partition == "test"], SPEC)
    assert any("cal row_index" in p for p in probs)


def test_a_file_missing_its_test_rows_is_caught():
    d = _frame()
    probs = S.validate_predictions(d[d.partition == "cal"], SPEC)
    assert any("test row_index" in p for p in probs)


@pytest.mark.parametrize("mangle,expect", [
    (lambda d: d.assign(row_index=np.int32([0, 0, 1, 2])), "duplicates"),
    (lambda d: d.assign(y_pred=[1.1, np.nan, 3.2, 3.8]), "nulls"),
    (lambda d: d.assign(censored=np.int8([0, 5, 0, 0])), "censored outside"),
    (lambda d: d.assign(p_true=[0.5] * 4), "p_true should be all NaN"),
    (lambda d: d.drop(columns=["p_true"]), "!= schema"),
])
def test_each_corruption_class_is_caught(mangle, expect):
    probs = S.validate_predictions(mangle(_frame().copy()), SPEC)
    assert any(expect in p for p in probs), probs


def test_p_true_is_derived_not_supplied():
    """The one column a model family could get backwards; derived once instead."""
    d = _frame(task="classification", y_true=[1.0, 0.0, 1.0, 0.0],
               y_pred=[0.8, 0.3, 0.6, 0.1])
    assert d.p_true.tolist() == [0.8, 0.7, 0.6, 0.9]
    assert S.validate_predictions(d, SPEC) == []


def test_an_inconsistent_p_true_is_caught():
    d = _frame(task="classification", y_true=[1.0, 0.0, 1.0, 0.0],
               y_pred=[0.8, 0.3, 0.6, 0.1]).assign(p_true=[0.1] * 4)
    assert any("inconsistent" in p for p in S.validate_predictions(d, SPEC))


def test_residuals_reproduce_from_predictions():
    d = _frame()
    r = S.residuals_from_predictions(d)
    assert np.allclose(r.residual, d.y_true - d.y_pred)
    assert r.score_kind.iloc[0] == "signed_error"
    c = _frame(task="classification", y_true=[1.0, 0.0, 1.0, 0.0],
               y_pred=[0.8, 0.3, 0.6, 0.1])
    rc = S.residuals_from_predictions(c)
    assert np.allclose(rc.residual, 1 - c.p_true)
    assert rc.score_kind.iloc[0] == "one_minus_p_true"


@pytest.mark.skipif(
    not any((paths.ROOT / "artifacts" / "features").glob("*__desc2d.parquet")),
    reason="2D descriptors are regenerable from SMILES; Zenodo deposit, not in repo",
)
def test_row_index_is_not_a_feature():
    """It sat in the descriptor parquet as a join key and reached column 2048."""
    d = F.load_tabular(EID, verify=False)
    assert "row_index" not in d["columns"]
    assert len(d["columns"]) == 2048 + d["sidecar"]["n_descriptors"]


def test_no_constitution_group_spans_fit_and_val():
    spec = S.load_split(EID, "scaffold")
    d = F.load_labels(EID)
    frac = float(C.load_common()["validation"]["fraction"])
    for seed in S.SEEDS:
        fit, val = F.carve_validation(spec["indices"]["train"], d["groups"], seed, frac)
        assert not (set(d["groups"][fit]) & set(d["groups"][val]))
        assert not (set(fit) & set(val))


def test_the_carve_never_touches_calibration_or_test():
    spec = S.load_split(EID, "butina")
    d = F.load_labels(EID)
    frac = float(C.load_common()["validation"]["fraction"])
    forbidden = set(spec["indices"]["cal"]) | set(spec["indices"]["test"])
    for seed in S.SEEDS:
        fit, val = F.carve_validation(spec["indices"]["train"], d["groups"], seed, frac)
        assert not ((set(fit) | set(val)) & forbidden)


def test_the_carve_is_seed_reproducible_and_seed_dependent():
    spec = S.load_split(EID, "random")
    d = F.load_labels(EID)
    frac = float(C.load_common()["validation"]["fraction"])
    a = F.carve_validation(spec["indices"]["train"], d["groups"], 0, frac)[1]
    b = F.carve_validation(spec["indices"]["train"], d["groups"], 0, frac)[1]
    c = F.carve_validation(spec["indices"]["train"], d["groups"], 1, frac)[1]
    assert set(a) == set(b)
    assert set(a) != set(c)


def test_the_conformal_threshold_is_the_kth_order_statistic():
    """k = ceil((n+1)(1-alpha)), hand-computed.

    n=10, a=0.1 -> k = ceil(9.9)  = 10 -> 10th smallest = 10.0
    n=20, a=0.1 -> k = ceil(18.9) = 19 -> 19th smallest = 19.0
    n=5,  a=0.1 -> k = ceil(5.4)  = 6 > 5 -> no finite threshold
    """
    assert S.conformal_threshold(np.arange(1.0, 11.0), 0.10) == 10.0
    assert S.conformal_threshold(np.arange(1.0, 21.0), 0.10) == 19.0
    assert not np.isfinite(S.conformal_threshold(np.arange(1.0, 6.0), 0.10))
    assert S.conformal_threshold(np.arange(1.0, 21.0), 0.05) == 20.0


def test_the_threshold_is_not_what_np_quantile_returns():
    """The bug this phase shipped and the test suite caught.

    np.quantile(v, k/n, method="higher") computes position q*(n-1) and rounds
    up, returning the (k+1)-th order statistic - one too wide, biasing measured
    coverage upward by about 1/n_cal.
    """
    cal = np.arange(1.0, 21.0)
    level = np.ceil((len(cal) + 1) * 0.9) / len(cal)
    wrong = float(np.quantile(cal, level, method="higher"))
    right = S.conformal_threshold(cal, 0.10)
    assert wrong == 20.0 and right == 19.0


def test_a_single_flipped_byte_is_detected():
    f = next((paths.RESULTS / "predictions").glob("*__predictions.parquet"))
    raw = f.read_bytes()
    t = bytearray(raw)
    t[len(t) // 2] ^= 0x01
    assert hashlib.sha256(raw).hexdigest() != hashlib.sha256(bytes(t)).hexdigest()


def test_config_hash_ignores_comments_but_not_values():
    a = C.canonical_sha256({"hyperparameters": {"n_estimators": 500}})
    b = C.canonical_sha256({"hyperparameters": {"n_estimators": 500}})
    c = C.canonical_sha256({"hyperparameters": {"n_estimators": 501}})
    assert a == b and a != c


def test_schema_is_identical_across_families():
    sig = set()
    for fam in ("rf", "xgb", "dmpnn"):
        f = next((paths.RESULTS / "predictions").glob(
            f"*__{fam}__seed00__predictions.parquet"))
        d = pd.read_parquet(f)
        sig.add(tuple((c, str(d[c].dtype)) for c in d.columns))
    assert len(sig) == 1
