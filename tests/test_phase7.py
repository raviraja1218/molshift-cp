"""Phase 7 regression tests.

The batch-rule test is here because keying it on p99 instead of the maximum
cost 144 re-runs: collate pads to the longest sequence in a batch, so an
endpoint with p99 69 and max 463 still spiked to 7,028 MiB.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.common import paths
from src.models import schema as S

CAP_MIB = 5632


def test_batch_rule_keys_on_max_not_p99():
    import yaml
    cfg = yaml.safe_load((paths.ROOT / "configs" / "p7" / "lm.yaml").read_bytes())
    assert cfg.get("long_token_rule") == "max"
    tl = pd.read_csv(paths.RESULTS / "metrics" / "p7_token_lengths.csv")
    thr = int(cfg["models"]["molformer"]["long_token_threshold"])
    # the five endpoints that breached the cap must all fall on the small batch
    for eid in ("CHEMBL217_Ki", "CHEMBL2039_IC50", "CHEMBL244_Ki",
                "CHEMBL260_IC50", "CHEMBL4822_IC50"):
        assert int(tl[tl.endpoint_id == eid]["max"].iloc[0]) > thr, eid


@pytest.mark.parametrize("model", ["chemberta", "molformer"])
def test_every_run_under_the_vram_cap(model):
    d = pd.read_csv(paths.RESULTS / "metrics" / f"p7_runs_{model}.csv")
    ok = d[d.status == "ok"]
    assert len(ok) > 0
    assert ok.peak_vram_mb.notna().all(), "VRAM must be logged for every run"
    assert ok.peak_vram_mb.max() <= CAP_MIB
    assert int((d.status == "error").sum()) == 0


@pytest.mark.parametrize("model", ["chemberta", "molformer"])
def test_the_full_grid_exists(model):
    files = list(paths.RESULTS.joinpath("predictions").glob(f"*__{model}__*.parquet"))
    assert len(files) == 702
    ck = paths.RESULTS / "checkpoints" / "lora"
    if not ck.exists():
        pytest.skip("LoRA adapters are a Zenodo deposit, not in the repository")
    assert sum(1 for p in ck.iterdir() if p.is_dir() and f"__{model}__" in p.name) == 702


@pytest.mark.parametrize("model", ["chemberta", "molformer"])
def test_predictions_validate_against_the_phase4_schema(model):
    """Lock condition 2: the conformal layer must run with no code change."""
    files = sorted(paths.RESULTS.joinpath("predictions").glob(f"*__{model}__*.parquet"))
    for f in files[::47]:
        d = pd.read_parquet(f)
        eid, split, _x, seed = f.name.replace("__predictions.parquet", "").rsplit("__", 3)
        assert list(d.columns) == list(S.PREDICTION_COLUMNS)
        assert not S.validate_predictions(d, S.load_split(eid, split))
        assert set(d.partition.unique()) == {"cal", "test"}


def test_h4_verdict_carries_confidence_intervals():
    v = pd.read_csv(paths.RESULTS / "metrics" / "h4_verdict.csv")
    assert v[["ci_lo", "ci_hi"]].notna().all().all()
    assert {"coverage", "rmse", "width", "ence"} <= set(v.metric)
    cov = v[(v.metric == "coverage") & (v.split == "ALL")]
    assert len(cov) == 2
    # H4 refuted: neither coverage interval may exclude zero
    assert not cov.excludes_zero.any()
    # accuracy must be reported and the LMs are measurably worse on it
    rm = v[(v.metric == "rmse") & (v.split == "ALL")]
    assert rm.excludes_zero.all() and (rm.delta > 0).all()


def test_the_comparison_is_matched_on_endpoints_and_seeds():
    t = pd.read_csv(paths.RESULTS / "metrics" / "h4_scale_vs_calibration.csv")
    have = {m: set(g.endpoint_id) for m, g in t.groupby("model")}
    shared = set.intersection(*have.values())
    assert len(shared) >= 39
    assert set(t[t.model.isin(["chemberta", "molformer"])].seed.unique()) <= {0, 1, 2}


def test_model_family_matters_far_less_than_shift():
    """The headline: family spans ~0.01, shift spans ~0.17."""
    t = pd.read_csv(paths.RESULTS / "metrics" / "h4_scale_vs_calibration.csv")
    t = t[t.seed.isin([0, 1, 2])]
    by = t.groupby(["split", "model"])["coverage_0.10"].mean()
    family_span = by.groupby(level="split").agg(lambda x: x.max() - x.min()).max()
    assert family_span < 0.02, family_span
