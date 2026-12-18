"""Phase 8 regression tests.

The |spread| test is here because the first version of the H3 comparison used
signed spread, under which a variant that overshoots to the opposite sign scores
as a large improvement. Two of four variants changed verdict when it was fixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common import paths

M = paths.RESULTS / "metrics"


def test_yscramble_is_chance():
    d = pd.read_csv(M / "null_yscramble.csv")
    r = d[d.task == "regression"]
    assert len(d) == 2340
    assert r.r2.median() < 0
    assert (r.r2 > 0.05).sum() == 0
    assert abs(d[d.task == "classification"].auroc.median() - 0.5) < 0.02
    # leakage would be systematic per endpoint, not scattered
    frac = r.groupby("endpoint_id").r2.apply(lambda x: (x > 0.001).mean())
    assert (frac > 0.5).sum() == 0


def test_yscramble_coverage_is_nominal():
    """The load-bearing one: conformal correct when the model knows nothing."""
    d = pd.read_csv(M / "null_yscramble.csv")
    rnd = d[d.split == "random"]
    for a, nom in (("0.20", 0.80), ("0.10", 0.90), ("0.05", 0.95)):
        assert abs(rnd[f"coverage_{a}"].mean() - nom) < 0.02


def test_shift_permutation_collapses_the_slope():
    d = pd.read_csv(M / "null_shift_permutation.csv")
    assert d.slope_observed.mean() < -0.008
    assert abs(d.slope_permuted_mean.mean()) < 0.001
    assert abs(d.slope_observed.mean()) > 100 * abs(d.slope_permuted_mean.mean())


def test_duplicate_injection_both_arms():
    d = pd.read_csv(M / "null_duplicate_injection.csv")
    pos = d[(d.band_lo >= 0.90) & (d.n_injected > 0)]
    neg = d[(d.band_lo < 0.90) & (d.n_injected > 0)]
    assert pos.n_detected.sum() / pos.n_injected.sum() >= 0.95
    # the negative arm: a detector that flags everything is not a detector
    assert neg.n_detected.sum() / neg.n_injected.sum() <= 0.05


def test_the_headline_survives_every_shift_k():
    k = pd.read_csv(M / "ablations" / "shift_k.csv")
    g = k.groupby("k").slope.mean()
    assert set(g.index) == {1, 5, 10, 25}
    assert (g < -0.00827).all(), "every k must stay outside the Phase 6 null band"
    assert (g - g.loc[5]).abs().max() < 0.1 * abs(g.loc[5])


def test_calibration_size_barely_matters():
    c = pd.read_csv(M / "ablations" / "calibration_size.csv")
    g = c.groupby("cal_fraction")[["coverage", "slope"]].mean()
    assert abs(g.loc[0.25, "coverage"] - g.loc[1.00, "coverage"]) < 0.01
    assert abs(g.loc[0.25, "slope"] - g.loc[1.00, "slope"]) < 0.001


def test_statistics_name_their_correction_in_the_file():
    """Lock condition 5: named in the output, not only in the code."""
    t = pd.read_csv(M / "final_statistics.csv")
    fam = t[t.tier != "exploratory"]
    assert (fam.correction == "holm-bonferroni").all()
    assert fam.p_corrected.notna().all()
    assert (fam.p_corrected >= fam.p_raw).all(), "correction must not shrink a p-value"


def test_the_tiers_are_not_reversed():
    """H2's FAILED statistic is confirmatory; the one that worked is not."""
    t = pd.read_csv(M / "final_statistics.csv")
    conf = t[t.tier == "confirmatory"]
    assert len(conf) == 1 and conf.hypothesis.iloc[0] == "H2"
    assert conf.p_corrected.iloc[0] > 0.05, "the confirmatory test failed; it must stay failed"
    expl = t[t.tier == "exploratory"]
    assert (expl.hypothesis == "H2").any()


def test_h3_is_measured_on_distance_from_zero():
    t = pd.read_csv(M / "final_statistics.csv")
    h3 = t[t.hypothesis == "H3"]
    assert h3.comparison.str.contains(r"\|conditional spread\|").all()
    # Mondrian must be significant; neither normalised variant may be
    assert h3[h3.comparison.str.contains("Mondrian")].p_corrected.iloc[0] < 0.05
    norm = h3[h3.comparison.str.contains("normalised")]
    assert len(norm) == 2 and (norm.p_corrected > 0.05).all()


def test_h4_stays_refuted():
    t = pd.read_csv(M / "final_statistics.csv")
    h4 = t[t.hypothesis == "H4"]
    assert len(h4) == 2 and (h4.p_corrected > 0.05).all()
