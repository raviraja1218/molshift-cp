"""Phase 6 regression tests.

The weighted-quantile tie test is here because the bug it guards against -
`need` landing exactly on cumw[k-1] and floating-point drift pushing it above,
costing one order statistic - has now appeared three times in this project: in
the Phase 4 quantile, in crepes (proved in Phase 5.2) and in the first
weighted implementation. It is silent, it biases coverage upward, and nothing
but a known-answer test catches it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.conformal import core as C
from src.conformal.weighted import TIE_TOL, ess, weighted_threshold


@pytest.mark.parametrize("n", [40, 41, 50, 99, 199, 200, 333, 700, 1001])
@pytest.mark.parametrize("alpha", [0.20, 0.10, 0.05])
@pytest.mark.parametrize("w", [1.0, 0.37, 0.1, 3.0, 12.5, 1e4])
def test_constant_weights_reduce_to_vanilla(n, alpha, w):
    """need = (1-a)(n*w + w) factors w out, so the order statistic is the same."""
    s = np.sort(np.random.default_rng(n).gamma(2.0, 1.0, n))
    q, _ = weighted_threshold(s, np.full(n, w), np.full(5, w), alpha)
    assert np.all(q == C.threshold(s, alpha))


def test_tolerance_crosses_no_real_boundary():
    """With weights spanning six orders, the tolerance must not skip a step."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(50, 800))
        s = np.sort(rng.gamma(2.0, 1.0, n))
        w = 10.0 ** rng.uniform(-3, 3, n)
        wt = float(w.mean())
        q, _ = weighted_threshold(s, w, np.array([wt]), 0.10)
        cum = np.cumsum(w)
        k = int(np.searchsorted(cum, 0.9 * (cum[-1] + wt), side="left"))
        assert q[0] == (s[k] if k < n else np.inf)


def test_tie_tolerance_is_above_accumulation_drift():
    """1e-11 must exceed n*eps at the largest calibration size in the project."""
    assert TIE_TOL > 2000 * np.finfo(float).eps
    assert TIE_TOL < 1e-4 / 2000      # and far below any non-degenerate share


def test_large_test_weight_gives_infinite_not_silently_clipped():
    """Tibshirani: when the test point's own mass dominates, q is +inf."""
    s = np.sort(np.random.default_rng(1).gamma(2.0, 1.0, 500))
    q, n_inf = weighted_threshold(s, np.ones(500), np.array([1e4]), 0.10)
    assert np.isinf(q[0]) and n_inf == 1


def test_noise_weights_do_not_inflate_coverage():
    """Weights uncorrelated with scores leave coverage at nominal."""
    rng = np.random.default_rng(2)
    cov = []
    for _ in range(200):
        sc, st = rng.gamma(2.0, 1.0, 400), rng.gamma(2.0, 1.0, 400)
        lw = rng.normal(0, 1.0, 800)
        o = np.argsort(sc)
        q, _ = weighted_threshold(np.sort(sc), np.exp(lw[:400])[o],
                                  np.exp(lw[400:]), 0.10)
        cov.append((st <= q).mean())
    assert abs(np.mean(cov) - 0.90) < 0.01


def test_ess_bounds():
    assert ess(np.ones(100)) == pytest.approx(100.0)
    assert ess(np.r_[1e6, np.full(99, 1e-6)]) < 1.01


def test_h3_table_cannot_report_abstention_as_repair():
    """Where molecules are refused, the finite-only gain must be the smaller."""
    from src.common import paths
    t = pd.read_csv(paths.RESULTS / "metrics" / "h3_repair.csv")
    s = t[t.frac_inf > 0.01]
    assert len(s) > 0, "no abstaining cells - the guard would be vacuous"
    assert (s.gain_among_finite <= s.gain_as_reported + 1e-12).all()


def test_weighted_coverage_matches_parquets():
    """The diagnostics CSV is derived, so it must agree with its source."""
    import glob
    from src.common import paths
    files = sorted(glob.glob(str(paths.RESULTS / "weighted" / "*__weighted.parquet")))
    assert len(files) == 186
    wd = pd.read_csv(paths.RESULTS / "metrics" / "weight_diagnostics.csv")
    f = files[0]
    eid, split = f.split("/")[-1].replace("__weighted.parquet", "").rsplit("__", 1)
    d = pd.read_parquet(f).groupby(["model", "seed", "alpha"]).covered_w.mean()
    w = wd[(wd.endpoint_id == eid) & (wd.split == split)].set_index(
        ["model", "seed", "alpha"]).coverage
    assert np.allclose(d.reindex(w.index), w, atol=1e-12)
