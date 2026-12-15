"""Phase 7.5: H4 - is a pre-trained language model better calibrated OOD?

Reports ACCURACY and CALIBRATION as separate quantities, because the plan's
stated most-interesting outcome is a model that matches on RMSE while being
worse calibrated, and that dissociation is invisible if the two are collapsed.

Three calibration measures, each answering a different question:
  - conformal coverage : does the guarantee hold, and how far does it drift
                         with shift? The Phase 5 layer, applied unchanged.
  - conformal efficiency: at matched coverage, how wide are the intervals? A
                         model can hold coverage by being vague.
  - ENCE               : does the model's own uncertainty track its error? The
                         ensemble spread over seeds, binned, against realised
                         RMSE. Conformal coverage can be perfect while the
                         underlying uncertainty is uninformative.

The conformal module is imported and not modified; its git hash is checked
against the Phase 5 lock at 7.5's gate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import paths
from src.conformal import core as C
from src.models import schema as S

OUT = paths.RESULTS / "metrics" / "h4_scale_vs_calibration.csv"
LM_MODELS = ("chemberta", "molformer")
BASE_MODELS = ("rf", "xgb", "dmpnn")
ORDER = ["random", "scaffold", "temporal", "butina", "umap"]
N_BINS = 10


def ence(sigma, abs_err, n_bins: int = N_BINS) -> float:
    """Expected Normalised Calibration Error over equal-count sigma bins."""
    s, e = np.asarray(sigma, float), np.asarray(abs_err, float)
    ok = np.isfinite(s) & np.isfinite(e) & (s > 0)
    s, e = s[ok], e[ok]
    if len(s) < n_bins * 5:
        return np.nan
    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-12
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n_bins - 1)
    terms = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() < 3:
            continue
        rmse = float(np.sqrt(np.mean(e[m] ** 2)))
        mu = float(np.mean(s[m]))
        if mu > 0:
            terms.append(abs(rmse - mu) / mu)
    return float(np.mean(terms)) if terms else np.nan


def load_family(model: str) -> pd.DataFrame:
    """Per-run predictions for one model family, regression endpoints only."""
    rows = []
    for f in sorted(paths.RESULTS.joinpath("predictions")
                    .glob(f"*__{model}__*__predictions.parquet")):
        if "dmpnn_ens" in f.name:
            continue
        d = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "task", "partition", "row_index",
                                        "y_true", "y_pred", "censored"])
        if d.task.iloc[0] != "regression":
            continue
        rows.append(d[d.censored == 0])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def per_run(d: pd.DataFrame, sigma: pd.DataFrame | None) -> list[dict]:
    out = []
    for (eid, split, model, seed), g in d.groupby(
            ["endpoint_id", "split", "model", "seed"], sort=False):
        cal = g[g.partition == "cal"]
        te = g[g.partition == "test"]
        if len(cal) < 40 or len(te) < 40:
            continue
        sc = np.abs(cal.y_true - cal.y_pred).to_numpy()
        st = np.abs(te.y_true - te.y_pred).to_numpy()
        rec = {"endpoint_id": eid, "split": split, "model": model, "seed": seed,
               "n_cal": len(sc), "n_test": len(st),
               "rmse": float(np.sqrt(np.mean(st ** 2))),
               "mae": float(np.mean(st))}
        for a in C.ALPHAS:
            q = C.threshold(sc, a)
            rec[f"coverage_{a:.2f}"] = float((st <= q).mean())
            rec[f"width_{a:.2f}"] = float(2 * q)
        if sigma is not None:
            s = sigma[(sigma.endpoint_id == eid) & (sigma.split == split)
                      & (sigma.model == model)]
            if len(s):
                m = te[["row_index"]].merge(s, on="row_index", how="left")
                rec["ence"] = ence(m.sigma.to_numpy(), st)
        out.append(rec)
    return out


MATCHED_SEEDS = (0, 1, 2)


def ensemble_sigma(d: pd.DataFrame) -> pd.DataFrame:
    """Spread across seeds, the model's own uncertainty - no extra training.

    Restricted to seeds 0-2 for EVERY family. The language-model arm runs three
    seeds against the classical arm's five (the plan's declared resource
    asymmetry), and spread estimated from three draws is systematically noisier
    than from five. Comparing ENCE across different seed counts would measure
    the seed count as much as the model.
    """
    t = d[(d.partition == "test") & (d.seed.isin(MATCHED_SEEDS))]
    g = (t.groupby(["endpoint_id", "split", "model", "row_index"])
          .y_pred.std(ddof=1).rename("sigma").reset_index())
    return g[g.sigma.notna()]


def main() -> None:
    frames, sig = [], []
    for m in (*LM_MODELS, *BASE_MODELS):
        d = load_family(m)
        if d.empty:
            print(f"  {m:10s} no predictions, skipped")
            continue
        s = ensemble_sigma(d)
        print(f"  {m:10s} {d.endpoint_id.nunique():2d} endpoints, "
              f"{d.groupby(['endpoint_id','split','seed']).ngroups:4d} runs, "
              f"sigma rows {len(s):,}", flush=True)
        frames += per_run(d, s)
        sig.append(s)
    t = pd.DataFrame(frames)
    t["family"] = np.where(t.model.isin(LM_MODELS), "language model", "classical")
    t.to_csv(OUT, index=False)

    print(f"\ncells {len(t):,}  models {sorted(t.model.unique())}")
    # Matched endpoints AND matched seeds. A model that has finished only the
    # large endpoints would otherwise appear better or worse than the rest for
    # reasons of endpoint mix alone - the comparison must be like-for-like.
    have = {mo: set(g.endpoint_id) for mo, g in t.groupby("model")}
    shared = set.intersection(*have.values()) if have else set()
    m = t[t.seed.isin(MATCHED_SEEDS) & t.endpoint_id.isin(shared)]
    print(f"\nper model: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(have.items())))
    print(f"matched endpoints: {len(shared)}   matched seeds: {MATCHED_SEEDS}")
    print(f"comparison cells: {len(m):,} of {len(t):,}")
    if len(shared) < 5:
        print("  WARNING: too few shared endpoints for the comparison to mean much")
    print("\n=== ACCURACY: test RMSE, median over runs ===")
    print(m.pivot_table(index="split", columns="model", values="rmse",
                        aggfunc="median").reindex(ORDER).round(4).to_string())
    print("\n=== CALIBRATION: conformal coverage at nominal 0.90 ===")
    print(m.pivot_table(index="split", columns="model", values="coverage_0.10")
           .reindex(ORDER).round(4).to_string())
    print("\n=== EFFICIENCY: mean interval width at 0.90, median over runs ===")
    print(m.pivot_table(index="split", columns="model", values="width_0.10",
                        aggfunc="median").reindex(ORDER).round(3).to_string())
    if "ence" in t:
        print("\n=== ENCE: does the model's own uncertainty track its error? ===")
        print(m.pivot_table(index="split", columns="model", values="ence",
                            aggfunc="median").reindex(ORDER).round(4).to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
