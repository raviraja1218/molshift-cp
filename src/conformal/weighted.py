"""Phase 6.4: covariate-shift-weighted conformal prediction.

A domain classifier separates training from test inputs, importance weights are
w(x) = g(x)/(1-g(x)), and the calibration quantile is taken under those weights
following Tibshirani et al. 2019. This replicates the approach of
[Laghuvarapu et al. 2023](https://doi.org/10.52202/075280-1641) (CoDrug,
NeurIPS 2023) rather than contributing it - see the Step 2.0 novelty memo.

THE DIAGNOSTIC IS THE POINT. A classifier that separates perfectly - which is
what a UMAP-cluster split produces almost by construction, since Phase 3
measured 0% near-duplicate leakage on 50 of 51 umap pairs - yields weights whose
effective sample size collapses. ESS is reported for every configuration so the
degeneracy is visible rather than averaged away.

Three corrections over the first implementation, each forced by a failed check:

1. WHICH MOLECULES ARE CLASS 1. v1 fit train vs (cal + test). Calibration
   molecules are drawn from the TRAINING distribution - reweighting them to
   resemble test is the entire method - so they belong with train, and are
   scored out-of-sample by fold models that never saw them. v1's weights were
   misspecified for every shifted regime.

2. REGULARISATION. v1 used C=1.0 on 2048 raw bits and returned ESS fraction
   0.13 on random splits at AUROC 0.53: no signal, yet 87% of the calibration
   set destroyed. That is confident fitting of fold noise. C is now chosen per
   endpoint-split by out-of-fold log loss on the domain task itself, which is
   blind to any coverage outcome - not tuned until the validation gate passes.

3. TIE HANDLING. With constant weights `need` falls exactly on cumw[k-1], and
   drift in the cumulative sum (relative error ~ n*eps) can push it above,
   costing one order statistic - the same off-by-one this project proved in
   crepes in Phase 5.2. A relative tolerance of 1e-11 sits about two orders
   above that drift at n=2000 and eight orders below any non-degenerate weight
   share, so it resolves ties downward without crossing a real boundary.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss

from src.common import paths
from src.conformal import core as C
from src.models import schema as S

FEAT = paths.ARTIFACTS / "features"
K_FOLD = 5
C_GRID = (0.001, 0.01, 0.1, 1.0)
W_CLIP = 1e6
TIE_TOL = 1e-11


def bits_for(eid: str) -> np.ndarray:
    side = json.loads((FEAT / f"{eid}__features.json").read_text())
    packed = np.load(FEAT / f"{eid}__ecfp4.npy")
    return np.unpackbits(packed, axis=1, bitorder="big")[:, :side["n_bits"]]


def _odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return p / (1 - p)


def domain_weights(bits, train_idx, cal_idx, test_idx):
    """Weights for cal and test molecules, plus classifier diagnostics.

    The classifier separates TRAIN from TEST only. Test molecules get
    out-of-fold probabilities; calibration molecules are never in the fit and
    are scored by the average of the fold models.
    """
    X = np.vstack([bits[train_idx], bits[test_idx]]).astype(np.float32)
    Xcal = bits[cal_idx].astype(np.float32)
    y = np.r_[np.zeros(len(train_idx)), np.ones(len(test_idx))]
    folds = list(StratifiedKFold(n_splits=K_FOLD, shuffle=True,
                                 random_state=0).split(X, y))

    best_c, best_ll, p_oof = None, np.inf, None
    for c in C_GRID:
        p = np.zeros(len(y))
        for tr, te in folds:
            clf = LogisticRegression(max_iter=300, C=c, solver="liblinear")
            clf.fit(X[tr], y[tr])
            p[te] = clf.predict_proba(X[te])[:, 1]
        ll = log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
        if ll < best_ll:
            best_c, best_ll, p_oof = c, ll, p

    pc = np.zeros(len(cal_idx))
    for tr, _ in folds:
        clf = LogisticRegression(max_iter=300, C=best_c, solver="liblinear")
        clf.fit(X[tr], y[tr])
        pc += clf.predict_proba(Xcal)[:, 1]
    pc /= len(folds)

    auc = float(roc_auc_score(y, p_oof)) if len(np.unique(y)) > 1 else np.nan
    w_cal = np.clip(_odds(pc), 1e-6, W_CLIP)
    w_test = np.clip(_odds(p_oof[len(train_idx):]), 1e-6, W_CLIP)
    del X, Xcal
    return w_cal, w_test, auc, best_c, float(best_ll)


def weighted_threshold(cal_score, cal_w, test_w, alpha: float):
    """Tibshirani et al. weighted conformal quantile, one per test molecule."""
    order = np.argsort(cal_score, kind="mergesort")
    s, w = cal_score[order], cal_w[order]
    cumw = np.cumsum(w)
    W = cumw[-1]
    need = (1.0 - alpha) * (W + np.asarray(test_w, dtype=float))
    need = need - TIE_TOL * np.maximum(W, need)      # resolve exact ties down
    k = np.searchsorted(cumw, need, side="left")
    q = np.where(k < len(s), s[np.clip(k, 0, len(s) - 1)], np.inf)
    return q, int((k >= len(s)).sum())


def ess(w) -> float:
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else np.nan


def main() -> None:
    sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    pairs = sizes[sizes.n_units.notna()][["endpoint_id", "split"]]
    rows, t0 = [], time.perf_counter()
    outdir = paths.RESULTS / "weighted"
    outdir.mkdir(parents=True, exist_ok=True)

    for n, pair in enumerate(pairs.itertuples()):
        eid, split = pair.endpoint_id, pair.split
        tab = pd.read_parquet(paths.PROCESSED / "v2" / f"{eid}.parquet",
                              columns=["task"])
        if tab.task.iloc[0] != "regression":
            continue
        spec = S.load_split(eid, split)
        tr = np.asarray(spec["indices"]["train"])
        cal = np.asarray(spec["indices"]["cal"])
        te = np.asarray(spec["indices"]["test"])
        if len(cal) < 40 or len(te) < 40:
            continue
        bits = bits_for(eid)
        w_cal, w_test, auc, c_sel, ll = domain_weights(bits, tr, cal, te)
        del bits
        per_mol = []

        for fam in ("rf", "xgb", "dmpnn"):
            for seed in S.SEEDS:
                f = S.prediction_path(eid, split, fam, seed)
                if not f.exists():
                    continue
                p = pd.read_parquet(f, columns=["partition", "row_index",
                                                "y_true", "y_pred", "censored"])
                p = p[p.censored == 0]
                pc = p[p.partition == "cal"].set_index("row_index").reindex(cal)
                pt = p[p.partition == "test"].set_index("row_index").reindex(te)
                ok_c = pc.y_true.notna().to_numpy()
                ok_t = pt.y_true.notna().to_numpy()
                sc = np.abs(pc.y_true.to_numpy() - pc.y_pred.to_numpy())[ok_c]
                st = np.abs(pt.y_true.to_numpy() - pt.y_pred.to_numpy())[ok_t]
                wc, wt = w_cal[ok_c], w_test[ok_t]
                if len(sc) < 40 or len(st) < 40:
                    continue
                for a in C.ALPHAS:
                    q_w, n_inf = weighted_threshold(sc, wc, wt, a)
                    q_v = C.threshold(sc, a)
                    fin = np.isfinite(q_w)
                    per_mol.append(pd.DataFrame({
                        "model": fam, "seed": seed, "alpha": a,
                        "row_index": te[ok_t], "score": st, "w_test": wt,
                        "q_weighted": q_w, "q_vanilla": q_v,
                        "covered_w": (st <= q_w), "covered_v": (st <= q_v)}))
                    rows.append({
                        "endpoint_id": eid, "split": split, "model": fam,
                        "seed": seed, "alpha": a, "variant": "weighted",
                        "auroc_domain": auc, "c_selected": c_sel, "logloss": ll,
                        "ess_cal": ess(wc), "ess_frac": ess(wc) / len(wc),
                        "w_median": float(np.median(wc)),
                        "w_p99": float(np.quantile(wc, 0.99)),
                        "w_max": float(wc.max()),
                        "coverage": float((st <= q_w).mean()),
                        "coverage_vanilla": float((st <= q_v).mean()),
                        "mean_width": float(np.mean(2 * q_w[fin])) if fin.any() else np.inf,
                        "mean_width_vanilla": float(2 * q_v),
                        "n_infinite_q": n_inf, "n_cal": len(sc), "n_test": len(st),
                    })
        if per_mol:
            pd.concat(per_mol, ignore_index=True).to_parquet(
                outdir / f"{eid}__{split}__weighted.parquet", index=False)
        if (n + 1) % 30 == 0:
            print(f"  {n+1}/{len(pairs)} pairs, {time.perf_counter()-t0:.0f}s",
                  flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(paths.RESULTS / "metrics" / "weight_diagnostics.csv", index=False)
    ORDER = ["random", "scaffold", "temporal", "butina", "umap"]
    s = r[r.alpha == 0.10]

    print(f"\ncells: {len(r):,}  pairs: {r.groupby(['endpoint_id','split']).ngroups}")
    print("\n=== DOMAIN CLASSIFIER AND WEIGHT DEGENERACY ===")
    print(s.groupby("split").agg(
        auroc=("auroc_domain", "median"), c_sel=("c_selected", "median"),
        ess_frac=("ess_frac", "median"), ess_cal=("ess_cal", "median"),
        w_max=("w_max", "median"), n_inf_q=("n_infinite_q", "sum")
        ).reindex(ORDER).round(4).to_string())

    print("\n=== COVERAGE: weighted vs vanilla, nominal 0.90 ===")
    print(s.groupby("split")[["coverage", "coverage_vanilla"]]
           .mean().reindex(ORDER).round(4).to_string())
    print("\n=== WIDTH COST ===")
    ww = s.groupby("split")[["mean_width", "mean_width_vanilla"]].median().reindex(ORDER)
    ww["ratio"] = ww.mean_width / ww.mean_width_vanilla
    print(ww.round(3).to_string())

    print("\n=== VALIDATION GATE: random splits must reduce to vanilla ===")
    rnd = s[s.split == "random"]
    gap = (rnd.coverage - rnd.coverage_vanilla).abs().mean()
    print(f"  median AUROC         {rnd.auroc_domain.median():.4f}  (0.5 = no shift)")
    print(f"  median ESS fraction  {rnd.ess_frac.median():.4f}  (1.0 = uniform)")
    print(f"  coverage weighted    {rnd.coverage.mean():.4f}")
    print(f"  coverage vanilla     {rnd.coverage_vanilla.mean():.4f}")
    print(f"  mean |difference|    {gap:.4f}")
    print(f"  GATE: {'PASS' if gap < 0.005 else 'FAIL'}  (threshold 0.005)")
    print(f"\nwrote results/metrics/weight_diagnostics.csv")


if __name__ == "__main__":
    main()
