"""Phase 8.1: y-scrambling null control.

Labels are permuted within each endpoint and the pipeline re-run. Features,
splits, shift values and the conformal layer are untouched, so exactly one
question is isolated: does label information reach the model through anything
other than the labels?

Two expectations, both recorded in reports/phase8_nulls.md before this ran:
chance accuracy, and - the one that matters - nominal conformal coverage. Chance
accuracy only rules out feature-label leakage. Nominal coverage on scrambled
labels tests the conformal layer in the zero-signal case, where calibration
residuals are enormous and the intervals must be very wide and still cover.

Results go to results/metrics/null_yscramble.csv as a summary, NOT to
results/predictions/. Five modules locate predictions by globbing
`*__predictions.parquet`; a scrambled file in that directory would be picked up
silently by any re-run of the Phase 5 or 6 analyses.
"""
from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np
import pandas as pd
import yaml

from src.common import hashing, paths
from src.conformal import core as C
from src.models import features as F
from src.models import schema as S

OUT = paths.RESULTS / "metrics" / "null_yscramble.csv"
COLUMNS = ["endpoint_id", "split", "model", "seed", "task", "scrambled",
           "n_train", "n_cal", "n_test", "label_sd", "test_sd", "rmse", "r2", "auroc",
           "coverage_0.20", "coverage_0.10", "coverage_0.05",
           "width_0.20", "width_0.10", "width_0.05", "wall_seconds"]


def scramble(y, censored, eid: str, seed: int):
    """Permute labels within the endpoint, deterministically.

    The censored flag is a property of the measurement, so it travels with its
    label. The permutation is seeded from the endpoint name and the seed, so a
    resumed run reproduces the same scramble rather than quietly making a new
    one.
    """
    h = int(hashlib.sha256(eid.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng((h + seed * 7919) % (2**32))
    p = rng.permutation(len(y))
    return y[p], censored[p]


def fit_predict(model: str, task: str, Xf, yf, Xv, yv, Xc, Xt, seed: int, cfg: dict):
    hp = dict(cfg["hyperparameters"])
    if model == "rf":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        kw = dict(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"],
                  min_samples_split=hp["min_samples_split"],
                  min_samples_leaf=hp["min_samples_leaf"],
                  max_features=hp["max_features"], bootstrap=hp["bootstrap"],
                  n_jobs=hp["n_jobs"], random_state=seed)
        m = (RandomForestRegressor(criterion=hp["criterion_regression"], **kw)
             if task == "regression" else
             RandomForestClassifier(criterion=hp["criterion_classification"], **kw))
        m.fit(Xf, yf)
        pc = m.predict(Xc) if task == "regression" else m.predict_proba(Xc)[:, 1]
        pt = m.predict(Xt) if task == "regression" else m.predict_proba(Xt)[:, 1]
        return pc, pt
    from xgboost import XGBClassifier, XGBRegressor
    kw = dict(n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"],
              max_depth=hp["max_depth"], min_child_weight=hp["min_child_weight"],
              subsample=hp["subsample"], colsample_bytree=hp["colsample_bytree"],
              reg_lambda=hp["reg_lambda"], reg_alpha=hp["reg_alpha"],
              gamma=hp["gamma"], tree_method=hp["tree_method"],
              device=hp["device"], n_jobs=hp["n_jobs"], random_state=seed,
              early_stopping_rounds=hp["early_stopping_rounds"])
    m = (XGBRegressor(objective=hp["objective_regression"],
                      eval_metric=hp["eval_metric_regression"], **kw)
         if task == "regression" else
         XGBClassifier(objective=hp["objective_classification"],
                       eval_metric=hp["eval_metric_classification"], **kw))
    m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
    pc = m.predict(Xc) if task == "regression" else m.predict_proba(Xc)[:, 1]
    pt = m.predict(Xt) if task == "regression" else m.predict_proba(Xt)[:, 1]
    return pc, pt


def run_one(eid, split, model, seed, tab, spec, cfg, val_frac) -> dict:
    t0 = time.perf_counter()
    y_s, cen_s = scramble(tab["y"], tab["censored"], eid, seed)
    task = tab["task"]
    tr = np.asarray(spec["indices"]["train"])
    cal = np.asarray(spec["indices"]["cal"])
    te = np.asarray(spec["indices"]["test"])
    fit, val = F.carve_validation(tr, tab["groups"], seed, val_frac)

    Xf, med = F.materialise(tab["X"], fit, tab["nan_cols"], None)
    Xv, _ = F.materialise(tab["X"], val, tab["nan_cols"], med)
    Xc, _ = F.materialise(tab["X"], cal, tab["nan_cols"], med)
    Xt, _ = F.materialise(tab["X"], te, tab["nan_cols"], med)
    pc, pt = fit_predict(model, task, Xf, y_s[fit], Xv, y_s[val], Xc, Xt, seed, cfg)

    ok_c, ok_t = cen_s[cal] == 0, cen_s[te] == 0
    yt = y_s[te][ok_t]
    rec = {"endpoint_id": eid, "split": split, "model": model, "seed": seed,
           "task": task, "scrambled": True, "n_train": len(fit),
           "n_cal": int(ok_c.sum()), "n_test": int(ok_t.sum()),
           "label_sd": float(np.std(y_s)), "test_sd": np.nan,
           "rmse": np.nan, "r2": np.nan,
           "auroc": np.nan, "wall_seconds": np.nan}
    if task == "regression":
        # the criterion must compare against the TEST partition's spread: a
        # chance model predicts the training mean, so its test RMSE tracks the
        # test SD, not the endpoint's global SD (which the expectations file
        # named - see its 2026-12-18 addendum).
        rec["test_sd"] = float(np.std(yt))
        err = yt - pt[ok_t]
        rec["rmse"] = float(np.sqrt(np.mean(err ** 2)))
        ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((yt - yt.mean()) ** 2))
        rec["r2"] = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
        sc = np.abs(y_s[cal][ok_c] - pc[ok_c])
        st = np.abs(err)
    else:
        from sklearn.metrics import roc_auc_score
        rec["auroc"] = (float(roc_auc_score(yt, pt[ok_t]))
                        if len(np.unique(yt)) > 1 else np.nan)
        sc = 1.0 - np.where(y_s[cal][ok_c] == 1, pc[ok_c], 1 - pc[ok_c])
        st = 1.0 - np.where(yt == 1, pt[ok_t], 1 - pt[ok_t])
    for a in C.ALPHAS:
        q = C.threshold(sc, a) if len(sc) >= 20 else np.nan
        rec[f"coverage_{a:.2f}"] = float((st <= q).mean()) if q == q else np.nan
        rec[f"width_{a:.2f}"] = float(2 * q) if (q == q and task == "regression") else np.nan
    rec["wall_seconds"] = time.perf_counter() - t0
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["rf", "xgb"])
    ap.add_argument("--seeds", nargs="*", type=int, default=list(S.SEEDS))
    ap.add_argument("--endpoints", nargs="*", default=None)
    a = ap.parse_args()

    common = yaml.safe_load((paths.ROOT / "configs" / "p4" / "common.yaml").read_bytes())
    val_frac = float(common["validation"]["fraction"])
    cfgs = {m: yaml.safe_load((paths.ROOT / "configs" / "p4" / f"{m}.yaml").read_bytes())
            for m in a.models}

    sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    pairs = sizes[sizes.n_units.notna()][["endpoint_id", "split"]].drop_duplicates()
    if a.endpoints:
        pairs = pairs[pairs.endpoint_id.isin(a.endpoints)]
    order = (sizes[sizes.n_units.notna()].groupby("endpoint_id").n_units.max()
             .sort_values(ascending=False).index.tolist())
    pairs = pairs.assign(_r=pairs.endpoint_id.map({e: i for i, e in enumerate(order)}))
    pairs = pairs.sort_values("_r")

    done = set()
    if OUT.exists():
        d = pd.read_csv(OUT)
        done = set(map(tuple, d[["endpoint_id", "split", "model", "seed"]].values))
        print(f"  resuming: {len(done)} runs already recorded", flush=True)
    else:
        pd.DataFrame(columns=COLUMNS).to_csv(OUT, index=False)

    total = len(pairs) * len(a.models) * len(a.seeds)
    print(f"commit {hashing.git_commit()[:12]} | Y-SCRAMBLED | {total} runs "
          f"| {pairs.endpoint_id.nunique()} endpoints", flush=True)

    n = 0
    for eid, g in pairs.groupby("_r", sort=True):
        eid = g.endpoint_id.iloc[0]
        want = [(s, m, sd) for s in sorted(g.split) for m in a.models for sd in a.seeds
                if (eid, s, m, sd) not in done]
        if not want:
            continue
        t_ep = time.perf_counter()
        tab = F.load_tabular(eid)
        for split, model, seed in want:
            spec = S.load_split(eid, split)
            rec = run_one(eid, split, model, seed, tab, spec, cfgs[model], val_frac)
            pd.DataFrame([rec])[COLUMNS].to_csv(OUT, mode="a", header=False, index=False)
            n += 1
        del tab
        print(f"  {eid:24s} {len(want):3d} runs  {time.perf_counter()-t_ep:7.1f}s  "
              f"({n}/{total - len(done)})", flush=True)
    print(f"\nwrote {n} scrambled runs -> {OUT}")


if __name__ == "__main__":
    main()
