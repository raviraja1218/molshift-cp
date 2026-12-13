"""Phase 4.2: the classical sweep - random forest and gradient boosting.

234 pairs x 2 families x 5 seeds = 2,340 runs. Driven by endpoint at the outer
level so one feature matrix serves 50 consecutive runs; the run manifest is the
inventory, not a mandated serial order.

Predictions cover cal AND test. Conformal prediction forms its quantile from
calibration residuals, so a file holding only test rows is useless to Phase 5.
"""
from __future__ import annotations

import argparse
import resource
import time
import traceback

import numpy as np
import pandas as pd

from src.common import hashing, paths
from src.models import config as C
from src.models import features as F
from src.models import schema as S

RUNS_CSV = paths.RESULTS / "metrics" / "p4_runs.csv"


def _estimator(family: str, task: str, seed: int, cfg: dict):
    h = cfg["hyperparameters"]
    if family == "rf":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        kw = dict(n_estimators=h["n_estimators"], max_depth=h["max_depth"],
                  min_samples_split=h["min_samples_split"],
                  min_samples_leaf=h["min_samples_leaf"],
                  max_features=h["max_features"], bootstrap=h["bootstrap"],
                  max_samples=h["max_samples"], n_jobs=h["n_jobs"],
                  random_state=seed)
        if task == "classification":
            return RandomForestClassifier(criterion=h["criterion_classification"],
                                          class_weight=h["class_weight"], **kw)
        return RandomForestRegressor(criterion=h["criterion_regression"], **kw)

    from xgboost import XGBClassifier, XGBRegressor
    kw = dict(n_estimators=h["n_estimators"],
              early_stopping_rounds=h["early_stopping_rounds"],
              learning_rate=h["learning_rate"], max_depth=h["max_depth"],
              min_child_weight=h["min_child_weight"], subsample=h["subsample"],
              colsample_bytree=h["colsample_bytree"], reg_lambda=h["reg_lambda"],
              reg_alpha=h["reg_alpha"], gamma=h["gamma"],
              tree_method=h["tree_method"], device=h["device"],
              n_jobs=h["n_jobs"], random_state=seed, verbosity=0)
    if task == "classification":
        return XGBClassifier(objective=h["objective_classification"],
                             eval_metric=h["eval_metric_classification"], **kw)
    return XGBRegressor(objective=h["objective_regression"],
                        eval_metric=h["eval_metric_regression"], **kw)


def run_one(eid, split, family, seed, d, spec, cfg, val_frac, overwrite=False):
    pred_f = S.prediction_path(eid, split, family, seed)
    resid_f = S.residual_path(eid, split, family, seed)
    base = {"endpoint_id": eid, "split": split, "model": family, "seed": seed,
            "n_train_fit": -1, "n_train_val": -1, "n_cal": -1, "n_test": -1,
            "wall_seconds": 0.0, "peak_vram_mb": float("nan"),
            "peak_rss_mb": float("nan"), "epochs_run": -1,
            "early_stop_epoch": -1, "status": "", "error": ""}
    if pred_f.exists() and resid_f.exists() and not overwrite:
        return {**base, "status": "skipped_exists"}

    t0 = time.perf_counter()
    X, nc, y, task = d["X"], d["nan_cols"], d["y"], d["task"]
    fit, val = F.carve_validation(spec["indices"]["train"], d["groups"],
                                  seed, val_frac)
    cal = np.asarray(spec["indices"]["cal"])
    test = np.asarray(spec["indices"]["test"])

    rec = {"endpoint_id": eid, "split": split, "model": family, "seed": seed,
           "n_train_fit": len(fit), "n_train_val": len(val),
           "n_cal": len(cal), "n_test": len(test),
           "epochs_run": -1, "early_stop_epoch": -1, "error": ""}

    y_fit = y[fit]
    if task == "classification" and len(np.unique(y_fit)) < 2:
        rec["status"] = "skipped_single_class"
        rec["wall_seconds"] = time.perf_counter() - t0
        rec["peak_vram_mb"] = np.nan
        rec["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        return rec

    A_fit, med = F.materialise(X, fit, nc)
    est = _estimator(family, task, seed, cfg)

    if cfg["needs_validation_set"]:
        A_val, _ = F.materialise(X, val, nc, med)
        est.fit(A_fit, y_fit, eval_set=[(A_val, y[val])], verbose=False)
        best = getattr(est, "best_iteration", None)
        if best is not None:
            rec["early_stop_epoch"] = int(best)
            rec["epochs_run"] = int(best) + cfg["hyperparameters"]["early_stopping_rounds"]
        del A_val
    else:
        est.fit(A_fit, y_fit)
        rec["epochs_run"] = int(cfg["hyperparameters"]["n_estimators"])
    del A_fit

    rows = np.concatenate([cal, test])
    parts = np.array(["cal"] * len(cal) + ["test"] * len(test), dtype=object)
    A_eval, _ = F.materialise(X, rows, nc, med)
    if task == "classification":
        y_pred = est.predict_proba(A_eval)[:, 1].astype(np.float64)
    else:
        y_pred = est.predict(A_eval).astype(np.float64)
    del A_eval

    pred = S.make_prediction_frame(
        endpoint=eid, split=split, model=family, seed=seed, task=task,
        partition=parts, row_index=rows, y_true=y[rows], y_pred=y_pred,
        censored=d["censored"][rows], split_sha256=spec["_file_sha256"],
        config_sha256=cfg["config_sha256"])

    problems = S.validate_predictions(pred, spec)
    if problems:
        raise RuntimeError(f"prediction frame invalid: {problems}")

    pred.to_parquet(pred_f, index=False, compression="zstd")
    S.residuals_from_predictions(pred).to_parquet(resid_f, index=False,
                                                  compression="zstd")
    rec["status"] = "ok"
    rec["wall_seconds"] = time.perf_counter() - t0
    rec["peak_vram_mb"] = np.nan
    rec["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="*", default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=["rf", "xgb"])
    ap.add_argument("--seeds", nargs="*", type=int, default=list(S.SEEDS))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    man = pd.read_csv(paths.RESULTS / "metrics" / "p4_run_manifest.csv")
    man = man[man.model.isin(a.models) & man.seed.isin(a.seeds)]
    if a.endpoints:
        man = man[man.endpoint_id.isin(a.endpoints)]
    if a.splits:
        man = man[man.split.isin(a.splits)]

    cfgs = C.all_configs()
    val_frac = float(C.load_common()["validation"]["fraction"])
    print(f"commit {hashing.git_commit()[:12]}  |  {len(man):,} runs queued  "
          f"|  {man.endpoint_id.nunique()} endpoints\n", flush=True)

    done = fail = 0
    for eid, g_ep in man.groupby("endpoint_id", sort=True):
        t_ep = time.perf_counter()
        d = F.load_tabular(eid)
        for split, g_sp in g_ep.groupby("split", sort=True):
            spec = S.load_split(eid, split)
            for row in g_sp.sort_values(["model", "seed"]).itertuples():
                try:
                    rec = run_one(eid, split, row.model, row.seed, d, spec,
                                  cfgs[row.model], val_frac, a.overwrite)
                except Exception as exc:
                    fail += 1
                    rec = {"endpoint_id": eid, "split": split,
                           "model": row.model, "seed": row.seed,
                           "n_train_fit": -1, "n_train_val": -1, "n_cal": -1,
                           "n_test": -1, "wall_seconds": float("nan"),
                           "peak_vram_mb": float("nan"),
                           "peak_rss_mb": float("nan"), "epochs_run": -1,
                           "early_stop_epoch": -1, "status": "error",
                           "error": f"{type(exc).__name__}: {exc}"[:300]}
                    print(f"  FAIL {eid} {split} {row.model} s{row.seed}: "
                          f"{type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc(limit=2)
                if rec.get("status") == "ok":
                    done += 1
                # append immediately: a crash must not discard the ledger
                cols = list(S.RUN_RECORD_COLUMNS) + ["status", "error"]
                pd.DataFrame([rec]).reindex(columns=cols).to_csv(
                    RUNS_CSV, mode="a", index=False,
                    header=not RUNS_CSV.exists())
        print(f"{eid:22} {len(g_ep):3d} runs  {time.perf_counter()-t_ep:7.1f}s  "
              f"(ok {done}, failed {fail})", flush=True)

    print(f"\nwrote {done:,} runs, {fail} failures -> "
          f"{RUNS_CSV.relative_to(paths.RESULTS.parent)}")


if __name__ == "__main__":
    main()
