"""Phase 4.4: the D-MPNN sweep (chemprop 2.3.1).

Same contract as the classical trainer: predictions cover cal AND test, files
are validated before they are written, and a run whose two outputs already
exist is skipped, so the sweep is interruptible.

The graph model takes SMILES and builds its own featurisation - no descriptor
block, no fingerprint (decision D13) - so this is a genuinely different
representation rather than the same matrix through another learner.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import resource
import time
import traceback
import warnings

import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", ".*GPU available but not used.*")

import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch import seed_everything

from chemprop import data as cdata, featurizers, models, nn

from src.common import hashing, paths
from src.models import config as C
from src.models import features as F
from src.models import schema as S

RUNS_CSV = paths.RESULTS / "metrics" / "p4_runs.csv"
FEATURIZER = featurizers.SimpleMoleculeMolGraphFeaturizer()


def _dataset(smis, ys, idx):
    pts = [cdata.MoleculeDatapoint.from_smi(smis[i], y=np.array([ys[i]], float))
           for i in idx]
    return cdata.MoleculeDataset(pts, FEATURIZER)


def _build(task: str, h: dict, scaler):
    mp = nn.BondMessagePassing(d_h=h["message_hidden_dim"], depth=h["depth"],
                               dropout=h["dropout"], activation=h["activation"])
    agg = {"mean": nn.MeanAggregation, "sum": nn.SumAggregation,
           "norm": nn.NormAggregation}[h["aggregation"]]()
    kw = dict(n_tasks=1, input_dim=h["message_hidden_dim"],
              hidden_dim=h["ffn_hidden_dim"], n_layers=h["ffn_num_layers"],
              dropout=h["dropout"], activation=h["activation"])
    if task == "classification":
        predictor = nn.BinaryClassificationFFN(**kw)
    else:
        predictor = nn.RegressionFFN(
            output_transform=nn.UnscaleTransform.from_standard_scaler(scaler), **kw)
    return models.MPNN(mp, agg, predictor, batch_norm=True,
                       warmup_epochs=h["warmup_epochs"], init_lr=h["init_lr"],
                       max_lr=h["max_lr"], final_lr=h["final_lr"])


def run_one(eid, split, seed, d, spec, cfg, val_frac, smis, overwrite=False):
    pred_f = S.prediction_path(eid, split, "dmpnn", seed)
    resid_f = S.residual_path(eid, split, "dmpnn", seed)
    base = {"endpoint_id": eid, "split": split, "model": "dmpnn", "seed": seed,
            "n_train_fit": -1, "n_train_val": -1, "n_cal": -1, "n_test": -1,
            "wall_seconds": 0.0, "peak_vram_mb": float("nan"),
            "peak_rss_mb": float("nan"), "epochs_run": -1,
            "early_stop_epoch": -1, "status": "", "error": ""}
    if pred_f.exists() and resid_f.exists() and not overwrite:
        return {**base, "status": "skipped_exists"}

    t0 = time.perf_counter()
    h, task = cfg["hyperparameters"], d["task"]
    y = d["y"]
    fit, val = F.carve_validation(spec["indices"]["train"], d["groups"],
                                 seed, val_frac)
    cal = np.asarray(spec["indices"]["cal"])
    test = np.asarray(spec["indices"]["test"])
    rec = {**base, "n_train_fit": len(fit), "n_train_val": len(val),
           "n_cal": len(cal), "n_test": len(test)}

    if task == "classification" and len(np.unique(y[fit])) < 2:
        rec["status"] = "skipped_single_class"
        rec["wall_seconds"] = time.perf_counter() - t0
        return rec

    seed_everything(seed, workers=True, verbose=False)
    torch.cuda.reset_peak_memory_stats()

    tr_ds, va_ds = _dataset(smis, y, fit), _dataset(smis, y, val)
    scaler = tr_ds.normalize_targets() if task == "regression" else None
    if scaler is not None:
        va_ds.normalize_targets(scaler)
    rows = np.concatenate([cal, test])
    ev_ds = _dataset(smis, y, rows)

    bs = h["batch_size"]
    tr_dl = cdata.build_dataloader(tr_ds, batch_size=bs, num_workers=0,
                                   shuffle=True, seed=seed)
    va_dl = cdata.build_dataloader(va_ds, batch_size=bs, num_workers=0, shuffle=False)
    ev_dl = cdata.build_dataloader(ev_ds, batch_size=bs, num_workers=0, shuffle=False)

    model = _build(task, h, scaler)
    stopper = EarlyStopping(monitor="val_loss", patience=h["patience"],
                            mode="min")
    trainer = pl.Trainer(accelerator=h["accelerator"], devices=h["devices"],
                         max_epochs=h["max_epochs"], precision=h["precision"],
                         callbacks=[stopper], logger=False,
                         enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, deterministic=False)
    trainer.fit(model, tr_dl, va_dl)
    rec["epochs_run"] = int(trainer.current_epoch)
    rec["early_stop_epoch"] = int(stopper.stopped_epoch) if stopper.stopped_epoch else -1

    out = trainer.predict(model, ev_dl)
    y_pred = torch.cat([b for b in out]).squeeze(-1).squeeze(-1).cpu().numpy()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(y_pred) != len(rows):
        raise RuntimeError(f"got {len(y_pred)} predictions for {len(rows)} rows")

    parts = np.array(["cal"] * len(cal) + ["test"] * len(test), dtype=object)
    pred = S.make_prediction_frame(
        endpoint=eid, split=split, model="dmpnn", seed=seed, task=task,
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
    rec["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
    rec["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    del model, trainer, tr_dl, va_dl, ev_dl, tr_ds, va_ds, ev_ds
    torch.cuda.empty_cache()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="*", default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(S.SEEDS))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--ledger", default=None)
    a = ap.parse_args()
    ledger = pathlib.Path(a.ledger) if a.ledger else RUNS_CSV

    man = pd.read_csv(paths.RESULTS / "metrics" / "p4_run_manifest.csv")
    man = man[(man.model == "dmpnn") & man.seed.isin(a.seeds)]
    if a.endpoints:
        man = man[man.endpoint_id.isin(a.endpoints)]
    if a.splits:
        man = man[man.split.isin(a.splits)]

    # largest endpoints first: an interruption then costs the cheap runs, not
    # cyp2d6_veith. Sharding is by endpoint so each process loads each dataset
    # once; the GPU peaks at ~124 MiB per process, so concurrency is free.
    order = (man.groupby("endpoint_id").n_train_fit_planned.max()
                .sort_values(ascending=False).index.tolist())
    mine = [e for i, e in enumerate(order) if i % a.nshards == a.shard]
    man = man[man.endpoint_id.isin(mine)]
    man["_rank"] = man.endpoint_id.map({e: i for i, e in enumerate(order)})

    cfg = C.load("dmpnn")
    val_frac = float(C.load_common()["validation"]["fraction"])
    print(f"commit {hashing.git_commit()[:12]}  |  shard {a.shard}/{a.nshards}"
          f"  |  {len(man):,} runs, {man.endpoint_id.nunique()} endpoints"
          f"  |  ledger {ledger.name}", flush=True)

    done = fail = 0
    for _, g_ep in man.sort_values("_rank").groupby("_rank", sort=True):
        eid = g_ep.endpoint_id.iloc[0]
        t_ep = time.perf_counter()
        d = F.load_tabular(eid, verify=False)      # for y, censored, task, groups
        smis = pd.read_parquet(paths.PROCESSED / "v2" / f"{eid}.parquet",
                               columns=["smiles"]).smiles.tolist()
        for split, g_sp in g_ep.groupby("split", sort=True):
            spec = S.load_split(eid, split)
            for row in g_sp.sort_values("seed").itertuples():
                try:
                    rec = run_one(eid, split, row.seed, d, spec, cfg, val_frac,
                                  smis, a.overwrite)
                except Exception as exc:
                    fail += 1
                    rec = {"endpoint_id": eid, "split": split, "model": "dmpnn",
                           "seed": row.seed, "n_train_fit": -1, "n_train_val": -1,
                           "n_cal": -1, "n_test": -1,
                           "wall_seconds": float("nan"),
                           "peak_vram_mb": float("nan"),
                           "peak_rss_mb": float("nan"), "epochs_run": -1,
                           "early_stop_epoch": -1, "status": "error",
                           "error": f"{type(exc).__name__}: {exc}"[:300]}
                    print(f"  FAIL {eid} {split} s{row.seed}: "
                          f"{type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc(limit=3)
                if rec.get("status") == "ok":
                    done += 1
                S.append_run_record(rec, ledger)
        print(f"{eid:22} {len(g_ep):3d} runs  {time.perf_counter()-t_ep:7.1f}s  "
              f"(ok {done}, failed {fail})", flush=True)

    print(f"\nwrote {done:,} runs, {fail} failures")


if __name__ == "__main__":
    main()
