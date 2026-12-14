"""Phase 7.2: measure peak VRAM and per-epoch time before committing to a sweep.

Two endpoints, deliberately: `cyp2d6_veith` is the largest by molecule count and
`CHEMBL4296_IC50` holds the longest sequences (p99 502 tokens, 8 over the limit).
Peak memory scales with batch x sequence length, so the largest endpoint alone
would understate it.

Batch size is swept rather than assumed, and an out-of-memory failure is caught
and recorded as a measurement instead of crashing the pilot - the point is to
find the ceiling, so hitting it is a result.
"""
from __future__ import annotations

import copy
import json
import shutil
import time

import pandas as pd
import torch

from src.common import paths
from src.lm import train_lm as T
from src.lm.data import TokenCache
from src.models import schema as S

ENDPOINTS = ["cyp2d6_veith", "CHEMBL4296_IC50"]
BATCHES = [16, 32, 64]
MODELS = ["chemberta", "molformer"]
PROBE_EPOCHS = 2


def _clean(eid, split, model, seed):
    for p in (S.prediction_path(eid, split, model, seed),
              S.residual_path(eid, split, model, seed)):
        if p.exists():
            p.unlink()
    ck = T.CKPT_ROOT / f"{eid}__{split}__{model}__seed{seed}"
    if ck.exists():
        shutil.rmtree(ck)


def main() -> None:
    from transformers import AutoTokenizer
    cfg, sha = T.load_cfg()
    rec = json.loads((paths.ROOT / "locks" / "model_checkpoints.json").read_text())
    rows = []

    for model in MODELS:
        spec_m = cfg["models"][model]
        tok = AutoTokenizer.from_pretrained(
            rec["models"][spec_m["key"]]["path"],
            trust_remote_code=bool(spec_m.get("trust_remote_code", False)))
        for eid in ENDPOINTS:
            cache = TokenCache(eid, tok, int(cfg["max_length"]))
            lens = [len(x) for x in cache.ids]
            print(f"\n=== {model} / {eid}: n={len(cache)}, task={cache.task}, "
                  f"tokens p50={int(pd.Series(lens).median())} "
                  f"p99={int(pd.Series(lens).quantile(0.99))} max={max(lens)} ===",
                  flush=True)
            spec = S.load_split(eid, "random")
            for bs in BATCHES:
                probe = copy.deepcopy(cfg)
                probe["max_epochs"], probe["patience"] = PROBE_EPOCHS, 99
                probe["batch_size_override"] = bs
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    r = T.run_one(eid, "random", model, 0, cache, spec, probe,
                                  sha, overwrite=True)
                    status, peak = r["status"], r["peak_vram_mb"]
                    per_ep = r["wall_seconds"] / max(r["epochs_run"], 1)
                    err = r["error"]
                except torch.cuda.OutOfMemoryError as e:
                    status, peak, per_ep, err = "oom", float("nan"), float("nan"), str(e)[:120]
                    torch.cuda.empty_cache()
                except Exception as e:
                    status, peak, per_ep, err = "error", float("nan"), float("nan"), f"{type(e).__name__}: {e}"[:160]
                _clean(eid, "random", model, 0)
                rows.append({"model": model, "endpoint_id": eid, "n": len(cache),
                             "task": cache.task, "batch_size": bs,
                             "tokens_p99": int(pd.Series(lens).quantile(0.99)),
                             "peak_vram_mb": peak, "sec_per_epoch": per_ep,
                             "status": status, "error": err})
                print(f"  batch {bs:3d}: {status:8s} peak {peak:7.0f} MiB  "
                      f"{per_ep:6.2f} s/epoch", flush=True)
            del cache

    t = pd.DataFrame(rows)
    t.to_csv(paths.RESULTS / "metrics" / "p7_memory_pilot.csv", index=False)
    print("\n=== PEAK VRAM (MiB) ===")
    print(t.pivot_table(index=["model", "endpoint_id"], columns="batch_size",
                        values="peak_vram_mb").round(0).to_string())
    print("\n=== SECONDS PER EPOCH ===")
    print(t.pivot_table(index=["model", "endpoint_id"], columns="batch_size",
                        values="sec_per_epoch").round(2).to_string())

    ok = t[t.status == "ok"]
    if len(ok):
        print("\n=== SWEEP PROJECTION at 30 max epochs, median 20 with early stopping ===")
        sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
        pairs = sizes[sizes.n_units.notna()][["endpoint_id", "split"]].drop_duplicates()
        n_runs = len(pairs) * 3
        med_n = sizes.groupby("endpoint_id").n_units.max().median()
        for model in MODELS:
            m = ok[(ok.model == model) & (ok.batch_size == 32)]
            if not len(m):
                continue
            # scale the largest endpoint's per-epoch time down to the median one
            big = m[m.endpoint_id == "cyp2d6_veith"]
            if not len(big):
                continue
            per_ep_med = float(big.sec_per_epoch.iloc[0]) * med_n / float(big.n.iloc[0])
            hours = n_runs * per_ep_med * 20 / 3600
            print(f"  {model:11s} {per_ep_med:5.2f} s/epoch at the median endpoint "
                  f"-> {n_runs} runs x 20 epochs = {hours:5.1f} h")
    print(f"\nwrote results/metrics/p7_memory_pilot.csv")


if __name__ == "__main__":
    main()
