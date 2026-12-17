"""Phase 7.3: LoRA fine-tuning of a chemical language model, one run at a time.

Writes predictions in the Phase 4 schema with no modification to that schema, so
the Phase 5 conformal layer runs on them unchanged - lock condition 2. Only
adapter weights train; the backbone stays frozen and the trainable fraction is
asserted every run, because a LoRA config that silently unfreezes the backbone
still trains, still converges, and still looks healthy (D33's sibling failure).

Peak VRAM, wall time and epoch count are recorded per run. The ledger is written
with an explicit header rather than `RUN_RECORD_ORDER`, which duplicates `status`
and `error` and left `status.1` / `error.1` columns in the Phase 4 ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import pathlib
import random
import time
import traceback

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.common import hashing, paths
from src.lm.data import IndexedSmiles, TokenCache, collate
from src.models import features as F
from src.models import schema as S

CFG_PATH = paths.ROOT / "configs" / "p7" / "lm.yaml"
CKPT_ROOT = paths.RESULTS / "checkpoints" / "lora"
LEDGER = paths.RESULTS / "metrics" / "p7_runs.csv"
LEDGER_COLUMNS = list(dict.fromkeys(S.RUN_RECORD_ORDER))   # drops the duplicates
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_cfg() -> tuple[dict, str]:
    raw = CFG_PATH.read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


LOCK = paths.RESULTS / "metrics" / ".p7_sweep.lock"
HEARTBEAT = paths.RESULTS / "metrics" / ".p7_heartbeat"


def beat(what: str) -> None:
    """Touch a file every epoch so a watchdog can tell working from hung.

    The ledger is only written when a RUN finishes, and a MoLFormer run on a
    large endpoint at batch 8 legitimately takes 20 minutes or more. A watchdog
    watching the ledger therefore kills healthy work: it did exactly that three
    times, at 1,630 MiB and 36% GPU utilisation. An epoch is the right
    granularity - the slowest epoch ever measured here was 187 seconds.
    """
    try:
        HEARTBEAT.write_text(f"{time.time():.0f} {what}")
    except OSError:
        pass


class SweepLock:
    """Refuse to start when another sweep is already running.

    Two concurrent sweeps on one GPU cost this project a seven-hour run: the
    first hung with a live CUDA context at 100% utilisation and no ledger write
    for three hours, the second met `unspecified launch failure` and marked 250
    runs failed before anyone looked. Phase 4 lost time the same way to PID
    14203. A resume command that does not check is a trap, so the check is here
    rather than in the instructions.
    """

    def __enter__(self):
        if LOCK.exists():
            pid = LOCK.read_text().strip()
            alive = pathlib.Path(f"/proc/{pid}").exists()
            if alive:
                raise SystemExit(
                    f"a sweep is already running as pid {pid}. Stop it first:\n"
                    f"  pkill -f src.lm.train_lm && sleep 10 && "
                    f"pkill -9 -f src.lm.train_lm\n"
                    f"or remove {LOCK} if you are certain it is stale.")
            print(f"  stale lock from dead pid {pid}; taking over", flush=True)
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(str(os.getpid()))
        return self

    def __exit__(self, *exc):
        LOCK.unlink(missing_ok=True)
        return False


def _cuda_is_dead(exc: BaseException) -> bool:
    """A corrupted CUDA context cannot be recovered inside this process."""
    t = f"{type(exc).__name__}: {exc}"
    return any(m in t for m in ("unspecified launch failure", "device-side assert",
                                "CUDA error: an illegal memory access",
                                "CUDA_ERROR_LAUNCH_FAILED", "AcceleratorError"))


def _usable(path) -> bool:
    """Is this parquet actually readable, or just present?

    An interrupted run leaves a truncated file that exists, has a plausible
    size, and raises only when read. Phase 4 lost five files at
    `cyp2d6_veith__butina` to a power cut this way, and a resume that trusts
    `exists()` would skip them and finish with silent gaps.
    """
    try:
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).metadata.num_rows > 0
    except Exception:
        return False


def pick_batch(cfg: dict, model_name: str, cache) -> tuple[int, int]:
    """Batch size from measured token length, by a rule declared in the config.

    The 7.2 pilot measured that exceeding free VRAM on WSL2 does not reliably
    raise OOM: the driver spills to host RAM and the run silently slows three to
    six times. MoLFormer at batch 32 on the long-sequence endpoint reported a
    7,426 MiB peak on a 6,140 MiB card at 187 s/epoch against 60 s/epoch at
    batch 8. So the batch is bounded by sequence length, deterministically.
    """
    if cfg.get("batch_size_override"):
        return int(cfg["batch_size_override"]), -1
    spec = cfg["models"][model_name]
    lens = [len(x) for x in cache.ids]
    stat = max(lens) if cfg.get("long_token_rule", "max") == "max" \
        else int(np.quantile(lens, 0.99))
    thr = int(spec.get("long_token_threshold", cfg.get("long_token_threshold", 256)))
    return int(spec["long_batch_size" if stat > thr else "batch_size"]), stat


def build(model_name: str, cfg: dict, task: str):
    """Backbone plus a fresh head, wrapped in LoRA. Never the pooler (D33)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    spec = cfg["models"][model_name]
    rec = json.loads((paths.ROOT / "locks" / "model_checkpoints.json").read_text())
    path = rec["models"][spec["key"]]["path"]
    trc = bool(spec.get("trust_remote_code", False))
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trc)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=1, trust_remote_code=trc, ignore_mismatched_sizes=True)
    model.config.id2label, model.config.label2id = {0: "y"}, {"y": 0}
    model.config.problem_type = "regression"      # one logit, our own loss

    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=int(lc["r"]), lora_alpha=int(lc["alpha"]), lora_dropout=float(lc["dropout"]),
        bias=str(lc["bias"]), target_modules=list(spec["target_modules"]),
        task_type="SEQ_CLS"))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen_ok = all(not p.requires_grad for n, p in model.named_parameters()
                    if "lora_" not in n and "classifier" not in n
                    and "modules_to_save" not in n)
    if not frozen_ok:
        raise RuntimeError("backbone is not frozen: LoRA targeting is wrong")
    if trainable / total > 0.20:
        raise RuntimeError(f"trainable fraction {trainable/total:.3f} too high")
    return model, tok, trainable, total


def _loss(task: str, logit, y):
    if task == "regression":
        return torch.nn.functional.mse_loss(logit, y)
    return torch.nn.functional.binary_cross_entropy_with_logits(logit, y)


@torch.no_grad()
def _predict(model, loader, task, mu, sd):
    model.eval()
    rows, preds = [], []
    for b in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            out = model(input_ids=b["input_ids"].to(DEV),
                        attention_mask=b["attention_mask"].to(DEV)).logits
        z = out.squeeze(-1).float().cpu().numpy()
        preds.append(z * sd + mu if task == "regression" else 1 / (1 + np.exp(-z)))
        rows.append(b["row_index"].numpy())
    return np.concatenate(rows), np.concatenate(preds)


def run_one(eid, split, model_name, seed, cache, spec, cfg, cfg_sha, overwrite=False):
    out_path = S.prediction_path(eid, split, model_name, seed)
    res_path = S.residual_path(eid, split, model_name, seed)
    if out_path.exists() and not overwrite and not (
            _usable(out_path) and _usable(res_path)):
        # present but unreadable: a previous run died mid-write. Remove and redo.
        out_path.unlink(missing_ok=True)
        res_path.unlink(missing_ok=True)
    if out_path.exists() and not overwrite:
        return {"endpoint_id": eid, "split": split, "model": model_name, "seed": seed,
                "n_train_fit": -1, "n_train_val": -1, "n_cal": -1, "n_test": -1,
                "wall_seconds": float("nan"), "peak_vram_mb": float("nan"),
                "peak_rss_mb": float("nan"), "epochs_run": -1,
                "early_stop_epoch": -1, "status": "skipped_exists", "error": ""}

    t0 = time.perf_counter()
    set_seed(seed)
    tr = np.asarray(spec["indices"]["train"])
    cal = np.asarray(spec["indices"]["cal"])
    te = np.asarray(spec["indices"]["test"])
    common = yaml.safe_load((paths.ROOT / "configs" / "p4" / "common.yaml").read_bytes())
    val_frac = float(common["validation"]["fraction"])
    fit, val = F.carve_validation(tr, cache.groups, seed, val_frac)

    task = cache.task
    y = cache.labels
    mu, sd = (float(y[fit].mean()), float(y[fit].std() or 1.0)) if task == "regression" else (0.0, 1.0)
    ys = (y - mu) / sd if task == "regression" else y

    model, tok, trainable, total = build(model_name, cfg, task)
    model = model.to(DEV)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    cfn = lambda b: collate(b, pad)
    bs, _p99 = pick_batch(cfg, model_name, cache)
    ga = int(cfg["grad_accum"])
    dl_fit = DataLoader(IndexedSmiles(cache, fit, ys[fit]), batch_size=bs,
                        shuffle=True, collate_fn=cfn, drop_last=False)
    dl_val = DataLoader(IndexedSmiles(cache, val, ys[val]), batch_size=bs * 2,
                        shuffle=False, collate_fn=cfn)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(cfg["learning_rate"]),
                            weight_decay=float(cfg["weight_decay"]))
    steps = max(1, len(dl_fit) // ga) * int(cfg["max_epochs"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=float(cfg["learning_rate"]), total_steps=steps,
        pct_start=float(cfg["warmup_frac"]))
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best, best_ep, bad, state = float("inf"), -1, 0, None
    epochs_run = 0
    for ep in range(int(cfg["max_epochs"])):
        model.train()
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(dl_fit):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                z = model(input_ids=b["input_ids"].to(DEV),
                          attention_mask=b["attention_mask"].to(DEV)).logits.squeeze(-1)
                loss = _loss(task, z.float(), b["label"].to(DEV)) / ga
            loss.backward()
            if (i + 1) % ga == 0 or i + 1 == len(dl_fit):
                opt.step()
                if sched.last_epoch < steps - 1:
                    sched.step()
                opt.zero_grad(set_to_none=True)
        epochs_run = ep + 1
        beat(f"{eid} {split} {model_name} s{seed} ep{epochs_run}")

        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in dl_val:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    z = model(input_ids=b["input_ids"].to(DEV),
                              attention_mask=b["attention_mask"].to(DEV)).logits.squeeze(-1)
                l = _loss(task, z.float(), b["label"].to(DEV))
                tot += float(l) * len(b["label"]); n += len(b["label"])
        vl = tot / max(n, 1)
        if vl < best - 1e-5:
            best, best_ep, bad = vl, ep + 1, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()
                     if "lora_" in k or "classifier" in k or "modules_to_save" in k}
        else:
            bad += 1
            if bad >= int(cfg["patience"]):
                break
    if state:
        model.load_state_dict(state, strict=False)

    dl_cal = DataLoader(IndexedSmiles(cache, cal), batch_size=bs * 2,
                        shuffle=False, collate_fn=cfn)
    dl_te = DataLoader(IndexedSmiles(cache, te), batch_size=bs * 2,
                       shuffle=False, collate_fn=cfn)
    ri_c, p_c = _predict(model, dl_cal, task, mu, sd)
    ri_t, p_t = _predict(model, dl_te, task, mu, sd)

    ri = np.concatenate([ri_c, ri_t])
    pred = S.make_prediction_frame(
        endpoint=eid, split=split, model=model_name, seed=seed, task=task,
        partition=np.array(["cal"] * len(ri_c) + ["test"] * len(ri_t)),
        row_index=ri, y_true=cache.labels[ri], y_pred=np.concatenate([p_c, p_t]),
        censored=cache.censored[ri], split_sha256=spec["_file_sha256"],
        config_sha256=cfg_sha)
    problems = S.validate_predictions(pred, spec)
    if problems:
        raise RuntimeError("schema violation: " + "; ".join(problems[:4]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out_path, index=False)
    res = S.residuals_from_predictions(pred)
    rp = S.residual_path(eid, split, model_name, seed)
    rp.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(rp, index=False)

    ck = CKPT_ROOT / f"{eid}__{split}__{model_name}__seed{seed}"
    ck.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ck))        # adapter only - lock condition 5
    (ck / "scaler.json").write_text(json.dumps({"mu": mu, "sd": sd, "task": task}))

    peak = torch.cuda.max_memory_reserved() / 2**20 if DEV == "cuda" else float("nan")
    del model, state
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return {"endpoint_id": eid, "split": split, "model": model_name, "seed": seed,
            "n_train_fit": len(fit), "n_train_val": len(val), "n_cal": len(cal),
            "n_test": len(te), "wall_seconds": time.perf_counter() - t0,
            "peak_vram_mb": peak, "peak_rss_mb": float("nan"),
            "epochs_run": epochs_run, "early_stop_epoch": best_ep,
            "status": "ok", "error": ""}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["chemberta"])
    ap.add_argument("--endpoints", nargs="*", default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--ledger", default=None)
    a = ap.parse_args()
    ledger = pathlib.Path(a.ledger) if a.ledger else LEDGER
    if not ledger.exists():
        ledger.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=LEDGER_COLUMNS).to_csv(ledger, index=False)

    cfg, cfg_sha = load_cfg()
    sizes = pd.read_csv(paths.RESULTS / "metrics" / "split_sizes.csv")
    pairs = sizes[sizes.n_units.notna()][["endpoint_id", "split"]].drop_duplicates()
    if a.endpoints:
        pairs = pairs[pairs.endpoint_id.isin(a.endpoints)]
    if a.splits:
        pairs = pairs[pairs.split.isin(a.splits)]

    # Largest endpoints first, so an interruption costs the cheap runs rather
    # than cyp2d6_veith. value_counts() orders by how many SPLITS an endpoint
    # has, which is 4 or 5 for every endpoint and therefore nearly arbitrary.
    order = (sizes[sizes.n_units.notna()].groupby("endpoint_id").n_units.max()
             .sort_values(ascending=False).index.tolist())
    order = [e for e in order if e in set(pairs.endpoint_id)]
    mine = [e for i, e in enumerate(order) if i % a.nshards == a.shard]
    pairs = pairs[pairs.endpoint_id.isin(mine)]
    print(f"commit {hashing.git_commit()[:12]} | shard {a.shard}/{a.nshards} | "
          f"{len(pairs)} pairs x {len(a.seeds)} seeds x {len(a.models)} models | "
          f"cfg {cfg_sha[:12]}", flush=True)

    from transformers import AutoTokenizer
    done = fail = 0
    for model_name in a.models:
        spec_m = cfg["models"][model_name]
        rec = json.loads((paths.ROOT / "locks" / "model_checkpoints.json").read_text())
        tok = AutoTokenizer.from_pretrained(
            rec["models"][spec_m["key"]]["path"],
            trust_remote_code=bool(spec_m.get("trust_remote_code", False)))
        rank = {e: i for i, e in enumerate(order)}
        pairs = pairs.assign(_rank=pairs.endpoint_id.map(rank)).sort_values("_rank")
        for eid, g in pairs.groupby("_rank", sort=True):
            eid = g.endpoint_id.iloc[0]
            t_ep = time.perf_counter()
            beat(f"tokenising {eid}")
            cache = TokenCache(eid, tok, int(cfg["max_length"]))
            for split in sorted(g.split):
                spec = S.load_split(eid, split)
                for seed in a.seeds:
                    try:
                        rec_run = run_one(eid, split, model_name, seed, cache,
                                          spec, cfg, cfg_sha, a.overwrite)
                    except Exception as exc:
                        fail += 1
                        rec_run = {"endpoint_id": eid, "split": split,
                                   "model": model_name, "seed": seed,
                                   "n_train_fit": -1, "n_train_val": -1,
                                   "n_cal": -1, "n_test": -1,
                                   "wall_seconds": float("nan"),
                                   "peak_vram_mb": float("nan"),
                                   "peak_rss_mb": float("nan"), "epochs_run": -1,
                                   "early_stop_epoch": -1, "status": "error",
                                   "error": f"{type(exc).__name__}: {exc}"[:300]}
                        print(f"  FAIL {eid} {split} {model_name} s{seed}: "
                              f"{type(exc).__name__}: {exc}", flush=True)
                        traceback.print_exc(limit=3)
                    if rec_run.get("status") == "ok":
                        done += 1
                    S.append_run_record(rec_run, ledger)
                    if rec_run.get("status") == "error" and _cuda_is_dead(
                            Exception(rec_run.get("error", ""))):
                        print("\n*** CUDA context is dead. Aborting the sweep "
                              "rather than marking every remaining run failed. "
                              "Restart the same command to resume.",
                              flush=True)
                        raise SystemExit(2)
            print(f"{model_name:10s} {eid:24s} {time.perf_counter()-t_ep:7.1f}s "
                  f"(ok {done}, failed {fail}, truncated {cache.n_truncated})",
                  flush=True)
    print(f"\nwrote {done:,} runs, {fail} failures")


if __name__ == "__main__":
    with SweepLock():
        main()
