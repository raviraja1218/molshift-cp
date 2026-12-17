#!/usr/bin/env bash
# Phase 7 sweep progress. Safe to run any time; reads only.
cd ~/projects/molshift-cp || exit 1

if pgrep -f "src.lm.train_lm" > /dev/null; then
  echo "RUNNING  (pid $(pgrep -f 'src.lm.train_lm' | tr '\n' ' '))"
else
  echo "NOT RUNNING - finished, or stopped"
fi

PYTHONPATH=. python - <<'PY'
import pandas as pd, pathlib, time
import os
model = os.environ.get("P7_MODEL", "molformer")
f = pathlib.Path(f"results/metrics/p7_runs_{model}.csv")
if not f.exists():
    print(f"  no ledger for {model} yet"); raise SystemExit
d = pd.read_csv(f)
ok = d[d.status == "ok"]
TOTAL = 702
age_min = (time.time() - f.stat().st_mtime) / 60

print(f"\n  [{model}] {len(d)} of {TOTAL} runs   ({100*len(d)/TOTAL:5.1f}%)   "
      f"last write {age_min:.1f} min ago")
print(f"  status: {d.status.value_counts().to_dict()}")
if len(ok):
    rate = ok.wall_seconds.mean()
    left = TOTAL - len(d)
    print(f"  mean {rate:.1f}s/run   epochs median {ok.epochs_run.median():.0f}"
          f"   peak VRAM max {ok.peak_vram_mb.max():.0f} MiB")
    print(f"  {left} left  ->  ~{left*rate/3600:.1f} h remaining")
bad = d[d.status.isin(["error", "oom"])]
if len(bad):
    print(f"\n  FAILURES ({len(bad)}):")
    print(bad[["endpoint_id", "split", "seed", "status", "error"]]
          .head(10).to_string(index=False))
print(f"\n  endpoints done: {d.endpoint_id.nunique()} of 51")
print(f"  prediction files on disk: "
      f"{len(list(pathlib.Path('results/predictions').glob(f'*__{model}__*')))}")
PY

echo
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw \
  --format=csv,noheader
printf "throttling: "
nvidia-smi --query-gpu=clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown \
  --format=csv,noheader 2>/dev/null || echo "not reported"
echo "free RAM: $(awk '/MemAvailable/{printf "%.1f GiB", $2/1048576}' /proc/meminfo)"
