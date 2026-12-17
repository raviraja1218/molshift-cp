#!/usr/bin/env bash
# Phase 7 sweep watchdog. Restarts a stalled sweep; refuses to run two.
#   nohup ./scripts/p7_watchdog.sh chemberta > logs/p7_watchdog.log 2>&1 &
set -u
cd ~/projects/molshift-cp || exit 1
MODEL="${1:-chemberta}"
LEDGER="results/metrics/p7_runs_${MODEL}.csv"
TOTAL=702   # 234 endpoint-split pairs x 3 seeds
STALL_MIN=20   # vs a worst observed epoch of 187s
MAX_RESTARTS=10
restarts=0

launch() {
  nohup env PYTHONPATH=. HF_HUB_OFFLINE=1 python -m src.lm.train_lm \
    --models "$MODEL" --seeds 0 1 2 --ledger "$LEDGER" >> "logs/p7_sweep_${MODEL}.log" 2>&1 &
  echo "$(date '+%F %T')  launched pid $!"
}

while true; do
  # Count prediction FILES, not ledger rows. Ledger rows include
  # skipped_exists, so a resumed sweep inflates the count past TOTAL and the
  # loop would declare COMPLETE while the real work is still pending.
  rows=$(ls results/predictions/*__"${MODEL}"__*.parquet 2>/dev/null | wc -l)
  if [ "$rows" -ge "$TOTAL" ]; then
    echo "$(date '+%F %T')  COMPLETE: $rows rows"; break
  fi
  if ! pgrep -f "src.lm.train_lm" > /dev/null; then
    if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
      echo "$(date '+%F %T')  giving up after $restarts restarts at $rows rows"; break
    fi
    restarts=$((restarts + 1))
    echo "$(date '+%F %T')  not running at $rows/$TOTAL; restart $restarts"
    launch
  else
    # Watch the HEARTBEAT, not the ledger. The ledger is written once per
    # finished run, which can legitimately be 20+ minutes apart.
    HB=results/metrics/.p7_heartbeat
    if [ -f "$HB" ]; then
      age=$(( ($(date +%s) - $(stat -c %Y "$HB")) / 60 ))
    else
      age=0
    fi
    if [ "$age" -ge "$STALL_MIN" ]; then
      echo "$(date '+%F %T')  STALLED: no heartbeat for ${age} min at $rows/$TOTAL ($(cat "$HB" 2>/dev/null))"
      nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu \
        --format=csv,noheader
      pkill -f "src.lm.train_lm"; sleep 15
      pkill -9 -f "src.lm.train_lm" 2>/dev/null; sleep 10
      echo "$(date '+%F %T')  killed; restarting"
    fi
  fi
  sleep 300
done
