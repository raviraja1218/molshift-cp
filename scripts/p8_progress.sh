#!/usr/bin/env bash
cd ~/projects/molshift-cp || exit 1
pgrep -f "src.nulls.yscramble" > /dev/null && echo "RUNNING" || echo "NOT RUNNING"
tail -3 logs/p8_yscramble.log
PYTHONPATH=. python - <<'PY'
import pandas as pd, pathlib
f = pathlib.Path("results/metrics/null_yscramble.csv")
if not f.exists():
    print("  no results yet"); raise SystemExit
d = pd.read_csv(f)
TOTAL = 2340
rate = d.wall_seconds.mean()
print(f"\n  {len(d)} of {TOTAL} runs ({100*len(d)/TOTAL:.1f}%)"
      f"   mean {rate:.1f}s   ~{(TOTAL-len(d))*rate/3600:.1f} h left")
r = d[d.task == "regression"]
c = d[d.task == "classification"]
if len(r):
    print(f"  regression  R2 <= 0.001: {int((r.r2 <= 0.001).sum())}/{len(r)}"
          f"   median R2 {r.r2.median():+.4f}")
if len(c):
    print(f"  classification  median AUROC {c.auroc.median():.4f} (chance = 0.50)")
rnd = d[d.split == "random"]
if len(rnd):
    print("  coverage on RANDOM splits (the gate):")
    for a in ("0.20", "0.10", "0.05"):
        m = rnd[f"coverage_{a}"].mean()
        nom = 1 - float(a)
        print(f"    alpha {a}: {m:.4f} vs {nom:.2f}   diff {m-nom:+.4f}"
              f"   {'PASS' if abs(m-nom) < 0.02 else 'FAIL'}")
PY
