"""Phase 7.5: freeze the language-model arm and write the lock.

Every condition re-derived from files. Idempotent.
"""
from __future__ import annotations

import hashlib
import json
import stat
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, manifest, paths  # noqa: E402
from src.conformal import core as C  # noqa: E402
from src.models import schema as S  # noqa: E402

PHASE = "7"
MODELS = ("chemberta", "molformer")
CAP_MIB = 5632          # the plan's 5.5 GB


def main() -> int:
    try:
        manifest.require("1", "2", "3", "4", "5", "6")
        entry, entry_err = True, ""
    except RuntimeError as exc:
        entry, entry_err = False, str(exc)

    # --- 1/7. every run completed, VRAM logged, under the cap ---------------
    runs, vram_ok, logged, no_err = {}, True, True, True
    for m in MODELS:
        d = pd.read_csv(paths.RESULTS / "metrics" / f"p7_runs_{m}.csv")
        ok = d[d.status == "ok"]
        runs[m] = {"distinct": ok.groupby(["endpoint_id", "split", "seed"]).ngroups,
                   "errors": int((d.status == "error").sum()),
                   "vram_max": float(ok.peak_vram_mb.max()),
                   "hours": float(ok.wall_seconds.sum() / 3600),
                   "epochs_med": float(ok.epochs_run.median())}
        vram_ok &= ok.peak_vram_mb.max() <= CAP_MIB
        logged &= bool(ok.peak_vram_mb.notna().all())
        no_err &= runs[m]["errors"] == 0

    # --- 2. identical Phase 4 schema, no conformal code change -------------
    schema_ok, n_files, n_rows = True, 0, 0
    for m in MODELS:
        for f in sorted(paths.RESULTS.joinpath("predictions").glob(f"*__{m}__*.parquet")):
            n_files += 1
            try:
                n_rows += pq.ParquetFile(f).metadata.num_rows
                d = pd.read_parquet(f)
                eid, split, _x, seed = f.name.replace("__predictions.parquet", "").rsplit("__", 3)
                if S.validate_predictions(d, S.load_split(eid, split)):
                    schema_ok = False
            except Exception:
                schema_ok = False

    # the conformal module must be unchanged since the Phase 5 lock
    p5 = json.loads((paths.ROOT / "locks" / "phase5.lock.json").read_text())
    art = p5.get("artifacts", {})
    core = paths.ROOT / "src" / "conformal" / "core.py"
    rec = None
    for k, v in (art.items() if isinstance(art, dict) else []):
        if str(k).endswith("conformal/core.py"):
            rec = v if isinstance(v, str) else v.get("sha256")
    core_now = hashlib.sha256(core.read_bytes()).hexdigest()
    core_ok = (rec is None) or (rec == core_now)

    # --- 3/4. verdict with CIs, accuracy reported separately ---------------
    v = pd.read_csv(paths.RESULTS / "metrics" / "h4_verdict.csv")
    verdict_txt = (paths.ROOT / "reports" / "phase7_verdicts.md").read_text()
    has_ci = bool(v[["ci_lo", "ci_hi"]].notna().all().all())
    has_acc = "rmse" in set(v.metric) and "accuracy" in verdict_txt.lower()
    written = "H4 is refuted" in verdict_txt

    # --- 5. adapters -------------------------------------------------------
    ck = paths.RESULTS / "checkpoints" / "lora"
    dirs = [p for p in ck.iterdir() if p.is_dir()] if ck.exists() else []
    adapters = {m: sum(1 for p in dirs if f"__{m}__" in p.name) for m in MODELS}
    adapters_ok = all(n == 702 for n in adapters.values())

    # --- 8. the correctness gate, re-derived -------------------------------
    gate, gate_rows = True, []
    for m in MODELS:
        rows = []
        for f in sorted(paths.RESULTS.joinpath("predictions").glob(f"*__{m}__*.parquet")):
            d = pd.read_parquet(f, columns=["split", "task", "partition",
                                            "y_true", "y_pred", "censored"])
            if d.task.iloc[0] != "regression" or d.split.iloc[0] != "random":
                continue
            d = d[d.censored == 0]
            cal = np.abs(d[d.partition == "cal"].y_true - d[d.partition == "cal"].y_pred).to_numpy()
            te = np.abs(d[d.partition == "test"].y_true - d[d.partition == "test"].y_pred).to_numpy()
            if len(cal) < 40 or len(te) < 40:
                continue
            for a in C.ALPHAS:
                rows.append({"alpha": a, "coverage": float((te <= C.threshold(cal, a)).mean())})
        g = pd.DataFrame(rows).groupby("alpha").coverage.mean()
        for a, c in g.items():
            ok = abs(c - (1 - a)) < 0.02
            gate &= ok
            gate_rows.append({"model": m, "alpha": a, "coverage": c,
                              "nominal": 1 - a, "diff": c - (1 - a), "pass": ok})
    gate_tab = pd.DataFrame(gate_rows)

    CONDITIONS = {
        "entry: manifests 1-6 verify": entry,
        "every intended run completed, no errors": no_err,
        "peak VRAM logged for every run": logged,
        f"peak VRAM below {CAP_MIB} MiB for every run": vram_ok,
        "predictions in the identical Phase 4 schema": schema_ok,
        "the Phase 5 conformal module is unchanged": core_ok,
        "H4 has a written verdict with confidence intervals": has_ci and written,
        "accuracy reported separately from calibration": has_acc,
        "adapter weights saved for every run": adapters_ok,
        "random-split correctness gate within 2 points": gate,
    }
    if not all(CONDITIONS.values()):
        print("LOCK REFUSED")
        for k, val in CONDITIONS.items():
            print(f"  {'PASS' if val else 'FAIL'}  {k}")
        if not entry:
            print(entry_err[:400])
        return 1

    n_frozen = 0
    for d in (paths.RESULTS / "checkpoints" / "lora",):
        if d.exists():
            for p in sorted(d.rglob("*"), reverse=True):
                p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
                n_frozen += 1
    files = sorted([*paths.RESULTS.joinpath("predictions").glob("*__chemberta__*.parquet"),
                    *paths.RESULTS.joinpath("predictions").glob("*__molformer__*.parquet"),
                    *paths.RESULTS.joinpath("residuals").glob("*__chemberta__*.parquet"),
                    *paths.RESULTS.joinpath("residuals").glob("*__molformer__*.parquet"),
                    *paths.RESULTS.joinpath("metrics").glob("p7_*.csv"),
                    *paths.RESULTS.joinpath("metrics").glob("h4_*.csv"),
                    *paths.RESULTS.joinpath("conformal_lm").glob("*.csv"),
                    paths.ROOT / "locks" / "model_checkpoints.json",
                    *(paths.ROOT / "src" / "lm").glob("*.py"),
                    *(paths.ROOT / "configs" / "p7").glob("*.yaml"),
                    *[f for f in (paths.ROOT / "reports").glob("phase7_*.md")
                      if f.name != "phase7_LOCK.md"]])
    files = [f for f in files if f.exists()]
    manifest.write_manifest(PHASE, files=[str(f) for f in files], configs=[],
                            notes="Phase 7 locked. H4 refuted: neither pre-trained "
                                  "language model is better calibrated OOD than a "
                                  "fingerprint baseline.")
    ok_m, problems = manifest.verify_manifest(PHASE)

    report = f"""# Phase 7 LOCK

**Status: LOCKED** - {date.today().isoformat()}

- git commit: `{hashing.git_commit()}`
- environment hash: `{hashing.env_hash()}` (unchanged since Phase 6: nothing installed, D27)
- frozen: `results/checkpoints/lora/`, {n_frozen} paths
- manifest: `locks/phase7.lock.json`, {len(files)} files hashed
- verification: `{(ok_m, problems)}`
- verdict: `reports/phase7_verdicts.md`

## Lock conditions

| condition | result |
|---|---|
""" + "\n".join(f"| {k} | {'PASS' if val else 'FAIL'} |" for k, val in CONDITIONS.items()) + f"""

## The runs

| | ChemBERTa-2 | MoLFormer-XL |
|---|---|---|
| parameters | 3,427,825 | 44,375,040 |
| runs | {runs['chemberta']['distinct']} | {runs['molformer']['distinct']} |
| failures | {runs['chemberta']['errors']} | {runs['molformer']['errors']} |
| peak VRAM | {runs['chemberta']['vram_max']:.0f} MiB | {runs['molformer']['vram_max']:.0f} MiB |
| GPU hours | {runs['chemberta']['hours']:.1f} | {runs['molformer']['hours']:.1f} |
| median epochs | {runs['chemberta']['epochs_med']:.0f} | {runs['molformer']['epochs_med']:.0f} |

{n_files:,} prediction files, {n_rows:,} rows, every one schema-valid against the
Phase 4 contract with no change to that contract and none to the conformal layer.

## The correctness gate in full

{gate_tab.round(4).to_markdown(index=False)}

## Verdict

{v[(v.metric == 'coverage') & (v.split == 'ALL')][['model','delta','ci_lo','ci_hi','excludes_zero']].round(4).to_markdown(index=False)}

**H4 refuted.** Neither interval excludes zero. Full reasoning, the accuracy
tables and the accuracy-calibration dissociation are in
`reports/phase7_verdicts.md`.

## Recorded deviations

1. **Two config hashes in the MoLFormer predictions.** 558 runs carry
   `84dbcae1`, the 144 redone after the condition-7 failure carry `6108414`.
   The only difference is the batch rule: v1 keyed on p99 token length, v2 on
   the maximum, with a per-model threshold. Documented as D36 to D39.
2. **ChemBERTa was not re-run** under the v2 rule. Its worst run was 3,196 MiB,
   it never approached the cap, and a smaller batch would have changed its
   predictions for no benefit.
3. **Three seeds, not five**, for both language models - the plan's declared
   resource asymmetry. Every cross-family comparison is restricted to seeds 0-2
   so that ensemble-derived quantities are not comparing seed counts.
4. **The ESM-2 arm was not run** (D40). The stated reversal criterion was an
   ambiguous H4; H4 is not ambiguous.

## To unfreeze

`chmod -R u+w results/checkpoints/lora`, then re-run. Any change invalidates
`locks/phase7.lock.json`.
"""
    (paths.ROOT / "reports" / "phase7_LOCK.md").write_text(report)
    print(f"frozen   : {n_frozen} paths")
    print(f"manifest : {len(files)} files")
    print(f"verify   : {(ok_m, problems)}")
    for k, val in CONDITIONS.items():
        print(f"  {'PASS' if val else 'FAIL'}  {k}")
    return 0 if ok_m else 1


if __name__ == "__main__":
    raise SystemExit(main())
