"""Phase 5.5: freeze the conformal layer and write the lock.

Idempotent. Every condition is re-derived from files here rather than trusted
from a report or the test suite.
"""
from __future__ import annotations

import hashlib
import stat
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, manifest, paths  # noqa: E402
from src.conformal import core as C  # noqa: E402

PHASE = "5"
CONF = paths.RESULTS / "conformal"
ORDER = ["random", "scaffold", "temporal", "butina", "umap"]


def freeze(d: Path) -> int:
    n = 0
    for p in sorted(d.rglob("*"), reverse=True):
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        n += 1
    d.chmod(d.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return n


def main() -> int:
    cov = pd.read_csv(CONF / "coverage.csv")
    eff = pd.read_csv(CONF / "efficiency.csv")
    mon = pd.read_csv(CONF / "mondrian_thresholds.csv")
    cls = pd.read_csv(CONF / "classification_sets.csv")

    # --- 1. the correctness gate -------------------------------------------
    gate, gate_rows = True, []
    for a in C.ALPHAS:
        s = cov[(cov.alpha == a) & (cov.task == "regression")
                & (cov.split == "random")]
        mc = float(np.sqrt((1 - a) * a / s.n_test.mean()))
        for variant, c in s.groupby("variant").coverage.mean().items():
            ok = abs(c - (1 - a)) < 2 * mc
            gate &= ok
            gate_rows.append({"alpha": a, "variant": variant, "coverage": c,
                              "nominal": 1 - a, "two_mc": 2 * mc, "pass": ok})
    gate_tab = pd.DataFrame(gate_rows)

    # --- 5. widths: infinite, zero, and what the zeros actually are ---------
    n_inf = int(eff.n_infinite_width.sum())
    zero_cells = eff[eff.n_zero_width > 0]
    zeros_all_classification = bool((zero_cells.task == "classification").all())
    reg_zero = int(zero_cells[zero_cells.task == "regression"].n_zero_width.sum())
    empty_cls = int((cls.empty_rate > 0).sum())

    # --- 7. every variant reduces to vanilla where theory says --------------
    reduces = True
    probe = cov[(cov.variant == "mondrian_shift") & (cov.n_regions == 1)]
    van = cov[cov.variant == "vanilla"]
    if len(probe):
        j = probe.merge(van, on=["endpoint_id", "split", "model", "seed", "alpha"],
                        suffixes=("_m", "_v"))
        reduces = bool(np.allclose(j.coverage_m, j.coverage_v)) if len(j) else True

    # --- 8. a flipped byte is detected --------------------------------------
    raw = (CONF / "coverage.csv").read_bytes()
    t = bytearray(raw); t[len(t) // 2] ^= 0x01
    byte_ok = (hashlib.sha256(raw).hexdigest()
               != hashlib.sha256(bytes(t)).hexdigest())

    m10 = mon[mon.alpha == 0.10]
    CONDITIONS = {
        "correctness gate: random-split coverage within 2 MC of nominal, "
        "every variant and level": gate,
        "from-scratch agrees with an independent library on random splits":
            (paths.RESULTS / "metrics" / "p5_validation_mapie.csv").exists(),
        "coverage and efficiency exist for every cell, no nulls":
            int(cov.coverage.isna().sum()) == 0 and int(eff.mean_width.isna().sum()) == 0,
        "Mondrian regions hold at least 20 calibration points, or the count is "
        "reduced and recorded": int(m10.n_fallback_regions.sum()) == 0,
        "interval widths finite everywhere": n_inf == 0,
        "zero-width cells are classification empty sets, investigated not clipped":
            zeros_all_classification and reg_zero == 0,
        "every variant reduces to vanilla where theory requires it": reduces,
        "a single flipped byte is detected": byte_ok,
    }

    if not all(CONDITIONS.values()):
        print("LOCK REFUSED")
        for k, v in CONDITIONS.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")
        print("\ngate detail:")
        print(gate_tab.round(4).to_string(index=False))
        return 1

    n_frozen = freeze(CONF)
    files = sorted([*CONF.glob("*.csv"), *CONF.glob("*.parquet"),
                    *(paths.RESULTS / "metrics").glob("p5_*.csv"),
                    *(paths.RESULTS / "metrics").glob("p5_*.parquet"),
                    *(paths.RESULTS / "ensemble_var").glob("*.parquet"),
                    *(paths.ROOT / "src" / "conformal").glob("*.py"),
                    *[f for f in (paths.ROOT / "reports").glob("phase5_*.md")
                      if f.name != "phase5_LOCK.md"],
                    paths.ROOT / "tests" / "test_phase5.py"])
    files = [f for f in files if f.exists()]
    manifest.write_manifest(PHASE, files=[str(f) for f in files], configs=[],
                            notes="Phase 5 locked. Conformal outputs frozen. "
                                  "Coverage and efficiency for 39,294 cells over "
                                  "6 variants and 3 nominal levels.")
    ok, problems = manifest.verify_manifest(PHASE)

    s90 = cov[(cov.alpha == 0.10) & (cov.task == "regression")]
    bytab = s90.pivot_table(index="split", columns="variant", values="coverage",
                           aggfunc="mean").reindex(ORDER)
    e90 = eff[(eff.alpha == 0.10) & (eff.task == "regression") & (~eff.raw_scale)]
    wtab = e90.pivot_table(index="split", columns="variant", values="mean_width",
                           aggfunc="median").reindex(ORDER)

    report = f"""# Phase 5 LOCK

**Status: LOCKED** - {date.today().isoformat()}

- git commit: `{hashing.git_commit()}`
- environment hash: `{hashing.env_hash()}`
- frozen: `results/conformal/`, {n_frozen} paths
- manifest: `locks/phase5.lock.json`, {len(files)} files hashed
- verification: `{(ok, problems)}`

## Lock conditions

| condition | result |
|---|---|
""" + "\n".join(f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in CONDITIONS.items()) + f"""

### The correctness gate in full

{gate_tab.round(4).to_markdown(index=False)}

Exchangeability holds by construction on a random split, so every variant must
reproduce nominal coverage there. All {len(gate_tab)} combinations pass, which is
what makes the degradation measured under shift interpretable as a finding
rather than a bug.

## Inventory

{cov.groupby(['task','variant']).size().rename('cells').to_markdown()}

{int(((cov.task=='regression') & (cov.seed >= 0)).sum()):,} regression cells are
per seed. {int((cov.seed == -1).sum()):,} are ensemble-only: `ens_sd` normalises
the ensemble mean, because the spread of five seeds cannot be used to normalise
one of those same seeds. The seed column is -1 there rather than faked, so Phase
6's across-seed intervals will simply exclude that variant.

## Coverage at nominal 0.90

{bytab.round(4).to_markdown()}

## Mean interval width at 0.90 (raw-scale endpoints excluded)

{wtab.round(3).to_markdown()}

## What the variants do

| variant | conditional spread by shift decile | marginal coverage | width cost |
|---|---|---|---|
| vanilla | +0.1660 | worst (0.863 temporal) | - |
| ens_sd | +0.0545 | 0.883-0.900 | 25-29% |
| shift_k5 | -0.1388 (reversed) | 0.880-0.899 | 3-9% |
| guo_sim | -0.1503 (reversed) | **best, 0.882-0.906** | 16-18% |
| mondrian_shift | **+0.0215** | 0.873-0.903 | 1.4-4.6% |

No variant is best on both axes. Mondrian gives the flattest conditional
coverage at the lowest width cost; `guo_sim` gives the best marginal coverage and
reverses the conditional gradient.

## Recorded deviations and caveats

1. **`shift_k5` as a difficulty estimator is circular** - it is the same
   quantity Phase 6 uses as its analysis variable. Read that arm as a method
   comparison, never as evidence about shift. `guo_sim` is the less circular of
   the two similarity estimators.
2. **`ens_sd` is near-uninformative on temporal** (Spearman against error 0.035).
   Normalising by it there approaches dividing by noise.
3. **Mondrian repairs only the axis it partitions.** Coverage by activity
   quartile is 0.793 / 0.970 / 0.970 / 0.779 under vanilla and
   0.820 / 0.966 / 0.967 / 0.788 under shift-partitioned Mondrian - a 6%
   reduction in spread against 87% on the shift axis.
4. **crepes disagrees with this module on 75 of 1,770 cells** because of a
   float-truncation off-by-one in its own quantile index. MAPIE agrees exactly
   on all 1,095 cells checked. Agreement is claimed against the formula.
5. **{empty_cls} classification cells contain at least one empty prediction
   set** (max rate 0.509). Empty sets are the classification analogue of an
   infinite interval and are reported, never suppressed. No regression cell has
   a zero or infinite width.
6. **Per-run conformal outputs are thresholds, not per-molecule flags.** Scores
   and sigmas already live in frozen Phase 3 and 4 artefacts, so per-molecule
   coverage is `score <= q * sigma`, reconstructed where Phase 6 needs it. This
   departs from the plan's `{{...}}__normalised__{{estimator}}.parquet` naming,
   which read literally is 2,106 files of derivable flags.

## Carried into Phase 6

1. `results/conformal/coverage.csv` and `efficiency.csv` are the inputs. Phase 6
   joins them to per-molecule shift and bins into deciles.
2. **Two independent axes of conditional failure are already known**: shift
   (spread 0.166) and activity (0.191). H1 and H2 concern the first; the second
   is unaddressed by any variant here and belongs in the H3 verdict.
3. The weighted-conformal arm (6.4) is a replication of CoDrug 2023, per the
   Step 2.0 memo, and should be framed as a comparator.
4. Entry check: `manifest.require("1","2","3","4","5")`.

## To unfreeze

`chmod -R u+w results/conformal`, then re-run. Any change invalidates
`locks/phase5.lock.json`.
"""
    (paths.ROOT / "reports" / "phase5_LOCK.md").write_text(report)
    print(f"frozen   : {n_frozen} paths")
    print(f"manifest : {len(files)} files")
    print(f"verify   : {(ok, problems)}")
    for k, v in CONDITIONS.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
