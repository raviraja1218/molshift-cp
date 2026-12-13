"""Phase 3.5: freeze the split indices and shift values, write the lock.

Idempotent. Every condition is re-derived from files here rather than trusted
from the test suite, so the lock does not depend on the tests being run.
"""
from __future__ import annotations

import gzip
import json
import stat
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, manifest, paths  # noqa: E402

PHASE = "3"
SPLITS = paths.RESULTS / "splits"
SHIFT = paths.RESULTS / "shift"
V2 = paths.PROCESSED / "v2"
M = paths.RESULTS / "metrics"
LADDER = ["random", "scaffold", "butina", "umap"]


def freeze(d: Path) -> int:
    n = 0
    for p in sorted(d.rglob("*"), reverse=True):
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        n += 1
    d.chmod(d.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return n


def main() -> int:
    man = pd.read_csv(M / "endpoint_manifest.csv")
    audit = pd.read_csv(M / "leakage_audit.csv")
    sizes = pd.read_csv(M / "split_sizes.csv")
    built = sizes[sizes.n_units.notna()]

    specs = {}
    for f in sorted(SPLITS.glob("*__indices.json.gz")):
        with gzip.open(f, "rt") as fh:
            s = json.load(fh)
        specs[(s["endpoint_id"], s["split"])] = s

    expected = {(r.endpoint_id, reg) for r in man.itertuples()
                for reg in ("random", "scaffold", "butina", "umap", "temporal")
                if not (reg == "temporal" and r.source != "chembl35")}

    disjoint = union_ok = spanning = hash_ok = True
    temporal_ok = True
    for (eid, split), s in specs.items():
        part = {p: set(s["indices"][p]) for p in ("train", "cal", "test")}
        if (part["train"] & part["cal"]) or (part["train"] & part["test"]) \
                or (part["cal"] & part["test"]):
            disjoint = False
        eligible = (set(range(s["n_rows_total"])) - set(s["ineligible_indices"])
                    - set(s.get("regime_excluded_indices", [])))
        if set().union(*part.values()) != eligible:
            union_ok = False
        if s["source_sha256"] != hashing.sha256_file(V2 / f"{eid}.parquet"):
            hash_ok = False

        df = pd.read_parquet(V2 / f"{eid}.parquet", columns=["inchikey", "year_first"])
        skel = df.inchikey.str.split("-").str[0].to_numpy()
        lab = np.full(len(df), "", dtype=object)
        for p, v in part.items():
            lab[list(v)] = p
        used = lab != ""
        if (pd.DataFrame({"s": skel[used], "p": lab[used]})
                .groupby("s").p.nunique() > 1).any():
            spanning = False
        if split == "temporal":
            y = {p: df.year_first.iloc[list(v)].dropna().astype(int) for p, v in part.items()}
            if y["test"].min() < y["train"].max() or y["cal"].min() < y["train"].max():
                temporal_ok = False

    med = audit.groupby("split").shift_median.median()
    shift_rows_ok = all(
        sorted(pd.read_parquet(SHIFT / f"{e}__{s}__shift.parquet",
                               columns=["row_index"]).row_index)
        == sorted(spec["indices"]["test"])
        for (e, s), spec in specs.items())

    CONDITIONS = {
        "partitions disjoint, union equals the eligible row set":
            disjoint and union_ok,
        "pooled median shift increases random < scaffold < butina < umap":
            all(med[LADDER[i]] < med[LADDER[i + 1]] for i in range(3)),
        "temporal splits strictly ordered by document year": temporal_ok,
        "shift values present for every test molecule, no nulls":
            shift_rows_ok and int(audit.n_nulls.sum()) == 0,
        "every calibration partition holds at least 100 molecules":
            int((built.n_cal < 100).sum()) == 0,
        "no constitution group spans two partitions": spanning,
        "every split records the parquet hash it indexes, and it matches": hash_ok,
        "run inventory reconciles to 234 endpoint-split pairs":
            set(specs) == expected and len(specs) == 234,
    }

    if not all(CONDITIONS.values()):
        print("LOCK REFUSED")
        for k, v in CONDITIONS.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")
        return 1

    n_frozen = freeze(SPLITS) + freeze(SHIFT)
    files = sorted([*SPLITS.glob("*.json.gz"), *SHIFT.glob("*.parquet"),
                    *M.glob("*.csv"), *M.glob("*.json"),
                    *(paths.ROOT / "reports").glob("phase3_*.md"),
                    *(paths.RESULTS / "figures").glob("fig02__*"),
                    *(paths.ROOT / "src" / "splits").glob("*.py"),
                    *(paths.ROOT / "src" / "viz").glob("*.py"),
                    paths.ROOT / "tests" / "test_phase3.py",
                    paths.ROOT / "env" / "requirements.txt"])
    files = [f for f in files if f.exists()]
    manifest.write_manifest(PHASE, files=[str(f) for f in files], configs=[],
                            notes="Phase 3 locked. Split indices and shift values "
                                  "frozen read-only. They are the spine: every later "
                                  "result is keyed to them by row index.")
    ok, problems = manifest.verify_manifest(PHASE)

    thin = built[built.n_cal < 200]
    report = f"""# Phase 3 LOCK

**Status: LOCKED** - {date.today().isoformat()}

- git commit: `{hashing.git_commit()}`
- environment hash: `{hashing.env_hash()}`
- frozen: `results/splits/` and `results/shift/`, {n_frozen} paths
- manifest: `locks/phase3.lock.json`, {len(files)} files hashed
- verification: `{(ok, problems)}`

## Lock conditions

| condition | result |
|---|---|
""" + "\n".join(f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in CONDITIONS.items()) + f"""

Test suite: `pytest tests/` - 49 tests across Phases 1 to 3.

## What this phase delivers

{len(specs)} endpoint-split pairs: 30 ChEMBL targets x 5 regimes, 21 TDC
endpoints x 4 (no document years, so no temporal arm). {int(audit.n_test.sum()):,}
test molecules carry a shift value at k = 1, 5, 10, 25 plus both decile
conventions.

Pooled median shift: {' < '.join(f'{s} {med[s]:.4f}' for s in LADDER)}, with
temporal at {med['temporal']:.4f}. Near-duplicate leakage falls beside it from
{audit[audit.split=='random'].pct_above_sim_0_9.median():.2f}% to
{audit[audit.split=='umap'].pct_above_sim_0_9.median():.2f}%.

## Carried forward into Phase 4

1. **The run inventory is 234 pairs, not 255.** Phase 4's lock counts
   endpoints x splits x models x seeds from this number; the missing temporal
   arm on TDC is recorded explicitly in `split_sizes.csv`, not left as a gap.
2. **Row indices are positional into the frozen v2 parquet.** Every split file
   records that parquet's SHA-256. Re-verify before training.
3. **Not every row is in a split.** 46 single-atom rows are ineligible (D5) and
   1,681 rows in multi-year constitution groups are excluded from the temporal
   regime only (D8). Both sets are listed per split file.
4. **Mondrian capacity is already known.** {len(thin)} of {len(built)} pairs hold
   fewer than 200 calibration molecules and cannot support ten shift-decile
   regions at Phase 5's 20-per-region floor. Column `max_mondrian_regions` in
   `split_sizes.csv`.
5. **The regimes span shift space; they are not a severity ladder** (D7). H2
   regresses coverage on the continuous shift decile, and the global decile
   edges pool across regimes. No claim should rest on UMAP being hardest.
6. Entry check: `manifest.require("1", "2", "3")`.

## Not done

- **Figure 1, the protocol schematic.** Drafted in Phase 9 instead; it is design
  rather than data and no lock condition depends on it.
- Step 2.0's novelty memo still does not exist.
- Still no git remote.

## To unfreeze

`chmod -R u+w results/splits results/shift`, then re-run. Any change invalidates
`locks/phase3.lock.json`; `manifest.verify_manifest("3")` reports it as CHANGED.
Per the execution plan, a frozen artefact that must change becomes a NEW
versioned directory and every consuming phase is re-run deliberately.
"""
    (paths.ROOT / "reports" / "phase3_LOCK.md").write_text(report)
    print(f"frozen   : {n_frozen} paths")
    print(f"manifest : {len(files)} files")
    print(f"verify   : {(ok, problems)}")
    for k, v in CONDITIONS.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
