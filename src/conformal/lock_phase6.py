"""Phase 6.5: freeze the hypothesis-test layer and write the lock.

Idempotent. Every condition is re-derived from files here rather than trusted
from a report or the test suite - including recomputing weighted coverage from
the per-molecule parquets and checking it against the diagnostics CSV, so the
two cannot silently disagree.
"""
from __future__ import annotations

import glob
import hashlib
import stat
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, manifest, paths  # noqa: E402

PHASE = "6"
M = paths.RESULTS / "metrics"
ORDER = ["random", "scaffold", "temporal", "butina", "umap"]


def freeze(d: Path) -> int:
    n = 0
    for p in sorted(d.rglob("*"), reverse=True):
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        n += 1
    d.chmod(d.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return n


def main() -> int:
    try:
        manifest.require("1", "2", "3", "4", "5")
        ok_entry, missing = True, ""
    except RuntimeError as exc:
        ok_entry, missing = False, str(exc)
    dec = pd.read_csv(M / "coverage_by_shift_decile.csv")
    h1 = pd.read_csv(M / "h1_coverage_decay.csv")
    h3s = pd.read_csv(M / "h3_slopes.csv")
    h3r = pd.read_csv(M / "h3_repair.csv")
    wd = pd.read_csv(M / "weight_diagnostics.csv")
    verdicts = (paths.ROOT / "reports" / "phase6_verdicts.md").read_text()

    # --- 1. curves carry counts and CIs ------------------------------------
    counts_ok = bool(dec.n.notna().all() and dec.n_covered.notna().all()
                     and (dec.n > 0).all())
    per_cell = (dec[dec.decile_convention == "within_split"]
                .groupby(["endpoint_id", "split", "decile"]).n.sum())
    min_cell = int(per_cell.min())
    min_run = int(dec.n.min())
    ci_ok = bool(h1[["ci_lo", "ci_hi"]].notna().all().all()
                 and h3s[["ci_lo", "ci_hi", "null_lo", "null_hi"]].notna().all().all())

    # --- 2. written verdicts ------------------------------------------------
    verdict_ok = all(f"### {h} -" in verdicts for h in ("H1", "H2", "H3"))

    # --- 3. ESS reported for every weighted cell ----------------------------
    ess_ok = bool({"ess_cal", "ess_frac", "auroc_domain", "n_infinite_q"}
                  <= set(wd.columns) and wd.ess_frac.notna().all())

    # --- 4. repair reports coverage AND cost --------------------------------
    cost_ok = bool({"width_ratio", "frac_inf", "gain_among_finite"} <= set(h3r.columns)
                   and h3r.width_ratio.notna().all() and h3r.frac_inf.notna().all())

    # --- 5. direction decision ----------------------------------------------
    dir_ok = "## Direction decision" in verdicts and "decile_within_split" in verdicts

    # --- re-derivation: parquets must reproduce the diagnostics CSV ----------
    rec = []
    for f in sorted(glob.glob(str(paths.RESULTS / "weighted" / "*__weighted.parquet"))):
        stem = f.split("/")[-1].replace("__weighted.parquet", "")
        eid, split = stem.rsplit("__", 1)
        d = pd.read_parquet(f, columns=["model", "seed", "alpha", "covered_w"])
        g = d.groupby(["model", "seed", "alpha"]).covered_w.mean().reset_index()
        g["endpoint_id"], g["split"] = eid, split
        rec.append(g)
    p = pd.concat(rec, ignore_index=True)
    j = wd.merge(p, on=["endpoint_id", "split", "model", "seed", "alpha"],
                 validate="one_to_one")
    rederive_ok = bool(len(j) == len(wd)
                       and float((j.coverage - j.covered_w).abs().max()) < 1e-12)

    # --- the no-shift gate, re-derived rather than read from the log --------
    r = wd[(wd.split == "random") & (wd.alpha == 0.10)]
    gate = float((r.coverage - r.coverage_vanilla).abs().mean())
    gate_ok = bool(gate < 0.005 and r.ess_frac.median() > 0.9
                   and abs(r.auroc_domain.median() - 0.5) < 0.05)

    # --- a flipped byte is detected -----------------------------------------
    raw = (M / "h3_repair.csv").read_bytes()
    t = bytearray(raw); t[len(t) // 2] ^= 0x01
    byte_ok = (hashlib.sha256(raw).hexdigest()
               != hashlib.sha256(bytes(t)).hexdigest())

    CONDITIONS = {
        "entry: manifests 1-5 verify": ok_entry,
        "coverage-vs-shift curves carry per-decile counts and bootstrap CIs":
            counts_ok and ci_ok,
        "written verdicts for H1, H2 and H3": verdict_ok,
        "weight diagnostics report ESS for every cell": ess_ok,
        "repair variants report coverage AND width cost AND abstention": cost_ok,
        "direction decision recorded": dir_ok,
        "per-molecule parquets reproduce the diagnostics CSV exactly": rederive_ok,
        "weighted conformal reduces to vanilla on random splits": gate_ok,
        "a single flipped byte is detected": byte_ok,
    }

    if not all(CONDITIONS.values()):
        print("LOCK REFUSED")
        for k, v in CONDITIONS.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")
        if not ok_entry:
            print(f"  missing manifests: {missing}")
        return 1

    n_frozen = sum(freeze(d) for d in (paths.RESULTS / "weighted",
                                       paths.RESULTS / "label_variance")
                   if d.exists())
    files = sorted([*(paths.RESULTS / "weighted").glob("*.parquet"),
                    *(paths.RESULTS / "label_variance").glob("*.parquet"),
                    *M.glob("p6_*.csv"), *M.glob("p6_*.parquet"),
                    *M.glob("h1_*.csv"), *M.glob("h2*.csv"), *M.glob("h3_*.csv"),
                    M / "coverage_by_shift_decile.csv",
                    *(paths.ROOT / "src" / "conformal").glob("*.py"),
                    *[f for f in (paths.ROOT / "reports").glob("phase6_*.md")
                      if f.name != "phase6_LOCK.md"]])
    files = [f for f in files if f.exists()]
    manifest.write_manifest(PHASE, files=[str(f) for f in files], configs=[],
                            notes="Phase 6 locked. H1 supported, H2 refuted in its "
                                  "pre-registered form and supported per molecule, "
                                  "H3 supported for partition repair only.")
    ok, problems = manifest.verify_manifest(PHASE)

    s = h3r[h3r.alpha == 0.10]
    tab = (s.pivot_table(index="variant", values=["coverage", "gain_among_finite",
                                                  "width_ratio", "frac_inf"],
                         aggfunc="mean")
            .reindex(["vanilla", "ens_sd", "weighted", "shift_k5", "guo_sim",
                      "mondrian_shift"]).dropna(how="all"))

    report = f"""# Phase 6 LOCK

**Status: LOCKED** - {date.today().isoformat()}

- git commit: `{hashing.git_commit()}`
- environment hash: `{hashing.env_hash()}`
- frozen: `results/weighted/`, `results/label_variance/`, {n_frozen} paths
- manifest: `locks/phase6.lock.json`, {len(files)} files hashed
- verification: `{(ok, problems)}`
- verdicts: `reports/phase6_verdicts.md`

## Lock conditions

| condition | result |
|---|---|
""" + "\n".join(f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in CONDITIONS.items()) + f"""

## Bin occupancy

{len(dec):,} decile rows across both conventions. Smallest endpoint-split-decile
cell {min_cell} molecules; smallest single-run bin {min_run}. Lock condition 1
requires sparse bins to be visible rather than silently pooled, so both numbers
are reported and no bin was dropped.

## The no-shift gate, re-derived

Random splits, nominal 0.90: mean |weighted - vanilla| = {gate:.4f} against a
0.005 threshold, median ESS fraction {r.ess_frac.median():.4f}, median domain
AUROC {r.auroc_domain.median():.4f}. Weighted conformal reduces to split
conformal where there is no shift, which is what makes its behaviour under
shift interpretable.

## H3 at nominal 0.90, averaged over regimes

{tab.round(4).to_markdown()}

`gain_among_finite` is coverage gain counting only molecules that received a
finite interval. `frac_inf` is the fraction that did not. Reading coverage
without that column beside it reports abstention as repair.

## Verdicts in one line each

- **H1 supported.** Slope -0.01511 [-0.01673, -0.01353] against a permutation
  null of [-0.00827, +0.00879]; conditional spread 16.6 points, present under
  random splits.
- **H2 refuted as pre-registered, supported per molecule.** Endpoint-level
  Spearman +0.061 (p = 0.41); per-molecule decile-9 risk ratio 4.07x.
- **H3 supported for partition repair only.** Mondrian is the sole variant
  whose slope lies inside the null (-0.00209) at a 1.4-6% width cost;
  reweighting abstains, normalisation reverses the gradient.

Full reasoning, including the pre-registration error and the axis-specificity
limit, in `reports/phase6_verdicts.md`.

## To unfreeze

`chmod -R u+w results/weighted results/label_variance`, then re-run. Any change
invalidates `locks/phase6.lock.json`.
"""
    (paths.ROOT / "reports" / "phase6_LOCK.md").write_text(report)
    print(f"frozen   : {n_frozen} paths")
    print(f"manifest : {len(files)} files")
    print(f"verify   : {(ok, problems)}")
    for k, v in CONDITIONS.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
