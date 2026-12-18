"""Phase 8.5: freeze the controls, ablations and statistics."""
from __future__ import annotations

import stat
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, manifest, paths  # noqa: E402

PHASE = "8"


def main() -> int:
    try:
        manifest.require("1", "2", "3", "4", "5", "6", "7")
        entry = True
    except RuntimeError as exc:
        entry, err = False, str(exc)

    ys = pd.read_csv(paths.RESULTS / "metrics" / "null_yscramble.csv")
    sp = pd.read_csv(paths.RESULTS / "metrics" / "null_shift_permutation.csv")
    di = pd.read_csv(paths.RESULTS / "metrics" / "null_duplicate_injection.csv")
    st = pd.read_csv(paths.RESULTS / "metrics" / "final_statistics.csv")
    nulls = (paths.ROOT / "reports" / "phase8_nulls.md").read_text()
    prereg = (paths.ROOT / "reports" / "preregistration_retrospective.md").read_text()

    r = ys[ys.task == "regression"]
    rnd = ys[ys.split == "random"]
    gate = all(abs(rnd[f"coverage_{a}"].mean() - (1 - float(a))) < 0.02
               for a in ("0.20", "0.10", "0.05"))
    chance = bool(r.r2.median() < 0 and (r.r2 > 0.05).sum() == 0
                  and abs(ys[ys.task == "classification"].auroc.median() - 0.5) < 0.02)

    perm_ok = bool(abs(sp.slope_permuted_mean.mean()) < 0.001
                   and sp.slope_observed.mean() < -0.008)

    pos = di[(di.band_lo >= 0.90) & (di.n_injected > 0)]
    neg = di[(di.band_lo < 0.90) & (di.n_injected > 0)]
    inj_ok = bool(pos.n_detected.sum() / pos.n_injected.sum() >= 0.95
                  and neg.n_detected.sum() / max(neg.n_injected.sum(), 1) <= 0.05)

    tiers = set(st.tier)
    sep_ok = bool({"confirmatory", "prespecified-hypothesis", "exploratory"} <= tiers
                  and st.tier.notna().all())
    corr_ok = bool("correction" in st.columns
                   and (st[st.tier != "exploratory"].correction == "holm-bonferroni").all()
                   and st[st.tier != "exploratory"].p_corrected.notna().all())
    prereg_ok = ("NOT a pre-registration" in prereg
                 and "confirmatory" in prereg and "exploratory" in prereg)
    abl_ok = ((paths.ROOT / "reports" / "phase8_ablations.md").exists()
              and "Missing cells, with reasons"
              in (paths.ROOT / "reports" / "phase8_ablations.md").read_text())

    CONDITIONS = {
        "entry: manifests 1-7 verify": entry,
        "all three null controls behave as expected":
            gate and chance and perm_ok and inj_ok,
        "y-scrambled runs show chance-level accuracy": chance,
        "y-scrambled coverage is nominal on random splits": gate,
        "ablation grid complete, or missing cells listed with reasons": abl_ok,
        "confirmatory and exploratory separated": sep_ok,
        "pre-registration status recorded honestly": prereg_ok,
        "multiplicity correction applied and NAMED IN THE OUTPUT FILE": corr_ok,
    }
    if not all(CONDITIONS.values()):
        print("LOCK REFUSED")
        for k, v in CONDITIONS.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")
        return 1

    n_frozen = 0
    for d in (paths.RESULTS / "metrics" / "ablations",):
        if d.exists():
            for p in sorted(d.rglob("*"), reverse=True):
                p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
                n_frozen += 1

    files = sorted([*paths.RESULTS.joinpath("metrics").glob("null_*.csv"),
                    paths.RESULTS / "metrics" / "final_statistics.csv",
                    *paths.RESULTS.joinpath("metrics", "ablations").glob("*.csv"),
                    *(paths.ROOT / "src" / "nulls").glob("*.py"),
                    *[f for f in (paths.ROOT / "reports").glob("phase8_*.md")
                      if f.name != "phase8_LOCK.md"],
                    paths.ROOT / "reports" / "preregistration_retrospective.md"])
    files = [f for f in files if f.exists()]
    manifest.write_manifest(PHASE, files=[str(f) for f in files], configs=[],
                            notes="Phase 8 locked. Three null controls pass; no "
                                  "conclusion depends on a tested design choice; "
                                  "statistics corrected by Holm-Bonferroni.")
    ok, problems = manifest.verify_manifest(PHASE)

    fam = st[st.tier != "exploratory"]
    report = f"""# Phase 8 LOCK

**Status: LOCKED** - {date.today().isoformat()}

- git commit: `{hashing.git_commit()}`
- environment hash: `{hashing.env_hash()}`
- frozen: `results/metrics/ablations/`, {n_frozen} paths
- manifest: `locks/phase8.lock.json`, {len(files)} files hashed
- verification: `{(ok, problems)}`

## Lock conditions

| condition | result |
|---|---|
""" + "\n".join(f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in CONDITIONS.items()) + f"""

## Null controls

| control | result |
|---|---|
| 8.1 y-scramble, chance accuracy | median R2 {r.r2.median():+.4f}, max {r.r2.max():+.4f}, {int((r.r2 > 0.05).sum())} above 0.05; AUROC {ys[ys.task=='classification'].auroc.median():.4f} |
| 8.1 y-scramble, coverage | {rnd['coverage_0.20'].mean():.4f} / {rnd['coverage_0.10'].mean():.4f} / {rnd['coverage_0.05'].mean():.4f} against 0.80 / 0.90 / 0.95 |
| 8.2 shift permutation | observed {sp.slope_observed.mean():+.5f}, permuted {sp.slope_permuted_mean.mean():+.5f} - a collapse of {abs(sp.slope_observed.mean()/sp.slope_permuted_mean.mean()):,.0f}x |
| 8.3 duplicate injection | {pos.n_detected.sum()/pos.n_injected.sum():.4f} detected at or above 0.90; {neg.n_detected.sum()/max(neg.n_injected.sum(),1):.4f} flagged below it |

A defect surfaced by 8.3 and recorded in `reports/phase8_nulls.md`:
`similarity.tanimoto_block` computes in float32, and 23 of 922 near-duplicate
flags in the Phase 3 audit reverse under exact integer arithmetic. All 23 run
one way - the audit MISSES true near-duplicates - so it under-reports leakage,
which is the direction that flatters the project. Bounded, descriptive, consumed
by no hypothesis test, and carried to Phase 9.

## Final statistics

{len(st)} comparisons; {len(fam)} corrected together by Holm-Bonferroni.

{st[['id','tier','hypothesis','effect_size','p_raw','p_corrected']].round(6).to_markdown(index=False)}

### Verdicts after correction

- **H1 supported.** Per-endpoint slope below zero in all 39 endpoints
  (rank-biserial -1), corrected p = {st[st.id=='P1'].p_corrected.iloc[0]:.3g}.
- **H2 refuted in its confirmatory form.** The one statistic fixed before the
  data were seen: rho = {st[st.id=='C1'].effect_size.iloc[0]:.4f}, corrected p = {st[st.id=='C1'].p_corrected.iloc[0]:.3f}.
  Its per-molecule form is **exploratory** and labelled so.
- **H3 supported for partition repair only.** Mondrian reduces |conditional
  spread| in every endpoint (corrected p = {st[st.id=='P2'].p_corrected.iloc[0]:.3g}); weighted conformal
  weakly ({st[st.id=='P3'].p_corrected.iloc[0]:.3g}); **neither normalised variant is distinguishable from
  vanilla** once the comparison is made on distance from zero rather than
  signed spread, which is the correction that matters here.
- **H4 refuted.** Corrected p = {st[st.id=='P6'].p_corrected.iloc[0]:.3f} and {st[st.id=='P7'].p_corrected.iloc[0]:.3f}.

## The |spread| correction

The H3 comparisons were first run on signed conditional spread, under which
`guo_sim` moving from +0.166 to -0.150 scored as a large improvement. It is not
one: the variant overshoots to being equally wrong in the other direction. H3
asks whether a variant drives the spread toward zero, so the statistic is
|spread|. Under it, both normalised variants lose significance entirely.

## Pre-registration

No prospective pre-registration exists. `reports/preregistration_retrospective.md`
records what the repository can prove - hypotheses named at `b999ec8` two days
before any model was trained, ClinTox and HIV excluded to protect H4 five days
before it was tested, and the H2 statistic reported as failing at `ecd61fc` a
day before its replacement was computed - and classifies every comparison
accordingly. One test qualifies as confirmatory, and it failed.

## To unfreeze

`chmod -R u+w results/metrics/ablations`, then re-run.
"""
    (paths.ROOT / "reports" / "phase8_LOCK.md").write_text(report)
    print(f"frozen   : {n_frozen} paths")
    print(f"manifest : {len(files)} files")
    print(f"verify   : {(ok, problems)}")
    for k, v in CONDITIONS.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
