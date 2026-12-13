"""Phase 4.3f: per-MOLECULE coverage against per-molecule shift.

Everything in 4.3c-e tested whether shift ranks endpoint-split PAIRS. The
project's question is per-molecule: given one unlabelled molecule, how much
should its interval be distrusted? A pair-level correlation of +0.29 says
little about that, because within a single pair the far molecules may still be
exactly the ones whose residuals exceed the calibration quantile.

Produces: coverage by shift decile within each regime, and the refusal curve -
coverage among retained molecules as the most-shifted fraction is declined.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common import paths

ORDER = ["random", "scaffold", "temporal", "butina", "umap"]
ALPHA = 0.10


def main() -> None:
    cache: dict[tuple, pd.DataFrame] = {}
    parts, widths = [], []

    files = sorted((paths.RESULTS / "residuals").glob("*__residuals.parquet"))
    for i, f in enumerate(files):
        d = pd.read_parquet(f, columns=["endpoint_id", "split", "model", "seed",
                                        "partition", "row_index", "abs_residual",
                                        "censored", "score_kind"])
        if d.score_kind.iloc[0] != "signed_error":
            continue
        d = d[d.censored == 0]
        eid, split = d.endpoint_id.iloc[0], d.split.iloc[0]
        cal = d.abs_residual[d.partition == "cal"].to_numpy()
        test = d[d.partition == "test"]
        if len(cal) == 0 or len(test) == 0:
            continue
        level = np.ceil((len(cal) + 1) * (1 - ALPHA)) / len(cal)
        if level > 1:
            continue
        thr = float(np.quantile(cal, level, method="higher"))

        key = (eid, split)
        if key not in cache:
            cache.clear()
            sh = pd.read_parquet(
                paths.RESULTS / "shift" / f"{eid}__{split}__shift.parquet",
                columns=["row_index", "shift_k5", "max_sim_to_train",
                         "decile_within_split"])
            cache[key] = sh
        m = test.merge(cache[key], on="row_index", how="inner")
        m["covered"] = (m.abs_residual <= thr).astype(np.int8)
        parts.append(m[["endpoint_id", "split", "model", "seed", "covered",
                        "shift_k5", "max_sim_to_train", "decile_within_split"]])

        cs = pd.read_parquet(paths.RESULTS / "shift_cal" /
                             f"{eid}__{split}__cal_shift.parquet",
                             columns=["shift_k5"])
        widths.append({"endpoint_id": eid, "split": split,
                       "model": d.model.iloc[0], "width": thr,
                       "cal_shift": float(cs.shift_k5.mean()),
                       "test_shift": float(m.shift_k5.mean())})
        if (i + 1) % 400 == 0:
            print(f"  {i+1}/{len(files)} runs", flush=True)

    mol = pd.concat(parts, ignore_index=True)
    w = pd.DataFrame(widths)
    print(f"\nmolecule-level predictions pooled: {len(mol):,}\n")

    print("=" * 74)
    print("MECHANISM: does absolute shift widen the interval and self-compensate?")
    print("=" * 74)
    print(f"  Spearman(cal shift,  interval width) = "
          f"{spearmanr(w.cal_shift, w.width).statistic:+.3f}")
    print(f"  Spearman(test shift, interval width) = "
          f"{spearmanr(w.test_shift, w.width).statistic:+.3f}")
    print("  A strong positive here means distance inflates cal residuals too,")
    print("  so the interval grows with it and only ASYMMETRY causes shortfall.")

    print("\n" + "=" * 74)
    print("COVERAGE BY PER-MOLECULE SHIFT DECILE (nominal 0.90)")
    print("=" * 74)
    piv = mol.pivot_table(index="decile_within_split", columns="split",
                          values="covered", aggfunc="mean")
    piv = piv[[o for o in ORDER if o in piv.columns]]
    piv["ALL"] = mol.groupby("decile_within_split").covered.mean()
    print(piv.round(4).to_string())
    n_per = mol.groupby("decile_within_split").size()
    print(f"\nmolecules per decile: {n_per.min():,} - {n_per.max():,}")

    print("\n  decile 0 = most similar to training, 9 = most distant")
    d0 = float(piv.loc[piv.index.min(), "ALL"])
    d9 = float(piv.loc[piv.index.max(), "ALL"])
    print(f"  pooled: {d0:.4f} at the near end -> {d9:.4f} at the far end "
          f"({d9-d0:+.4f})")

    rho = spearmanr(mol.decile_within_split, mol.covered).statistic
    print(f"\n  Spearman(decile, covered) over {len(mol):,} molecules: {rho:+.4f}")

    print("\n" + "=" * 74)
    print("REFUSAL CURVE - decline the most-shifted k% of test molecules")
    print("=" * 74)
    print(f"{'refuse':>8} {'retained':>10} " +
          " ".join(f"{o[:4]:>8}" for o in ORDER) + f" {'ALL':>8}")
    print("-" * 74)
    for k in (0, 5, 10, 20, 30, 50):
        cells = []
        for sp in ORDER:
            s = mol[mol.split == sp]
            if len(s) == 0:
                cells.append("     .  ")
                continue
            thr = np.quantile(s.shift_k5, 1 - k / 100) if k else np.inf
            keep = s[s.shift_k5 <= thr] if k else s
            cells.append(f"{keep.covered.mean():>8.4f}")
        thr_all = np.quantile(mol.shift_k5, 1 - k / 100) if k else np.inf
        keep_all = mol[mol.shift_k5 <= thr_all] if k else mol
        print(f"{k:>7}% {len(keep_all)/len(mol):>9.0%} " +
              " ".join(cells) + f" {keep_all.covered.mean():>8.4f}")

    mol.to_parquet(paths.RESULTS / "metrics" / "p4_molecule_coverage.parquet",
                   index=False)
    w.to_csv(paths.RESULTS / "metrics" / "p4_width_vs_shift.csv", index=False)
    print(f"\nwrote p4_molecule_coverage.parquet ({len(mol):,} rows), "
          f"p4_width_vs_shift.csv")


if __name__ == "__main__":
    main()
