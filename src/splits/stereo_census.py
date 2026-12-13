"""Phase 3.0: how many rows share a constitution but differ only in stereochemistry.

Phase 2 deduplicated on the full InChIKey so enantiomers stay distinct rows -
they have different measured potencies and merging them merges two different
compounds. But Morgan fingerprints are computed without chirality by default, so
such a pair is at Tanimoto 1.0 to each other. Any split that does not keep them
together puts one in train and the other in test at perfect similarity, and
every supposedly hard regime leaks.

The InChIKey's first block is the constitution hash; stereochemistry lives in the
second block. Grouping on the first block therefore groups stereoisomers exactly.

This script measures the scale, so step 3.2 knows whether skeleton groups must be
atomic when filling partitions, and the paper knows what it cost.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import TanimotoSimilarity

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import paths  # noqa: E402

RDLogger.DisableLog("rdApp.*")
V2 = paths.PROCESSED / "v2"
GEN_PLAIN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
GEN_CHIRAL = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True)


def census_one(eid: str) -> dict:
    df = pd.read_parquet(V2 / f"{eid}.parquet")
    df = df.assign(skeleton=df.inchikey.str.split("-").str[0])
    size = df.groupby("skeleton").inchikey.transform("size")
    multi = df[size > 1]
    g = multi.groupby("skeleton")

    spreads = g.label.agg(lambda s: float(s.max() - s.min())) if len(multi) else pd.Series(dtype=float)
    q1, q3 = df.label.quantile([0.25, 0.75])
    iqr = float(q3 - q1)

    return dict(
        endpoint_id=eid, source=df.source.iloc[0], task=df.task.iloc[0],
        n_rows=len(df), n_skeletons=int(df.skeleton.nunique()),
        n_multi_groups=int(g.ngroups) if len(multi) else 0,
        n_rows_in_multi=len(multi),
        pct_rows_in_multi=round(100 * len(multi) / len(df), 2),
        largest_group=int(size.max()),
        label_iqr=round(iqr, 4),
        spread_median=round(float(spreads.median()), 4) if len(spreads) else None,
        spread_p90=round(float(spreads.quantile(0.9)), 4) if len(spreads) else None,
        spread_max=round(float(spreads.max()), 4) if len(spreads) else None,
        spread_over_iqr=(round(float(spreads.median()) / iqr, 3)
                         if len(spreads) and iqr else None),
    )


def tanimoto_probe(man: pd.DataFrame, n_groups: int = 300) -> pd.DataFrame:
    """Direct evidence: what is the within-group similarity, with and without chirality."""
    rows = []
    for r in man.itertuples():
        df = pd.read_parquet(V2 / f"{r.endpoint_id}.parquet")
        df = df.assign(skeleton=df.inchikey.str.split("-").str[0])
        size = df.groupby("skeleton").inchikey.transform("size")
        multi = df[size > 1]
        if not len(multi):
            continue
        for skel, g in list(multi.groupby("skeleton"))[:6]:
            mols = [Chem.MolFromSmiles(s) for s in g.smiles]
            mols = [m for m in mols if m is not None]
            if len(mols) < 2:
                continue
            fp_p = [GEN_PLAIN.GetFingerprint(m) for m in mols]
            fp_c = [GEN_CHIRAL.GetFingerprint(m) for m in mols]
            pairs_p = [TanimotoSimilarity(fp_p[i], fp_p[j])
                       for i in range(len(mols)) for j in range(i + 1, len(mols))]
            pairs_c = [TanimotoSimilarity(fp_c[i], fp_c[j])
                       for i in range(len(mols)) for j in range(i + 1, len(mols))]
            rows.append(dict(endpoint_id=r.endpoint_id, skeleton=skel, n=len(mols),
                             tanimoto_plain=round(float(np.max(pairs_p)), 4),
                             tanimoto_chiral=round(float(np.max(pairs_c)), 4),
                             label_spread=round(float(g.label.max() - g.label.min()), 4)))
            if len(rows) >= n_groups:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def main() -> int:
    man = pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")
    c = pd.DataFrame([census_one(r.endpoint_id) for r in man.itertuples()])
    c.to_csv(paths.RESULTS / "metrics" / "stereo_groups.csv", index=False)

    pd.set_option("display.width", 240)
    print("=== endpoints with the most rows in multi-stereoisomer groups ===")
    print(c.nlargest(15, "pct_rows_in_multi")[
        ["endpoint_id", "source", "n_rows", "n_skeletons", "n_multi_groups",
         "n_rows_in_multi", "pct_rows_in_multi", "largest_group",
         "spread_median", "spread_over_iqr"]].to_string(index=False))

    print("\n=== totals ===")
    print(f"  rows                      : {int(c.n_rows.sum()):,}")
    print(f"  distinct constitutions    : {int(c.n_skeletons.sum()):,}")
    print(f"  multi-stereoisomer groups : {int(c.n_multi_groups.sum()):,}")
    print(f"  rows inside such a group  : {int(c.n_rows_in_multi.sum()):,}"
          f"  ({100 * c.n_rows_in_multi.sum() / c.n_rows.sum():.2f}%)")
    print(f"  endpoints with none       : {int((c.n_multi_groups == 0).sum())} of {len(c)}")
    print(f"  largest single group      : {int(c.largest_group.max())}")
    print(f"  median label spread       : {c.spread_median.median():.4f}"
          f"   (median of per-endpoint medians)")
    print(f"  median spread / label IQR : {c.spread_over_iqr.median():.3f}")

    print("\n=== direct check: within-group ECFP4 similarity ===")
    probe = tanimoto_probe(man)
    probe.to_csv(paths.RESULTS / "metrics" / "stereo_tanimoto_probe.csv", index=False)
    if len(probe):
        print(f"  groups probed                 : {len(probe)}")
        print(f"  median max Tanimoto, no chirality : {probe.tanimoto_plain.median():.4f}")
        print(f"  fraction at exactly 1.0           : "
              f"{100 * float((probe.tanimoto_plain >= 0.9999).mean()):.1f}%")
        print(f"  median max Tanimoto, with chirality: {probe.tanimoto_chiral.median():.4f}")
        print(f"  groups whose labels differ >1 log  : "
              f"{int((probe.label_spread > 1.0).sum())} of {len(probe)}")
        print("\n  worst label disagreements among identical-fingerprint pairs:")
        print(probe.nlargest(8, "label_spread").to_string(index=False))
    print("\nwrote stereo_groups.csv and stereo_tanimoto_probe.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
