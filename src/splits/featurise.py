"""Phase 3.1: cache features once, so no later phase recomputes a fingerprint.

ECFP4 and ECFP6 at 2048 bits, bit-packed, plus the RDKit 2D descriptor block.
Every array records the SHA-256 of the parquet it indexes: the feature-to-label
join is the off-by-one that produces a model which cannot learn, and it is item
two in the execution plan's diagnostic order.

Descriptor failures are counted and recorded, never silently filled, and columns
are never dropped per endpoint - see reports/phase3_decisions.md D2.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, paths  # noqa: E402

RDLogger.DisableLog("rdApp.*")
V2 = paths.PROCESSED / "v2"
OUT = paths.ARTIFACTS / "features"
N_BITS = 2048

GENERATORS = {
    "ecfp4": dict(radius=2, fpSize=N_BITS),
    "ecfp6": dict(radius=3, fpSize=N_BITS),
}


def _gen(name: str):
    return rdFingerprintGenerator.GetMorganGenerator(**GENERATORS[name])


def featurise_one(eid: str) -> dict:
    t0 = time.time()
    src = V2 / f"{eid}.parquet"
    df = pd.read_parquet(src)
    n = len(df)
    mols = [Chem.MolFromSmiles(s) for s in df.smiles]
    n_fail = sum(m is None for m in mols)
    if n_fail:
        return dict(endpoint_id=eid, error=f"{n_fail} SMILES failed to parse")

    meta = dict(endpoint_id=eid, n_rows=n,
                source_parquet=str(src.relative_to(paths.ROOT)),
                source_sha256=hashing.sha256_file(src),
                n_bits=N_BITS, bit_order="np.packbits, bitorder='big'",
                generators={k: dict(v) for k, v in GENERATORS.items()},
                includeChirality=False)

    for name in GENERATORS:
        gen = _gen(name)
        bits = np.zeros((n, N_BITS), dtype=np.uint8)
        for i, m in enumerate(mols):
            bits[i] = np.frombuffer(
                gen.GetFingerprintAsNumPy(m).astype(np.uint8).tobytes(), dtype=np.uint8)
        packed = np.packbits(bits, axis=1, bitorder="big")
        np.save(OUT / f"{eid}__{name}.npy", packed)
        meta[f"{name}_shape"] = list(packed.shape)
        meta[f"{name}_density"] = round(float(bits.mean()), 5)

    desc = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols])
    # Two distinct causes, counted apart because they have different fixes.
    #   nonfinite : RDKit itself returned NaN or inf - the BCUT2D set and the
    #               Gasteiger partial charges do this for elements it has no
    #               parameters for (selenium, boron, silicon). Chemical, not
    #               numerical; the molecules are real and stay.
    #   oversize  : finite in float64 but beyond float32 range. Ipc only, whose
    #               value grows exponentially with molecular size.
    lim = float(np.finfo(np.float32).max)
    nonfinite = ~np.isfinite(desc)
    oversize = np.isfinite(desc) & (desc.abs() > lim)
    n_nan_rdkit, n_overflow = nonfinite.sum(), oversize.sum()

    # Ipc keeps float64 so a storage choice does not destroy real values.
    WIDE = [c for c in desc.columns if c == "Ipc"]
    NARROW = [c for c in desc.columns if c not in WIDE]
    desc = pd.concat(
        [desc[NARROW].mask(nonfinite[NARROW] | oversize[NARROW]).astype("float32"),
         desc[WIDE].mask(nonfinite[WIDE]).astype("float64")],
        axis=1)[[c for c in list(nonfinite.columns)]]
    n_null = desc.isna().sum()
    n_const = desc.nunique(dropna=True) <= 1
    desc.insert(0, "row_index", np.arange(n, dtype=np.int32))
    desc.to_parquet(OUT / f"{eid}__desc2d.parquet", index=False)

    meta.update(n_descriptors=int(desc.shape[1] - 1),
                n_desc_nan_rdkit_cells=int(n_nan_rdkit.sum()),
                desc_nan_rdkit_columns={k: int(v) for k, v in n_nan_rdkit[n_nan_rdkit > 0].items()},
                n_desc_overflow_cells=int(n_overflow.sum()),
                desc_overflow_columns={k: int(v) for k, v in n_overflow[n_overflow > 0].items()},
                float64_columns=WIDE,
                n_desc_with_nulls=int((n_null > 0).sum()),
                n_desc_all_null=int((n_null == n).sum()),
                n_desc_constant=int(n_const.sum()),
                desc_null_columns={k: int(v) for k, v in n_null[n_null > 0].items()},
                desc_constant_columns=sorted(n_const[n_const].index.tolist()))
    (OUT / f"{eid}__features.json").write_text(json.dumps(meta, indent=2))

    return dict(endpoint_id=eid, source=df.source.iloc[0], n_rows=n,
                n_descriptors=meta["n_descriptors"],
                n_desc_nan_rdkit_cells=meta["n_desc_nan_rdkit_cells"],
                n_desc_overflow_cells=meta["n_desc_overflow_cells"],
                n_desc_with_nulls=meta["n_desc_with_nulls"],
                n_desc_all_null=meta["n_desc_all_null"],
                n_desc_constant=meta["n_desc_constant"],
                ecfp4_density=meta["ecfp4_density"],
                ecfp6_density=meta["ecfp6_density"],
                seconds=round(time.time() - t0, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")
    todo = man if not a.only else man[man.endpoint_id.isin(a.only.split(","))]
    if not a.force:
        done = {p.name.split("__")[0] for p in OUT.glob("*__features.json")}
        todo = todo[~todo.endpoint_id.isin(done)]
    ids = list(todo.endpoint_id)
    print(f"featurising {len(ids)} endpoints on {a.jobs} workers\n")

    res = []
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(featurise_one, ids), 1):
            res.append(r)
            if "error" in r:
                print(f"[{i}/{len(ids)}] FAIL {r['endpoint_id']}: {r['error']}")
            else:
                print(f"[{i}/{len(ids)}] {r['endpoint_id']:32} {r['n_rows']:>6} rows  "
                      f"desc={r['n_descriptors']} rdkit_nan={r['n_desc_nan_rdkit_cells']:<5} "
                      f"f32_overflow={r['n_desc_overflow_cells']:<4} "
                      f"null_cols={r['n_desc_with_nulls']:<3} "
                      f"const={r['n_desc_constant']:<3} {r['seconds']}s", flush=True)

    rep = pd.DataFrame(res)
    if ids:
        path = paths.RESULTS / "metrics" / "feature_report.csv"
        if path.exists() and not a.force and a.only:
            rep = pd.concat([pd.read_csv(path), rep]).drop_duplicates(
                "endpoint_id", keep="last")
        rep.to_csv(path, index=False)

    print("\n=== summary ===")
    if "error" in rep.columns and rep.error.notna().any():
        print(rep[rep.error.notna()].to_string(index=False))
        return 1
    print(f"endpoints featurised : {len(rep)}")
    print(f"ECFP4 density        : {rep.ecfp4_density.min():.4f}-{rep.ecfp4_density.max():.4f}")
    print(f"descriptors          : {sorted(rep.n_descriptors.unique())}")
    print(f"endpoints w/ dead cols: {int((rep.n_desc_all_null > 0).sum())}")
    print(f"RDKit NaN cells      : {int(rep.n_desc_nan_rdkit_cells.sum())}"
          f"  on {int((rep.n_desc_nan_rdkit_cells > 0).sum())} endpoints")
    # Cells whose float64 value exceeds float32 range. Not a loss: every such
    # column is kept as float64 (D3), so the figure is informational. What must
    # be zero is oversize cells in a column NOT kept as float64, asserted by
    # tests/test_phase3.py against the per-column breakdown.
    print(f"beyond float32 range : {int(rep.n_desc_overflow_cells.sum())}"
          f"  on {int((rep.n_desc_overflow_cells > 0).sum())} endpoints"
          f"  (all Ipc, preserved as float64)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
