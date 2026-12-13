"""Phase 4.2: the tabular design matrix, built once per endpoint.

Building the matrix costs more than fitting a tree on it, and one endpoint's
matrix serves 5 splits x 2 families x 5 seeds = 50 runs, so it is cached.

The column set is identical across all 51 endpoints (Phase 3 verified this), and
it stays identical here: constant columns are NOT dropped per endpoint, because
a per-endpoint column set would make the design matrix a function of the
endpoint and break any cross-endpoint comparison of feature importance.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from src.common import paths

FEAT = paths.ARTIFACTS / "features"
_CACHE: dict[str, dict] = {}


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tabular(endpoint_id: str, verify: bool = True) -> dict:
    """ECFP4 2048 bits + RDKit 2D descriptors as one float32 matrix, NaN intact.

    NaN are left in place: imputation uses the fit partition's median and so
    cannot be done until a split and a seed are chosen (decision D14).
    """
    if endpoint_id in _CACHE:
        return _CACHE[endpoint_id]

    side = json.loads((FEAT / f"{endpoint_id}__features.json").read_text())
    src = paths.PROCESSED / "v2" / f"{endpoint_id}.parquet"
    if verify and _sha256(src) != side["source_sha256"]:
        raise RuntimeError(f"{endpoint_id}: v2 parquet does not match the "
                           f"features sidecar - features are stale")

    packed = np.load(FEAT / f"{endpoint_id}__ecfp4.npy")
    bits = np.unpackbits(packed, axis=1, bitorder="big")[:, :side["n_bits"]]

    desc = pd.read_parquet(FEAT / f"{endpoint_id}__desc2d.parquet")
    # row_index is the join key Phase 3 stored alongside the descriptors. It
    # equals row position exactly, so leaving it in the design matrix hands the
    # model row order as a feature - and in the temporal regime row order is
    # nearly the label's publication year. Dropped, and its absence asserted.
    desc = desc.drop(columns=[c for c in ("row_index", "inchikey", "smiles")
                              if c in desc.columns])
    if desc.shape[1] != side["n_descriptors"]:
        raise RuntimeError(f"{endpoint_id}: {desc.shape[1]} descriptor columns "
                           f"after dropping keys, sidecar says "
                           f"{side['n_descriptors']}")
    if "Ipc" in desc.columns:
        # monotone, so tree splits are identical; brings 1.3e40 inside float32 (D14)
        desc["Ipc"] = np.log1p(desc["Ipc"].astype("float64").clip(lower=0))
    desc_cols = list(desc.columns)

    X = np.empty((bits.shape[0], bits.shape[1] + len(desc_cols)), dtype=np.float32)
    X[:, :bits.shape[1]] = bits
    X[:, bits.shape[1]:] = desc.to_numpy(dtype=np.float32)
    del bits, packed

    nan_cols = np.where(np.isnan(X).any(axis=0))[0]

    tab = pd.read_parquet(src, columns=["label", "censored", "task", "inchikey"])
    groups = tab.inchikey.str.split("-").str[0].to_numpy()

    out = {
        "X": X,
        "columns": [f"ecfp4_{i}" for i in range(side["n_bits"])] + desc_cols,
        "nan_cols": nan_cols,
        "y": tab.label.to_numpy(dtype=np.float64),
        "censored": tab.censored.to_numpy(dtype=np.int8),
        "task": tab.task.iloc[0],
        "groups": groups,
        "sidecar": side,
    }
    _CACHE.clear()          # one endpoint at a time; 9 GB of RAM is the budget
    _CACHE[endpoint_id] = out
    return out


def load_labels(endpoint_id: str) -> dict:
    """Labels, censoring, task and constitution groups - no design matrix.

    The graph model never touches the fingerprint or descriptor block, so
    building it wastes ~120 MB per endpoint on the largest datasets. With three
    sharded trainers on a 9 GB machine that margin matters.
    """
    tab = pd.read_parquet(paths.PROCESSED / "v2" / f"{endpoint_id}.parquet",
                          columns=["label", "censored", "task", "inchikey",
                                   "smiles"])
    return {"y": tab.label.to_numpy(dtype=np.float64),
            "censored": tab.censored.to_numpy(dtype=np.int8),
            "task": tab.task.iloc[0],
            "groups": tab.inchikey.str.split("-").str[0].to_numpy(),
            "smiles": tab.smiles.tolist()}


def carve_validation(train_idx, groups, seed: int, fraction: float):
    """Hold out ~`fraction` of train for early stopping, grouped on constitution.

    Grouped so a near-twin cannot sit in val while its twin trains (D10) - the
    same invariant Phase 3 enforced across partitions. Reseeded per run, so
    `seed` covers the carve as well as initialisation and data order.
    """
    train_idx = np.asarray(train_idx)
    g = groups[train_idx]
    uniq = np.unique(g)
    rng = np.random.RandomState(seed * 7919 + 13)
    rng.shuffle(uniq)

    target = max(1, int(round(len(train_idx) * fraction)))
    counts = pd.Series(g).value_counts()
    chosen, n = [], 0
    for grp in uniq:
        if n >= target or len(chosen) >= len(uniq) - 1:
            break
        chosen.append(grp)
        n += int(counts[grp])

    in_val = np.isin(g, chosen)
    return train_idx[~in_val], train_idx[in_val]


def materialise(X, idx, nan_cols, medians=None):
    """Slice rows and impute the NaN columns. medians=None computes them here
    (fit partition); pass them in for cal and test so no label-side information
    from those partitions ever reaches the imputation."""
    A = X[np.asarray(idx)]
    if not nan_cols.size:
        return A, np.zeros(0, dtype=np.float32)
    if True:
        sub = A[:, nan_cols]
        if medians is None:
            medians = np.nanmedian(sub, axis=0)
            medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
        bad = np.isnan(sub)
        if bad.any():
            sub[bad] = medians[np.where(bad)[1]]
            A[:, nan_cols] = sub
    return A, medians
