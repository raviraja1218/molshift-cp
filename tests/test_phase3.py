"""Phase 3 lock conditions, as executable assertions.

Run against results/splits, results/shift and artifacts/features on disk. The
phase does not lock while any of them fails.
"""
from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from src.common import hashing, paths
from src.splits import similarity as S
from src.splits.make_splits import MIN_HEAVY_ATOMS, _eligible

SPLITS = paths.RESULTS / "splits"
SHIFT = paths.RESULTS / "shift"
FEAT = paths.ARTIFACTS / "features"
V2 = paths.PROCESSED / "v2"
REGIMES = ("random", "scaffold", "butina", "umap", "temporal")


@pytest.fixture(scope="module")
def manifest():
    return pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")


@pytest.fixture(scope="module")
def specs(manifest):
    out = {}
    for f in sorted(SPLITS.glob("*__indices.json.gz")):
        with gzip.open(f, "rt") as fh:
            spec = json.load(fh)
        out[(spec["endpoint_id"], spec["split"])] = spec
    return out


def test_run_inventory_reconciles(manifest, specs):
    """30 ChEMBL x 5 regimes + 21 TDC x 4 = 234. Phase 4 counts from this."""
    expected = set()
    for r in manifest.itertuples():
        for reg in REGIMES:
            if reg == "temporal" and r.source != "chembl35":
                continue
            expected.add((r.endpoint_id, reg))
    assert len(expected) == 234
    assert set(specs) == expected


def test_partitions_are_disjoint(specs):
    bad = {}
    for key, s in specs.items():
        t, c, e = (set(s["indices"][p]) for p in ("train", "cal", "test"))
        if (t & c) or (t & e) or (c & e):
            bad[key] = len((t & c) | (t & e) | (c & e))
    assert bad == {}


def test_union_equals_the_eligible_row_set(specs):
    """Lock condition 1, as amended by decision D5."""
    bad = {}
    for (eid, split), s in specs.items():
        union = set().union(*(s["indices"][p] for p in ("train", "cal", "test")))
        eligible = (set(range(s["n_rows_total"]))
                    - set(s["ineligible_indices"])
                    - set(s.get("regime_excluded_indices", [])))
        if union != eligible:
            bad[(eid, split)] = (len(union), len(eligible))
    assert bad == {}


def test_no_single_atom_row_enters_a_partition(specs):
    """Decision D5: a one-atom fingerprint has no meaningful similarity."""
    bad = {}
    for (eid, split), s in specs.items():
        used = set().union(*(s["indices"][p] for p in ("train", "cal", "test")))
        if used & set(s["ineligible_indices"]):
            bad[(eid, split)] = len(used & set(s["ineligible_indices"]))
    assert bad == {}
    assert all(s["ineligible_rule"].startswith(f"fewer than {MIN_HEAVY_ATOMS}")
               for s in specs.values())


def test_no_constitution_group_spans_partitions(specs):
    """Decision D1: stereoisomers share an achiral fingerprint at Tanimoto 1.0."""
    bad = {}
    for (eid, split), s in specs.items():
        df = pd.read_parquet(V2 / f"{eid}.parquet", columns=["inchikey"])
        skel = df.inchikey.str.split("-").str[0].to_numpy()
        part = np.full(len(df), "", dtype=object)
        for p in ("train", "cal", "test"):
            part[s["indices"][p]] = p
        used = part != ""
        n = pd.DataFrame({"s": skel[used], "p": part[used]}).groupby("s").p.nunique()
        if (n > 1).any():
            bad[(eid, split)] = int((n > 1).sum())
    assert bad == {}


def test_calibration_floor_met(specs):
    small = {k: len(s["indices"]["cal"]) for k, s in specs.items()
             if len(s["indices"]["cal"]) < 100}
    assert small == {}


def test_no_partition_is_empty(specs):
    empty = {(k, p) for k, s in specs.items() for p in ("train", "cal", "test")
             if len(s["indices"][p]) == 0}
    assert empty == set()


def test_temporal_splits_are_strictly_ordered(specs):
    """No test compound earlier than the latest training year; no year straddles."""
    bad = {}
    for (eid, split), s in specs.items():
        if split != "temporal":
            continue
        y = pd.read_parquet(V2 / f"{eid}.parquet", columns=["year_first"]).year_first
        yr = {p: y.iloc[s["indices"][p]].dropna().astype(int) for p in ("train", "cal", "test")}
        if yr["test"].min() < yr["train"].max():
            bad[(eid, "test<train")] = (int(yr["test"].min()), int(yr["train"].max()))
        if yr["cal"].min() < yr["train"].max():
            bad[(eid, "cal<train")] = (int(yr["cal"].min()), int(yr["train"].max()))
        overlap = (set(yr["train"]) & set(yr["cal"])) | (set(yr["cal"]) & set(yr["test"]))
        if overlap:
            bad[(eid, "year straddles")] = sorted(overlap)
    assert bad == {}


def test_split_files_record_the_parquet_they_index(specs):
    cache = {}
    bad = []
    for (eid, split), s in specs.items():
        h = cache.setdefault(eid, hashing.sha256_file(V2 / f"{eid}.parquet"))
        if s["source_sha256"] != h:
            bad.append((eid, split))
    assert bad == []


def test_feature_arrays_record_the_parquet_they_index(manifest):
    bad = []
    for r in manifest.itertuples():
        meta = json.loads((FEAT / f"{r.endpoint_id}__features.json").read_text())
        if meta["source_sha256"] != hashing.sha256_file(V2 / f"{r.endpoint_id}.parquet"):
            bad.append(r.endpoint_id)
    assert bad == []


def test_shift_file_for_every_split_with_one_row_per_test_molecule(specs):
    bad = {}
    for (eid, split), s in specs.items():
        f = SHIFT / f"{eid}__{split}__shift.parquet"
        if not f.exists():
            bad[(eid, split)] = "missing"
            continue
        d = pd.read_parquet(f, columns=["row_index"])
        if sorted(d.row_index) != sorted(s["indices"]["test"]):
            bad[(eid, split)] = f"{len(d)} rows vs {len(s['indices']['test'])} test"
    assert bad == {}


def test_no_null_shift_values(specs):
    cols = [f"shift_k{k}" for k in (1, 5, 10, 25)] + ["max_sim_to_train"]
    bad = {}
    for (eid, split) in specs:
        d = pd.read_parquet(SHIFT / f"{eid}__{split}__shift.parquet", columns=cols)
        n = int(d.isna().sum().sum())
        if n:
            bad[(eid, split)] = n
    assert bad == {}


def test_both_decile_conventions_present_and_in_range(specs):
    bad = {}
    for (eid, split) in specs:
        d = pd.read_parquet(SHIFT / f"{eid}__{split}__shift.parquet")
        for col in ("decile_within_split", "decile_global"):
            if col not in d.columns:
                bad[(eid, split, col)] = "missing"
            elif not d[col].between(0, 9).all():
                bad[(eid, split, col)] = "out of range"
    assert bad == {}


def test_pooled_severity_ordering_holds():
    """Lock condition 2, stated on the pooled audit."""
    a = pd.read_csv(paths.RESULTS / "metrics" / "leakage_audit.csv")
    med = a.groupby("split").shift_median.median()
    ladder = ["random", "scaffold", "butina", "umap"]
    assert all(med[ladder[i]] < med[ladder[i + 1]] for i in range(3)), med.to_dict()


def test_butina_matches_rdkits_own_implementation():
    """Our sparse Butina is the published algorithm, not something like it."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina as RDButina
    RDLogger.DisableLog("rdApp.*")

    eid, thresh = "dili", 0.40
    smiles = pd.read_parquet(V2 / f"{eid}.parquet", columns=["smiles"]).smiles
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    n = len(fps)
    dists = []
    for i in range(1, n):
        dists.extend(1.0 - x for x in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
    ref = np.empty(n, dtype=np.int64)
    for cid, members in enumerate(RDButina.ClusterData(dists, n, 1.0 - thresh,
                                                       isDistData=True)):
        for m in members:
            ref[m] = cid

    mine = S.butina(S.unpack(np.load(FEAT / f"{eid}__ecfp4.npy")), thresh)

    def partition(labels):
        d = {}
        for i, v in enumerate(labels):
            d.setdefault(v, []).append(i)
        return {frozenset(v) for v in d.values()}

    assert partition(ref) == partition(mine)


def test_a_planted_near_duplicate_is_detected():
    """Phase 8's third null control, asserted cheaply now.

    Bit vectors only - no molecules involved, so the no-synthetic-structures
    rule is untouched.
    """
    rng = np.random.default_rng(0)
    train = (rng.random((200, 2048)) < 0.02).astype(np.float32)
    test = (rng.random((50, 2048)) < 0.02).astype(np.float32)
    test[7] = train[42]                      # an exact duplicate
    res = S.knn_distance(test, train, ks=(1, 5))
    assert res["max_sim"][7] == pytest.approx(1.0)
    assert res["k1"][7] == pytest.approx(0.0)
    assert float(np.delete(res["max_sim"], 7).max()) < 0.9


def test_a_single_flipped_byte_is_detected(tmp_path):
    f = min(SPLITS.glob("*.json.gz"), key=lambda p: p.stat().st_size)
    data = bytearray(f.read_bytes())
    before = hashing.sha256_file(f)
    copy = tmp_path / f.name
    copy.write_bytes(bytes(data))
    assert hashing.sha256_file(copy) == before
    data[len(data) // 2] ^= 0x01
    copy.write_bytes(bytes(data))
    assert hashing.sha256_file(copy) != before
