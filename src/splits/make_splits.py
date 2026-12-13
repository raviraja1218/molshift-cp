"""Phase 3.2: the five split regimes, as explicit row-index lists.

Constitution groups are atomic. Rows sharing an InChIKey first block differ only
in stereochemistry, carry an identical achiral fingerprint, and are therefore at
Tanimoto 1.0 to one another - so a split that separates them leaks perfectly
similar molecules across its own boundary. See reports/phase3_decisions.md D1.

Every regime partitions GROUPS, never rows. For scaffold, Butina and UMAP this
is automatic (a constitution determines its scaffold, and identical fingerprints
cluster together), but random and temporal need it imposed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import hashing, paths  # noqa: E402
from src.splits import similarity as S  # noqa: E402

RDLogger.DisableLog("rdApp.*")
V2 = paths.PROCESSED / "v2"
FEAT = paths.ARTIFACTS / "features"
OUT = paths.RESULTS / "splits"

SEED = 0
RATIOS = dict(train=0.60, cal=0.20, test=0.20)
CAL_FLOOR = 100          # Phase 3 lock condition 5
BUTINA_SIM = 0.40        # SIMILARITY threshold -> distance cutoff 0.60
UMAP_K = 20
# compatibility_layout is pinned explicitly: umap-learn warns that its default
# will change in a future release and produce different embeddings. The split
# indices are frozen but the embedding is saved beside them, so an unpinned
# default would make this regime irreproducible on a newer umap.
UMAP_PARAMS = dict(n_neighbors=15, min_dist=0.1, n_components=2,
                   metric="jaccard", random_state=SEED,
                   compatibility_layout=True)
REGIMES = ("random", "scaffold", "butina", "umap", "temporal")


MIN_HEAVY_ATOMS = 2      # see reports/phase3_decisions.md D5


def _eligible(eid: str, n_rows: int) -> np.ndarray:
    """Boolean mask of rows admissible to a split.

    A single heavy atom sets one fingerprint bit, so its Tanimoto to every other
    structure is near zero whatever its chemistry - it would sit in the top shift
    decile for representational reasons and makes the UMAP layout diverge. Heavy
    atom counts come from the cached descriptor block rather than a re-parse.
    """
    d = pd.read_parquet(FEAT / f"{eid}__desc2d.parquet", columns=["HeavyAtomCount"])
    assert len(d) == n_rows, f"{eid}: descriptor rows {len(d)} vs parquet {n_rows}"
    return (d.HeavyAtomCount.to_numpy() >= MIN_HEAVY_ATOMS)


def _groups(df: pd.DataFrame):
    """Constitution group id per row, plus the representative row of each group."""
    skel = df.inchikey.str.split("-").str[0]
    codes, uniques = pd.factorize(skel, sort=True)
    G = len(uniques)
    rows_by_group = [np.where(codes == g)[0] for g in range(G)]
    rep = np.array([r[0] for r in rows_by_group])
    size = np.array([len(r) for r in rows_by_group])
    return codes, rows_by_group, rep, size


def _fill(order: list[np.ndarray], unit_rows: np.ndarray,
          n_rows: int) -> tuple[np.ndarray, dict]:
    """Cut the ordered unit sequence into train | calibration | test.

    Cut points are chosen from the cumulative row count rather than by greedy
    sequential filling. Greedy filling can leave a partition empty: with only 20
    UMAP clusters, one oversized cluster absorbs the calibration target whole and
    test receives nothing. Clamping the two cut indices guarantees all three
    partitions hold at least one unit whenever three units exist.
    """
    want_train = int(round(RATIOS["train"] * n_rows))
    want_cal = max(CAL_FLOOR, int(round(RATIOS["cal"] * n_rows)))
    sizes = np.array([int(unit_rows[u].sum()) for u in order])
    cum = np.cumsum(sizes)
    n_units = len(order)
    if n_units < 3:
        raise ValueError(f"only {n_units} units; cannot form three partitions")

    # Choose each cut where the cumulative count comes CLOSEST to the target,
    # not at the first unit that exceeds it. Year units are coarse and unevenly
    # populated - one busy publication year can hold 2,000 compounds - so
    # first-exceed overshoots train to 80% and leaves test empty.
    cand_i = np.arange(1, n_units - 1)
    i = int(cand_i[np.argmin(np.abs(cum[cand_i - 1] - want_train))])
    cand_j = np.arange(i + 1, n_units)
    j = int(cand_j[np.argmin(np.abs(cum[cand_j - 1] - (want_train + want_cal)))])
    i = max(1, min(i, n_units - 2))
    j = max(i + 1, min(j, n_units - 1))

    assign = np.full(len(unit_rows), "", dtype=object)
    for u in order[:i]:
        assign[u] = "train"
    for u in order[i:j]:
        assign[u] = "cal"
    for u in order[j:]:
        assign[u] = "test"
    return assign, dict(want_train=want_train, want_cal=want_cal,
                        cut_train_cal=i, cut_cal_test=j, n_units_total=n_units)


def _units_by_label(labels: np.ndarray, size: np.ndarray) -> list[np.ndarray]:
    """Group ids bucketed by cluster label, largest bucket first."""
    buckets = {}
    for g, lab in enumerate(labels):
        buckets.setdefault(lab, []).append(g)
    units = [np.array(v) for v in buckets.values()]
    units.sort(key=lambda u: (-int(size[u].sum()), int(u[0])))
    return units


def regime_random(ctx) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(SEED)
    order = [np.array([g]) for g in rng.permutation(ctx["G"])]
    assign, meta = _fill(order, ctx["size"], ctx["n_rows"])
    return assign, dict(**meta, n_units=len(order))


def regime_scaffold(ctx) -> tuple[np.ndarray, dict]:
    smis = ctx["df"].smiles.values[ctx["rep"]]
    scaffs = []
    for s in smis:
        try:
            scaffs.append(MurckoScaffold.MurckoScaffoldSmiles(
                mol=Chem.MolFromSmiles(s), includeChirality=False))
        except Exception:                                   # noqa: BLE001
            scaffs.append("")
    scaffs = np.array(scaffs, dtype=object)
    units = _units_by_label(scaffs, ctx["size"])
    assign, meta = _fill(units, ctx["size"], ctx["n_rows"])
    n_empty = int((scaffs == "").sum())
    return assign, dict(**meta, n_units=len(units),
                        n_distinct_scaffolds=len(set(scaffs)),
                        n_acyclic_no_scaffold=n_empty,
                        n_singleton_scaffolds=int(sum(1 for u in units if len(u) == 1)))


def regime_butina(ctx) -> tuple[np.ndarray, dict]:
    labels = S.butina(ctx["bits"], BUTINA_SIM)
    units = _units_by_label(labels, ctx["size"])
    assign, meta = _fill(units, ctx["size"], ctx["n_rows"])
    sizes = np.bincount(labels)
    return assign, dict(**meta, n_units=len(units),
                        similarity_threshold=BUTINA_SIM,
                        distance_cutoff=round(1 - BUTINA_SIM, 4),
                        threshold_meaning="similarity; a pair joins when Tanimoto >= 0.40",
                        n_clusters=int(len(sizes)),
                        largest_cluster=int(sizes.max()),
                        n_singleton_clusters=int((sizes == 1).sum()))


def regime_umap(ctx) -> tuple[np.ndarray, dict]:
    import umap
    from sklearn.cluster import KMeans
    emb = umap.UMAP(**UMAP_PARAMS).fit_transform(ctx["bits"].astype(bool))
    np.save(FEAT / f"{ctx['eid']}__umap.npy", emb.astype(np.float32))
    k = min(UMAP_K, max(2, ctx["G"] // 10))
    labels = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(emb)
    units = _units_by_label(labels, ctx["size"])
    assign, meta = _fill(units, ctx["size"], ctx["n_rows"])
    sizes = np.bincount(labels)
    return assign, dict(**meta, n_units=len(units), umap_params=UMAP_PARAMS,
                        n_clusters=int(k), largest_cluster=int(sizes.max()),
                        embedding="artifacts/features/{}__umap.npy".format(ctx["eid"]))


def regime_temporal(ctx) -> tuple[np.ndarray, dict] | None:
    """Earliest-year-first ordering, excluding groups that straddle years.

    D1 keeps constitution groups atomic; a temporal split requires that nothing
    measured after the cutoff reaches training. Those are incompatible for a
    group whose stereoisomers were first disclosed in different years - one
    enantiomer in 2015, its partner in 2021 - because assigning the group by its
    earliest year puts a 2021 measurement in training, and assigning by its
    latest puts a 2015 one in test.

    Such groups are therefore dropped from THIS regime only (710 groups, 1,681
    rows, 1.15% of ChEMBL rows; widest span 28 years). They participate in the
    other four regimes unchanged. Lock condition 3 then holds at row level as
    written, with no amendment.
    """
    df = ctx["df"]
    if "year_first" not in df.columns or df.year_first.isna().all():
        return None
    yr_min = np.array([int(df.year_first.values[r].min()) for r in ctx["rows_by_group"]])
    yr_max = np.array([int(df.year_first.values[r].max()) for r in ctx["rows_by_group"]])
    single = yr_min == yr_max
    excluded = np.where(~single)[0]

    years = sorted(set(yr_min[single].tolist()))
    units = [np.where(single & (yr_min == y))[0] for y in years]
    units = [u for u in units if len(u)]
    n_rows_regime = int(ctx["size"][single].sum())
    # groups not in any unit keep "" and so enter no partition
    assign, meta = _fill(units, ctx["size"], n_rows_regime)

    bounds = {}
    for part in ("train", "cal", "test"):
        ys = yr_min[assign == part]
        bounds[part] = [int(ys.min()), int(ys.max())] if len(ys) else None
    excluded_rows = (np.concatenate([ctx["rows_by_group"][g] for g in excluded])
                     if len(excluded) else np.array([], dtype=int))
    return assign, dict(**meta, n_units=len(units), year_range=bounds,
                        n_years=len(years),
                        n_groups_excluded_multiyear=int(len(excluded)),
                        n_rows_excluded_multiyear=int(len(excluded_rows)),
                        _excluded_rows=excluded_rows)


BUILDERS = dict(random=regime_random, scaffold=regime_scaffold,
                butina=regime_butina, umap=regime_umap, temporal=regime_temporal)


def build_one(eid: str, regimes=REGIMES) -> list[dict]:
    """Wrapper so one endpoint's failure does not discard a whole worker batch."""
    try:
        return _build_one(eid, regimes)
    except Exception as exc:                                     # noqa: BLE001
        return [dict(endpoint_id=eid, split=",".join(regimes),
                     error=f"{type(exc).__name__}: {exc}")]


def _build_one(eid: str, regimes=REGIMES) -> list[dict]:
    src = V2 / f"{eid}.parquet"
    full = pd.read_parquet(src)
    keep = _eligible(eid, len(full))
    ineligible = np.where(~keep)[0]
    row_map = np.where(keep)[0]                  # local position -> parquet row index
    df = full.loc[keep].reset_index(drop=True)

    codes, rows_by_group, rep, size = _groups(df)
    bits = S.unpack(np.load(FEAT / f"{eid}__ecfp4.npy"))[row_map][rep]
    ctx = dict(eid=eid, df=df, codes=codes, rows_by_group=rows_by_group,
               rep=rep, size=size, G=len(size), n_rows=len(df), bits=bits)

    out = []
    for name in regimes:
        t0 = time.time()
        built = BUILDERS[name](ctx)
        if built is None:
            out.append(dict(endpoint_id=eid, split=name, skipped="no document years"))
            continue
        assign, meta = built
        idx = {p: row_map[np.concatenate(
                   [rows_by_group[g] for g in np.where(assign == p)[0]])]
               if (assign == p).any() else np.array([], dtype=int)
               for p in ("train", "cal", "test")}
        reg_excluded = meta.pop("_excluded_rows", np.array([], dtype=int))
        payload = dict(
            endpoint_id=eid, split=name, seed=SEED,
            regime_excluded_indices=[int(x) for x in row_map[reg_excluded]]
            if len(reg_excluded) else [],
            source_parquet=str(src.relative_to(paths.ROOT)),
            source_sha256=hashing.sha256_file(src),
            n_rows_total=int(len(full)), n_rows=len(df),
            n_ineligible=int(len(ineligible)),
            ineligible_rule=f"fewer than {MIN_HEAVY_ATOMS} heavy atoms (phase3_decisions.md D5)",
            ineligible_indices=[int(x) for x in ineligible],
            n_constitution_groups=int(len(size)),
            atomic_unit="InChIKey first block (constitution); see phase3_decisions.md D1",
            targets=dict(RATIOS), cal_floor=CAL_FLOOR,
            achieved={p: int(len(v)) for p, v in idx.items()},
            regime=meta,
            indices={p: sorted(int(x) for x in v) for p, v in idx.items()})
        OUT.mkdir(parents=True, exist_ok=True)
        with gzip.open(OUT / f"{eid}__{name}__indices.json.gz", "wt") as fh:
            json.dump(payload, fh)
        out.append(dict(endpoint_id=eid, split=name,
                        n_rows_total=int(len(full)), n_rows=len(df),
                        n_ineligible=int(len(ineligible)),
                        n_regime_excluded=int(len(reg_excluded)),
                        n_groups=int(len(size)), n_units=meta["n_units"],
                        **{f"n_{p}": int(len(v)) for p, v in idx.items()},
                        seconds=round(time.time() - t0, 1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    man = pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")
    todo = man if not a.only else man[man.endpoint_id.isin(a.only.split(","))]
    regimes = tuple(a.regimes.split(","))

    ids = list(todo.endpoint_id)
    print(f"building {len(ids)} endpoints x {len(regimes)} regimes "
          f"on {a.jobs} worker(s)\n")

    def show(res):
        if "error" in res:
            print(f"  {res['endpoint_id']:30} {res['split']:9} FAILED: {res['error']}",
                  flush=True)
        elif "skipped" in res:
            print(f"  {res['endpoint_id']:30} {res['split']:9} SKIPPED: {res['skipped']}",
                  flush=True)
        else:
            print(f"  {res['endpoint_id']:30} {res['split']:9} "
                  f"units={res['n_units']:<6} "
                  f"train={res['n_train']:<6} cal={res['n_cal']:<5} "
                  f"test={res['n_test']:<6} {res['seconds']}s", flush=True)

    rows = []
    work = partial(build_one, regimes=regimes)
    if a.jobs > 1:
        with Pool(a.jobs) as pool:
            for batch in pool.imap_unordered(work, ids):
                for res in batch:
                    rows.append(res); show(res)
    else:
        for eid in ids:
            for res in work(eid):
                rows.append(res); show(res)

    # merge rather than overwrite: regimes are run in separate passes
    path = paths.RESULTS / "metrics" / "split_sizes.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new]).drop_duplicates(
            ["endpoint_id", "split"], keep="last")
    new.sort_values(["endpoint_id", "split"]).to_csv(path, index=False)
    print(f"\nsplit_sizes.csv now holds {len(new)} endpoint-split rows")
    n_err = int(new.get("error", pd.Series(dtype=object)).notna().sum()) if "error" in new.columns else 0
    if n_err:
        print(f"FAILURES: {n_err}")
        print(new[new.error.notna()][["endpoint_id", "split", "error"]].to_string(index=False))
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
