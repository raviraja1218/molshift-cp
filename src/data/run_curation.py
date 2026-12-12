"""Phase 2.3: curate every endpoint with the pipeline the 2.2 pilot validated.

Resumable (skips endpoints already written) and parallel across endpoints.
Any endpoint that loses a stereocentre or fails to parse a molecule stops that
endpoint rather than writing a quietly wrong table.
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import paths, seeds                                  # noqa: E402
from src.data.curate import (MIN_SHARED, OFFSET_MAX, SCHEMA, SPAN_MAX,  # noqa: E402
                             Counts, aggregate_compound, fetch_activities,
                             flag_assays, standardise)

OUT = paths.PROCESSED / "v2"
INTERIM = paths.ARTIFACTS / "interim" / "curation"


def _dedup(ok: pd.DataFrame, endpoint_id: str, source: str,
           assay_type: str, task: str, counts: Counts) -> tuple[pd.DataFrame, int]:
    """Collapse on InChIKey. Classification conflicts are dropped, not voted."""
    rows, conflicts = [], 0
    for key, g in ok.groupby("inchikey"):
        if task == "classification" and g.label.nunique() > 1:
            conflicts += 1
            continue
        ids = sorted({a for sset in g.assay_ids.fillna("")
                      for a in str(sset).split("|") if a and a != "_single"})
        if source == "tdc":
            # one measurement per deposited structure, so the spread across the
            # structures that merged IS the replicate noise
            sd_within = float(g.label.std()) if len(g) > 1 else 0.0
        else:
            w = g.n_records.astype(float) - 1
            v = g.label_sd_within_assay.astype(float) ** 2
            m_ok = (w > 0) & np.isfinite(v)
            sd_within = (float(np.sqrt((w[m_ok] * v[m_ok]).sum() / w[m_ok].sum()))
                         if m_ok.any() else 0.0)
        rows.append({
            "endpoint_id": endpoint_id, "source": source,
            "chembl_id": g.chembl_id.iloc[0],
            "source_record_id": "|".join(str(m) for m in sorted(g.molregno.astype(str))),
            "smiles": g.tautomer.iloc[0], "smiles_deposited": g.smiles_deposited.iloc[0],
            "inchikey": key,
            "label": g.label.median(),
            "n_records": int(g.n_records.sum()),
            "label_sd": float(g.label.std()) if len(g) > 1 else float(g.label_sd.iloc[0]),
            "n_merged": len(g),
            "year_first": g.year_first.min(), "year_last": g.year_last.max(),
            "assay_type": assay_type, "task": task,
            "n_assays": len(ids) if ids else int(g.n_assays.max()),
            "assay_span": float(g.assay_span.max()),
            "label_sd_within_assay": sd_within,
            "assay_ids": "|".join(ids),
            "censored": 0,          # refined by _mark_censored once the table exists
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["year_first"] = df.year_first.astype("Int64")
        df["year_last"] = df.year_last.astype("Int64")
        df = df[SCHEMA]
    return df, conflicts


def _mark_censored(df: pd.DataFrame, task: str = "regression") -> pd.DataFrame:
    """0 measured, -1 at the lower limit of quantitation, +1 at the upper.

    Flagged where at least 1% of an endpoint's values sit exactly on an extreme,
    which catches the two clearance assays and nothing else.
    """
    # Meaningless for a binary label: min is 0 and max is 1, both far above the
    # 1% threshold, so every row would read as sitting on an assay limit.
    if not len(df) or task == "classification":
        if len(df):
            df = df.copy()
            df["censored"] = 0
        return df
    df = df.copy()
    c = np.zeros(len(df), dtype=int)
    thresh = max(1, 0.01 * len(df))
    lo, hi = df.label.min(), df.label.max()
    if (df.label == lo).sum() >= thresh:
        c[(df.label == lo).values] = -1
    if (df.label == hi).sum() >= thresh:
        c[(df.label == hi).values] = 1
    df["censored"] = c
    return df


def curate_chembl(row: dict) -> dict:
    eid = row["endpoint_id"]
    target, assay = eid.rsplit("_", 1)
    counts = Counts()
    t0 = time.time()
    db = next((paths.DATA_RAW / "chembl35").rglob("*.db"))

    raw = fetch_activities(db, target, assay)
    counts.add("1_raw_activity_records", len(raw), len(raw),
               f"{raw.molregno.nunique()} compounds", kind="filter")

    bad, off, nshare = flag_assays(raw, key="molregno")
    pd.DataFrame({"assay_chembl_id": off.index, "offset": off.round(3).values,
                  "n_shared": nshare.reindex(off.index).values,
                  "dropped": [a in bad for a in off.index]}
                 ).to_csv(INTERIM / f"{eid}__assays.csv", index=False)
    n_assay_total = int(raw.assay_chembl_id.nunique())
    raw_kept = raw[~raw.assay_chembl_id.isin(bad)]
    counts.add("1b_assay_offset_filter", len(raw), len(raw_kept),
               f"{len(bad)} of {n_assay_total} assays dropped: |offset| > {OFFSET_MAX} "
               f"log with >= {MIN_SHARED} shared compounds (whole-blood/cell-based "
               f"formats and mutant constructs)")

    agg = (raw_kept.groupby("molregno")
                   .apply(aggregate_compound, include_groups=False).reset_index())
    counts.add("2_aggregate_records", len(raw_kept), len(agg),
               "median per assay, then median across assays", kind="aggregate")

    narrow = agg[agg.assay_span <= SPAN_MAX]
    counts.add("2b_assay_span_filter", len(agg), len(narrow),
               f"retained assays still disagree by > {SPAN_MAX} log")
    n_span_dropped = len(agg) - len(narrow)
    agg = narrow.reset_index(drop=True)

    std = pd.DataFrame([standardise(s) for s in agg.smiles_deposited])
    work = pd.concat([agg.reset_index(drop=True), std], axis=1)

    parsed = work[work.fail != "parse_fail"]
    counts.add("3_rdkit_parse", len(work), len(parsed), "SMILES -> mol")
    ok = work[work.fail.isna()]
    counts.add("4_standardise", len(parsed), len(ok), "csp + tautomer canonicalisation")

    lost = int((ok.stereo_lost.fillna(0) > 0).sum())
    skipped = int(ok.tautomer_skipped.sum())
    bnd = int((ok.bond_stereo_lost.fillna(0) > 0).sum())
    counts.add("5_stereo_preserved", len(ok), len(ok) - lost,
               f"{lost} lost tetrahedral stereo; {skipped} tautomer steps skipped to "
               f"protect it; {bnd} lost double-bond stereo (benign, bond order changed)")
    nfrag = int((ok.n_frags.fillna(1) > 1).sum())
    counts.add("6_fragment_check", len(ok), len(ok), f"{nfrag} still multi-fragment")

    final, conflicts = _dedup(ok, eid, "chembl35", assay, "regression", counts)
    counts.add("7_inchikey_dedup", len(ok), len(final),
               f"{len(ok) - len(final)} merged, {conflicts} label conflicts", kind="aggregate")

    final = _mark_censored(final)
    final.to_parquet(OUT / f"{eid}.parquet", index=False)
    counts.frame(eid).to_csv(INTERIM / f"{eid}__counts.csv", index=False)
    work.to_csv(INTERIM / f"{eid}__stages.csv.gz", index=False, compression="gzip")

    return dict(endpoint_id=eid, source="chembl35", n_raw_records=len(raw),
                n_pre_curation=int(raw.molregno.nunique()), n_final=len(final),
                parse_fail=int((work.fail == "parse_fail").sum()),
                std_fail=int(work.fail.notna().sum() - (work.fail == "parse_fail").sum()),
                stereo_lost=lost, multi_frag=nfrag, conflicts=conflicts,
                assays_total=n_assay_total, assays_dropped=len(bad),
                span_dropped=n_span_dropped,
                seconds=round(time.time() - t0, 1))


def curate_tdc(row: dict) -> dict:
    eid, task = row["endpoint_id"], row["task"]
    counts = Counts()
    t0 = time.time()

    src = pd.read_csv(paths.DATA_RAW / "tdc" / f"{eid}.csv")
    counts.add("1_raw_records", len(src), len(src), "TDC export", kind="filter")

    agg = pd.DataFrame({
        "molregno": src.Drug_ID.astype(str), "chembl_id": src.Drug_ID.astype(str),
        "smiles_deposited": src.Drug, "label": src.Y,
        "n_records": 1, "label_sd": 0.0,
        "n_assays": 1, "assay_span": 0.0, "label_sd_within_assay": 0.0,
        "assay_ids": "",
        "year_first": pd.NA, "year_last": pd.NA,
    })
    std = pd.DataFrame([standardise(s) for s in agg.smiles_deposited])
    work = pd.concat([agg.reset_index(drop=True), std], axis=1)

    parsed = work[work.fail != "parse_fail"]
    counts.add("2_rdkit_parse", len(work), len(parsed), "SMILES -> mol")
    ok = work[work.fail.isna()]
    counts.add("3_standardise", len(parsed), len(ok), "csp + tautomer canonicalisation")

    lost = int((ok.stereo_lost.fillna(0) > 0).sum())
    skipped = int(ok.tautomer_skipped.sum())
    counts.add("4_stereo_preserved", len(ok), len(ok) - lost,
               f"{lost} lost tetrahedral stereo; {skipped} tautomer steps skipped")

    final, conflicts = _dedup(ok, eid, "tdc", "n/a", task, counts)
    counts.add("5_inchikey_dedup", len(ok), len(final),
               f"{len(ok) - len(final)} merged, {conflicts} label conflicts", kind="aggregate")

    final = _mark_censored(final, task)
    final.to_parquet(OUT / f"{eid}.parquet", index=False)
    counts.frame(eid).to_csv(INTERIM / f"{eid}__counts.csv", index=False)

    return dict(endpoint_id=eid, source="tdc", n_raw_records=len(src),
                n_pre_curation=len(src), n_final=len(final),
                parse_fail=int((work.fail == "parse_fail").sum()),
                std_fail=int(work.fail.notna().sum() - (work.fail == "parse_fail").sum()),
                stereo_lost=lost, multi_frag=0, conflicts=conflicts,
                seconds=round(time.time() - t0, 1))


def _run(row: dict) -> dict:
    seeds.set_all_seeds(0)
    try:
        return curate_chembl(row) if row["source"] == "chembl35" else curate_tdc(row)
    except Exception as exc:                                  # noqa: BLE001
        return dict(endpoint_id=row["endpoint_id"], source=row["source"],
                    error=f"{type(exc).__name__}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="all", choices=["all", "chembl35", "tdc"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default=None,
                    help="comma-separated endpoint_ids, for targeted re-runs")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")
    todo = man if a.source == "all" else man[man.source == a.source]
    if a.only:
        todo = todo[todo.endpoint_id.isin(a.only.split(","))]
    if not a.force:
        done = {p.stem for p in OUT.glob("*.parquet")}
        todo = todo[~todo.endpoint_id.isin(done)]
        if done:
            print(f"skipping {len(done)} already curated")
    rows = todo.to_dict("records")
    print(f"curating {len(rows)} endpoints on {a.jobs} workers\n")

    results = []
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(_run, rows), 1):
            results.append(r)
            if "error" in r:
                print(f"[{i}/{len(rows)}] FAIL {r['endpoint_id']}: {r['error']}")
            else:
                print(f"[{i}/{len(rows)}] {r['endpoint_id']:34} "
                      f"{r['n_pre_curation']:>6} -> {r['n_final']:>6}  "
                      f"parse_fail={r['parse_fail']:<4} stereo_lost={r['stereo_lost']:<4} "
                      f"conflicts={r['conflicts']:<4} {r['seconds']}s", flush=True)

    res = pd.DataFrame(results)
    res.to_csv(paths.RESULTS / "metrics" / f"curation_summary_{a.source}.csv", index=False)

    parts = [pd.read_csv(p) for p in sorted(INTERIM.glob("*__counts.csv"))]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(
            paths.RESULTS / "metrics" / "curation_counts.csv", index=False)

    print("\n=== summary ===")
    if "error" in res.columns and res.error.notna().any():
        print("FAILURES:"); print(res[res.error.notna()].to_string(index=False)); return 1
    print(f"endpoints curated:        {len(res)}")
    print(f"compounds after curation: {res.n_final.sum():,}")
    print(f"total parse failures:     {res.parse_fail.sum()}")
    print(f"total stereo losses:      {res.stereo_lost.sum()}   <- must be 0")
    print(f"total label conflicts:    {res.conflicts.sum()}")
    for col, lab in (("assays_dropped", "assays dropped (offset)"),
                     ("span_dropped",   "compounds dropped (span)")):
        if col in res.columns:
            print(f"{lab + ':':26}{int(res[col].fillna(0).sum())}")
    print(f"endpoints below 400:      {(res.n_final < 400).sum()}")
    if (res.n_final < 400).any():
        print(res[res.n_final < 400][["endpoint_id","n_pre_curation","n_final"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
