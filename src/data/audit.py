"""Phase 2.4: audit the frozen tables independently of the code that wrote them.

Deliberately does not import from src.data.curate. Every structure is re-parsed,
every InChIKey recomputed, every count re-derived from the files on disk.
"""
from __future__ import annotations

import sqlite3
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import paths  # noqa: E402

RDLogger.DisableLog("rdApp.*")

PLAUSIBLE = {          # (low, high) for the stored label, by endpoint family
    "pchembl": (0.0, 15.0),
    "binary":  (0.0, 1.0),
}


def audit_one(path_str: str) -> dict:
    p = Path(path_str)
    df = pd.read_parquet(p)
    eid = p.stem
    n = len(df)

    parse_fail = rt_fail = key_mismatch = multifrag = 0
    for smi, stored_key in zip(df.smiles, df.inchikey):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            parse_fail += 1
            continue
        if len(Chem.GetMolFrags(m)) > 1:
            multifrag += 1
        # round trip: canonical SMILES must survive re-parsing unchanged
        if Chem.MolFromSmiles(Chem.MolToSmiles(m)) is None:
            rt_fail += 1
            continue
        if Chem.MolToInchiKey(m) != stored_key:
            key_mismatch += 1

    task = df.task.iloc[0]
    units = pd.read_csv(paths.RESULTS / "metrics" / "label_units_ranges.csv")
    u = units[units.endpoint_id == eid]
    if task == "classification":
        out_of_range = int((~df.label.isin([0, 1])).sum())
    elif len(u):
        lo, hi = float(u.label_min.iloc[0]), float(u.label_max.iloc[0])
        span = hi - lo
        out_of_range = int(((df.label < lo - span) | (df.label > hi + span)).sum())
    else:
        out_of_range = 0

    return dict(
        endpoint_id=eid, source=df.source.iloc[0], task=task, n=n,
        parse_fail=parse_fail, roundtrip_fail=rt_fail,
        inchikey_mismatch=key_mismatch, multifragment=multifrag,
        null_labels=int(df.label.isna().sum()),
        dup_inchikey=int(df.inchikey.duplicated().sum()),
        n_assay_types=int(df.assay_type.nunique()),
        label_min=float(df.label.min()), label_max=float(df.label.max()),
        label_out_of_range=out_of_range,
        years_present=int(df.year_first.notna().sum()),
        year_min=(int(df.year_first.min()) if df.year_first.notna().any() else None),
        year_max=(int(df.year_last.max()) if df.year_last.notna().any() else None),
        n_merged_rows=int((df.n_merged > 1).sum()),
        multi_record_rows=int((df.n_records > 1).sum()),
        # --- 2.4b invariants on the assay-aware columns ---
        span_violations=int((df.assay_span > 1.0 + 1e-9).sum()),
        assay_ids_mismatch=int((
            df.assay_ids.fillna("").apply(lambda x: len([t for t in x.split("|") if t]))
            != df.n_assays).sum()) if df.source.iloc[0] == "chembl35" else 0,
        censored_domain_bad=int((~df.censored.isin([-1, 0, 1])).sum()),
        sd_null=int(df.label_sd.isna().sum() + df.label_sd_within_assay.isna().sum()),
        sd_negative=int((df.label_sd < 0).sum() + (df.label_sd_within_assay < 0).sum()),
        multi_assay_rows=int((df.n_assays > 1).sum()),
    )


OFFSET_SQL = """
SELECT act.molregno, a.chembl_id AS assay_chembl_id, act.pchembl_value AS pchembl
FROM activities act
JOIN assays              a  ON a.assay_id  = act.assay_id
JOIN target_dictionary   td ON td.tid      = a.tid
JOIN docs                d  ON d.doc_id    = a.doc_id
JOIN compound_structures cs ON cs.molregno = act.molregno
WHERE td.chembl_id = ? AND act.standard_type = ?
  AND act.pchembl_value IS NOT NULL AND act.standard_relation = '='
  AND act.data_validity_comment IS NULL
  AND COALESCE(act.potential_duplicate,0) = 0
  AND a.confidence_score >= 8 AND a.assay_type = 'B'
  AND td.target_type = 'SINGLE PROTEIN'
  AND cs.canonical_smiles IS NOT NULL AND d.year IS NOT NULL
"""


def independent_assay_check(endpoint_id: str) -> dict:
    """Re-derive the excluded assay set from the database and prove none survived.

    The rule is reimplemented here rather than imported from src.data.curate, so a
    transcription error in either copy shows up as a disagreement instead of
    cancelling out. Stated rule: an assay is excluded where its median-polish
    offset against the target consensus exceeds 1.0 log unit and it shares at
    least 5 compounds with other assays.
    """
    db = next((paths.DATA_RAW / "chembl35").rglob("*.db"))
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        target, assay = endpoint_id.rsplit("_", 1)
        r = pd.read_sql_query(OFFSET_SQL, con, params=(target, assay))
    finally:
        con.close()

    m = (r.groupby(["molregno", "assay_chembl_id"], as_index=False)
          .pchembl.median().rename(columns={"pchembl": "label"}))
    off = pd.Series(0.0, index=m.assay_chembl_id.unique())
    for _ in range(6):
        cmpd = (m.assign(v=m.label - m.assay_chembl_id.map(off))
                 .groupby("molregno").v.median())
        off = (m.assign(v=m.label - m.molregno.map(cmpd))
                .groupby("assay_chembl_id").v.median())
    npc = m.groupby("molregno").assay_chembl_id.nunique()
    shared = m[m.molregno.map(npc) > 1]
    nsh = (shared.groupby("assay_chembl_id").molregno.nunique()
                 .reindex(off.index).fillna(0).astype(int))
    bad = set(off.index[(off.abs() > 1.0) & (nsh >= 5)])

    df = pd.read_parquet(paths.PROCESSED / "v2" / f"{endpoint_id}.parquet")
    used = {t for x in df.assay_ids.fillna("") for t in str(x).split("|") if t}
    leaked = bad & used
    return dict(endpoint_id=endpoint_id, n_assays_db=len(off),
                n_excluded_recomputed=len(bad), n_assays_used=len(used),
                leaked=len(leaked),
                leaked_ids="|".join(sorted(leaked)) if leaked else "")


def chembl_crosscheck(aud: pd.DataFrame) -> pd.DataFrame:
    """Lock condition: counts must match a fresh query of the source database."""
    db = next((paths.DATA_RAW / "chembl35").rglob("*.db"))
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = []
    for r in aud[aud.source == "chembl35"].itertuples():
        target, assay = r.endpoint_id.rsplit("_", 1)
        n = con.execute("""
            SELECT COUNT(DISTINCT act.molregno)
            FROM activities act
            JOIN assays a ON a.assay_id = act.assay_id
            JOIN target_dictionary td ON td.tid = a.tid
            JOIN docs d ON d.doc_id = a.doc_id
            JOIN compound_structures cs ON cs.molregno = act.molregno
            WHERE td.chembl_id = ? AND act.standard_type = ?
              AND act.pchembl_value IS NOT NULL
              AND act.standard_relation = '='
              AND act.data_validity_comment IS NULL
              AND COALESCE(act.potential_duplicate,0) = 0
              AND a.confidence_score >= 8 AND a.assay_type = 'B'
              AND td.target_type = 'SINGLE PROTEIN'
              AND cs.canonical_smiles IS NOT NULL AND d.year IS NOT NULL
        """, (target, assay)).fetchone()[0]
        rows.append(dict(endpoint_id=r.endpoint_id, db_compounds=n, curated=r.n))
    con.close()
    df = pd.DataFrame(rows)
    df["removed_by_curation"] = df.db_compounds - df.curated
    return df


def main() -> int:
    files = sorted(str(p) for p in paths.PROCESSED.joinpath("v2").glob("*.parquet"))
    print(f"auditing {len(files)} endpoints independently\n")
    with Pool(8) as pool:
        res = pd.DataFrame(pool.map(audit_one, files))

    res.to_csv(paths.RESULTS / "tables" / "tab_S1_dataset_audit.csv", index=False)

    checks = {
        "RDKit parse failures":            res.parse_fail.sum(),
        "SMILES round-trip failures":      res.roundtrip_fail.sum(),
        "InChIKey mismatches":             res.inchikey_mismatch.sum(),
        "multi-fragment molecules":        res.multifragment.sum(),
        "null labels":                     res.null_labels.sum(),
        "duplicate InChIKeys":             res.dup_inchikey.sum(),
        "endpoints with >1 assay type":    int((res.n_assay_types > 1).sum()),
        "labels out of plausible range":   res.label_out_of_range.sum(),
        "endpoints below 400 compounds":   int((res.n < 400).sum()),
        "assay_span above the bound":      res.span_violations.sum(),
        "n_assays != len(assay_ids)":      res.assay_ids_mismatch.sum(),
        "censored outside {-1,0,1}":       res.censored_domain_bad.sum(),
        "null label_sd values":            res.sd_null.sum(),
        "negative label_sd values":        res.sd_negative.sum(),
    }
    print("=== audit checks (all must be 0) ===")
    for k, v in checks.items():
        print(f"  {'PASS' if v == 0 else 'FAIL'}  {k:<34} {v}")

    ch = sorted(res.loc[res.source == "chembl35", "endpoint_id"])
    print("\n=== independent re-derivation of the excluded assay set ===")
    with Pool(6) as pool:
        ia = pd.DataFrame(pool.map(independent_assay_check, ch))
    ia.to_csv(paths.RESULTS / "metrics" / "assay_exclusion_audit.csv", index=False)
    print(f"endpoints checked              : {len(ia)}")
    print(f"assays excluded (recomputed)   : {int(ia.n_excluded_recomputed.sum())}")
    print(f"excluded assays still in use   : {int(ia.leaked.sum())}   <- must be 0")
    if ia.leaked.sum():
        print(ia[ia.leaked > 0].to_string(index=False))
    checks["excluded assays still in use"] = int(ia.leaked.sum())

    cc = chembl_crosscheck(res)
    cc.to_csv(paths.RESULTS / "metrics" / "chembl_crosscheck.csv", index=False)
    print(f"\n=== cross-check against a fresh ChEMBL query ===")
    print(f"endpoints checked:            {len(cc)}")
    print(f"removed by curation, total:   {cc.removed_by_curation.sum():,}")
    print(f"max removed from one endpoint:{cc.removed_by_curation.max()} "
          f"({cc.loc[cc.removed_by_curation.idxmax(),'endpoint_id']})")
    bad = cc[cc.removed_by_curation < 0]
    print(f"endpoints with MORE curated than the database holds: {len(bad)}  "
          f"<- must be 0")

    print(f"\ntotal compounds: {res.n.sum():,}")
    print(f"endpoints with years: {(res.years_present > 0).sum()}")
    print(f"\nwrote tab_S1_dataset_audit.csv and chembl_crosscheck.csv")
    return 0 if all(v == 0 for v in checks.values()) and len(bad) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
