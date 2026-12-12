"""Phase 2.4b: label-noise floor per endpoint, computed on the released v2 tables.

Three earlier attempts at this number were wrong, and the reasons are worth
recording because they all look reasonable:

1. Median of per-compound SDs (the 2.1 survey, 0.366 log units). A median does
   not estimate a variance component. The per-compound SD distribution is
   heavily right-skewed - most compounds agree closely, a minority disagree
   enormously - and the minority is what sets irreducible error. The survey also
   excluded zero-spread compounds, which discards the low-noise tail and biases
   the result upward at the same time.
2. Computed from the stored pchembl_value. That column is rounded to two
   decimals, so a genuine 0.003 log difference (460.00 nM vs 457.09 nM, which is
   exactly 10^(9-6.34) - the same measurement back-converted from a rounded log)
   stores as exact agreement. On CHEMBL253_Ki that made 62% of replicate groups
   appear identical and dragged the median to zero. Full-precision
   standard_value only.
3. Keyed on n_merged rather than n_records. n_merged counts structures that
   collapsed onto one InChIKey; n_records counts activity records. Different
   populations entirely.

The estimate here is the pooled (variance-weighted) SD, reported as three
components: inter-document, which is inter-lab reproducibility and the relevant
floor for a temporal split; intra-document, which is variation between assays in
one paper; and within-assay, the cleanest replicate estimate available.
"""
from __future__ import annotations

import sqlite3
import sys
from math import sqrt
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import paths  # noqa: E402

V2 = paths.PROCESSED / "v2"
RNG = np.random.default_rng(0)
MEASURED_N, INDICATIVE_N = 30, 5

SQL = """
SELECT act.molregno, a.doc_id, a.chembl_id AS assay_chembl_id,
       act.standard_value AS val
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
  AND act.standard_units = 'nM' AND act.standard_value > 0
"""


def _pool(counts: np.ndarray, vars_: np.ndarray):
    w = counts - 1.0
    m = (w > 0) & np.isfinite(vars_)
    if not m.any():
        return None, 0
    return float(np.sqrt((w[m] * vars_[m]).sum() / w[m].sum())), int(m.sum())


def _pool_ci(counts, vars_, n_boot=1000):
    w = np.asarray(counts, float) - 1.0
    v = np.asarray(vars_, float)
    m = (w > 0) & np.isfinite(v)
    w, v = w[m], v[m]
    if len(w) < INDICATIVE_N:
        return None, None
    idx = RNG.integers(0, len(w), size=(n_boot, len(w)))
    boots = np.sqrt((w[idx] * v[idx]).sum(axis=1) / w[idx].sum(axis=1))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return None, None
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def _quality(n: int) -> str:
    return "measured" if n >= MEASURED_N else "indicative" if n >= INDICATIVE_N else "none"


def chembl_components(endpoint_id: str) -> dict:
    """Variance components for one ChEMBL endpoint, over the compounds v2 kept."""
    df = pd.read_parquet(V2 / f"{endpoint_id}.parquet")
    # source_record_id lists every molregno that merged onto this InChIKey, so the
    # floor is computed over exactly the compounds the release contains.
    pairs = [(int(mr), ik)
             for ik, s in zip(df.inchikey, df.source_record_id.fillna(""))
             for mr in str(s).split("|") if mr.isdigit()]
    m2k = dict(pairs)
    used_assays = {t for x in df.assay_ids.fillna("")
                   for t in str(x).split("|") if t}

    target, assay = endpoint_id.rsplit("_", 1)
    db = next((paths.DATA_RAW / "chembl35").rglob("*.db"))
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        r = pd.read_sql_query(SQL, con, params=(target, assay))
    finally:
        con.close()

    r = r[r.molregno.isin(m2k) & r.assay_chembl_id.isin(used_assays)].copy()
    r["inchikey"] = r.molregno.map(m2k)
    r["p"] = 9.0 - np.log10(r.val.astype(float))

    g = r.groupby("inchikey").p.agg(["count", "var"])
    tot, n_tot = _pool(g["count"].values, g["var"].values)

    dm = r.groupby(["inchikey", "doc_id"]).p.median().reset_index()
    gd = dm.groupby("inchikey").p.agg(["count", "var"])
    inter, n_inter = _pool(gd["count"].values, gd["var"].values)
    lo, hi = _pool_ci(gd["count"].values, gd["var"].values)

    gw = r.groupby(["inchikey", "doc_id"]).p.agg(["count", "var"])
    intra, n_intra = _pool(gw["count"].values, gw["var"].values)

    ga = r.groupby(["inchikey", "assay_chembl_id"]).p.agg(["count", "var"])
    within, n_within = _pool(ga["count"].values, ga["var"].values)

    per = g.loc[g["count"] > 1, "var"].pow(0.5)
    rep = r.groupby("inchikey").p.agg(["count", "nunique"])
    rep = rep[rep["count"] > 1]
    q1, q3 = df.label.quantile([0.25, 0.75])

    return dict(endpoint_id=endpoint_id, n_compounds=len(df), n_records=len(r),
                pooled_total=tot, n_tot=n_tot,
                pooled_inter_doc=inter, n_inter=n_inter,
                inter_ci_lo=lo, inter_ci_hi=hi,
                pooled_intra_doc=intra, n_intra=n_intra,
                pooled_within_assay=within, n_within=n_within,
                median_sd_full=float(per.median()) if len(per) else None,
                # only replicated compounds can exhibit false agreement; including
                # singletons would just report the unreplicated fraction
                pct_zero_at_2dp=(100 * float((
                    r[r.inchikey.isin(rep.index)]
                     .assign(rp=r.p.round(2))
                     .groupby("inchikey").rp.nunique() == 1).mean())
                    if len(rep) else None),
                label_iqr=float(q3 - q1))


def main() -> int:
    man = pd.read_csv(paths.RESULTS / "metrics" / "endpoint_manifest.csv")
    units = dict(zip(man.endpoint_id, man.get("units", pd.Series(dtype=str))))
    summ = pd.read_csv(paths.RESULTS / "metrics" / "curation_summary_all.csv")
    conf = dict(zip(summ.endpoint_id, summ.conflicts))

    ch_ids = sorted(man.loc[man.source == "chembl35", "endpoint_id"])
    print(f"computing variance components for {len(ch_ids)} ChEMBL endpoints")
    with Pool(6) as pool:
        comp = pd.DataFrame(pool.map(chembl_components, ch_ids))
    comp.to_csv(paths.RESULTS / "metrics" / "label_noise_components.csv", index=False)

    rows = []
    for r in man.itertuples():
        df = pd.read_parquet(V2 / f"{r.endpoint_id}.parquet")
        n_conf = int(conf.get(r.endpoint_id, 0))
        pct_cens = round(100 * float((df.censored != 0).mean()), 1)
        base = dict(endpoint_id=r.endpoint_id, source=r.source, task=r.task,
                    n_compounds=len(df), label_units=units.get(r.endpoint_id),
                    pct_censored=pct_cens, n_label_conflicts=n_conf,
                    label_iqr=None, floor_over_iqr=None,
                    noise_ci_lo=None, noise_ci_hi=None, noise_ci_method=None)

        if r.task == "classification":
            groups = int((df.n_merged > 1).sum())
            denom = groups + n_conf
            q = _quality(denom)
            lo, hi = wilson(n_conf, denom)
            base.update(
                noise_estimate=(round(100 * n_conf / denom, 2)
                                if denom and q != "none" else None),
                noise_units="% of duplicate structures disagreeing on the class",
                noise_n=denom, noise_quality=q,
                noise_method="conflict rate among structures that merged on InChIKey",
                noise_ci_lo=(round(lo, 2) if lo is not None and q != "none" else None),
                noise_ci_hi=(round(hi, 2) if hi is not None and q != "none" else None),
                noise_ci_method="Wilson score interval")

        elif r.source == "chembl35":
            c = comp[comp.endpoint_id == r.endpoint_id].iloc[0]
            q = _quality(int(c.n_inter))
            est = float(c.pooled_inter_doc) if q != "none" and c.pooled_inter_doc else None
            base.update(
                noise_estimate=(round(est, 4) if est else None),
                noise_units="log10 units (pChEMBL)",
                noise_n=int(c.n_inter), noise_quality=q,
                noise_method="pooled inter-document SD, full-precision standard_value",
                noise_ci_lo=(round(float(c.inter_ci_lo), 4)
                             if q != "none" and pd.notna(c.inter_ci_lo) else None),
                noise_ci_hi=(round(float(c.inter_ci_hi), 4)
                             if q != "none" and pd.notna(c.inter_ci_hi) else None),
                noise_ci_method="bootstrap over compound groups (1000)",
                label_iqr=round(float(c.label_iqr), 4),
                floor_over_iqr=(round(est / float(c.label_iqr), 3)
                                if est and c.label_iqr else None))

        else:   # TDC regression: one measurement per deposited structure
            rep = df[df.n_merged > 1]
            n = len(rep)
            q = _quality(n)
            est = float(rep.label_sd_within_assay.median()) if n else None
            q1, q3 = df.label.quantile([0.25, 0.75])
            iqr = float(q3 - q1)
            base.update(
                noise_estimate=(round(est, 4) if est is not None and q != "none" else None),
                noise_units=units.get(r.endpoint_id),
                noise_n=n, noise_quality=q,
                noise_method="median SD across structures merging on InChIKey",
                label_iqr=round(iqr, 4),
                floor_over_iqr=(round(est / iqr, 3)
                                if est and iqr and q != "none" else None))
        rows.append(base)

    ne = pd.DataFrame(rows)
    ne.to_csv(paths.RESULTS / "metrics" / "label_noise_estimates.csv", index=False)

    pd.set_option("display.width", 250)
    print("\n=== ChEMBL variance components ===")
    print(comp[["endpoint_id", "pooled_inter_doc", "inter_ci_lo", "inter_ci_hi",
                "pooled_intra_doc", "pooled_within_assay", "n_inter",
                "pct_zero_at_2dp"]]
          .sort_values("pooled_inter_doc", ascending=False).to_string(index=False))
    print("\n  median inter-document : "
          f"{comp.pooled_inter_doc.median():.4f}")
    print(f"  median intra-document : {comp.pooled_intra_doc.median():.4f}")
    print(f"  median within-assay   : {comp.pooled_within_assay.median():.4f}")
    print(f"  median zero at 2 dp   : {comp.pct_zero_at_2dp.median():.1f}%")

    print("\n=== floor relative to the label IQR ===")
    sn = ne[ne.floor_over_iqr.notna()].sort_values("floor_over_iqr", ascending=False)
    print(sn[["endpoint_id", "source", "noise_estimate", "label_iqr",
              "floor_over_iqr"]].head(12).to_string(index=False))
    print(f"\n  above 0.50 : {list(sn.loc[sn.floor_over_iqr > 0.50, 'endpoint_id'])}")
    print(f"  above 0.33 : {list(sn.loc[sn.floor_over_iqr > 0.33, 'endpoint_id'])}")

    print("\n=== estimate quality over all 51 endpoints ===")
    print(ne.noise_quality.value_counts().to_string())
    print("\nnot 'measured':")
    print(ne[ne.noise_quality != "measured"][
        ["endpoint_id", "task", "noise_estimate", "noise_n", "noise_quality",
         "pct_censored"]].to_string(index=False))
    print("\nwrote label_noise_components.csv and label_noise_estimates.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
