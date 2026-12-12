"""Phase 2 curation: ChEMBL activity records -> one curated table per endpoint.

Stage order is fixed and every stage is counted. The structure standardisation is
the published ChEMBL pipeline (Bento et al. 2020, J Cheminform 12:51) via
chembl_structure_pipeline, plus one addition recorded in phase2_decisions.md:
tautomer canonicalisation, which ChEMBL itself does not apply.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from chembl_structure_pipeline import standardizer
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Tautomer canonicalisation with stereochemistry preserved.
# RDKit defaults tautomerRemoveSp3Stereo to True, which strips sp3 stereocentres
# adjacent to tautomerisable groups - it collapsed D- and L-alanine to one InChIKey
# in the 2.2 self-test. Both flags are disabled so enantiomers and cis/trans pairs
# stay distinct. Built once at module level: this runs over ~150k molecules in 2.3.
_TAUT_PARAMS = rdMolStandardize.CleanupParameters()
_TAUT_PARAMS.tautomerRemoveSp3Stereo = False
_TAUT_PARAMS.tautomerRemoveBondStereo = False
_TAUT_PARAMS.maxTautomers = 256
_TAUT = rdMolStandardize.TautomerEnumerator(_TAUT_PARAMS)

# the curated table schema, fixed here and never changed after the pilot
SCHEMA = [
    "endpoint_id", "source", "chembl_id", "source_record_id",
    "smiles", "smiles_deposited", "inchikey",
    "label", "n_records", "label_sd", "n_merged",
    # added at 2.4b, assay-aware aggregation. label_sd is now the spread ACROSS
    # retained assay medians; label_sd_within_assay is the pooled spread INSIDE
    # assays. v1 conflated them and the single number was dominated by assay
    # heterogeneity (whole-blood vs biochemical, mutant vs wild-type construct)
    # rather than by measurement error.
    "n_assays", "assay_span", "label_sd_within_assay", "assay_ids",
    "year_first", "year_last", "assay_type", "task",
    # added at 2.4: 0 measured, -1 at lower limit of quantitation, +1 at upper.
    # Flagged where >=1% of an endpoint's values sit exactly on an extreme, which
    # catches the two clearance assays and nothing else.
    "censored",
]

ACTIVITY_SQL = """
SELECT act.molregno,
       md.chembl_id              AS chembl_id,
       act.pchembl_value         AS pchembl,
       act.standard_type         AS assay_type,
       act.assay_id,
       a.chembl_id              AS assay_chembl_id,
       a.doc_id,
       d.year,
       cs.canonical_smiles       AS smiles_deposited
FROM activities act
JOIN assays              a  ON a.assay_id  = act.assay_id
JOIN target_dictionary   td ON td.tid      = a.tid
JOIN docs                d  ON d.doc_id    = a.doc_id
JOIN molecule_dictionary md ON md.molregno = act.molregno
JOIN compound_structures cs ON cs.molregno = act.molregno
WHERE td.chembl_id = ?
  AND act.standard_type = ?
  AND act.pchembl_value IS NOT NULL
  AND act.standard_relation = '='
  AND act.data_validity_comment IS NULL
  AND COALESCE(act.potential_duplicate,0) = 0
  AND a.confidence_score >= 8
  AND a.assay_type = 'B'
  AND td.target_type = 'SINGLE PROTEIN'
  AND cs.canonical_smiles IS NOT NULL
  AND d.year IS NOT NULL
"""


@dataclass
class Counts:
    """Every filtering decision, counted. Feeds curation_counts.csv."""
    rows: list = field(default_factory=list)

    def add(self, stage: str, n_in: int, n_out: int, note: str = "",
            kind: str = "filter") -> None:
        """kind: filter (records dropped) | aggregate (records collapsed) | sample."""
        delta = n_in - n_out
        self.rows.append(dict(stage=stage, kind=kind, n_in=n_in, n_out=n_out,
                              removed=delta if kind == "filter" else 0,
                              collapsed=delta if kind == "aggregate" else 0,
                              note=note))

    def frame(self, endpoint_id: str) -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        df.insert(0, "endpoint_id", endpoint_id)
        return df


def fetch_activities(db, target_chembl_id: str, assay_type: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(ACTIVITY_SQL, con, params=(target_chembl_id, assay_type))
    finally:
        con.close()


def _count_stereo(mol) -> tuple[int, int]:
    """(assigned tetrahedral centres, defined double-bond stereo), counted apart.

    They are not interchangeable. Tetrahedral configuration distinguishes enantiomers,
    which have different measured potencies, so losing one merges two different
    compounds. Double-bond stereo can legitimately disappear when tautomerisation
    converts the bond to a single bond - the stereogenic element ceases to exist
    rather than being stripped.
    """
    tet = sum(1 for _, c in Chem.FindMolChiralCenters(mol, useLegacyImplementation=False)
              if c != "?")
    bnd = sum(1 for b in mol.GetBonds()
              if b.GetStereo() not in (Chem.BondStereo.STEREONONE,
                                       Chem.BondStereo.STEREOANY))
    return tet, bnd


def standardise(smiles: str) -> dict:
    """Published ChEMBL pipeline, then tautomer canonicalisation.

    Returns the SMILES after each stage so the pilot can show what changed.
    """
    out = {"parsed": None, "standardised": None, "parent": None,
           "tautomer": None, "inchikey": None, "n_frags": None,
           "n_tet_parsed": None, "n_tet_parent": None, "n_tet_final": None,
           "n_bnd_parent": None, "n_bnd_final": None,
           "stereo_lost": None, "bond_stereo_lost": None,
           "tautomer_skipped": False, "fragments_stripped": 0, "fail": None}

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        out["fail"] = "parse_fail"
        return out
    out["parsed"] = Chem.MolToSmiles(mol)
    out["n_tet_parsed"] = _count_stereo(mol)[0]

    try:
        std = standardizer.standardize_mol(mol)
        out["standardised"] = Chem.MolToSmiles(std)
    except Exception as exc:
        out["fail"] = f"standardise_fail:{type(exc).__name__}"
        return out

    try:
        parent, _ = standardizer.get_parent_mol(std)
    except Exception as exc:
        out["fail"] = f"parent_fail:{type(exc).__name__}"
        return out
    if parent is None or parent.GetNumAtoms() == 0:
        out["fail"] = "empty_parent"
        return out
    # Fragment resolution. get_parent_mol strips the salts ChEMBL recognises;
    # perchlorate, oxide, metals and several organic co-formers survive it. Keep the
    # largest fragment by heavy-atom count, unless the runner-up is at least half its
    # size - that signals an ambiguously multi-component entry such as a racemate
    # written as both enantiomers, where no fragment is "the" parent.
    frags = Chem.GetMolFrags(parent, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        frags = sorted(frags, key=lambda m: m.GetNumHeavyAtoms(), reverse=True)
        if frags[1].GetNumHeavyAtoms() >= 0.5 * frags[0].GetNumHeavyAtoms():
            out["fail"] = "ambiguous_multicomponent"
            return out
        parent = frags[0]
        out["fragments_stripped"] = len(frags) - 1
    out["parent"] = Chem.MolToSmiles(parent)
    out["n_frags"] = len(Chem.GetMolFrags(parent))
    tet_p, bnd_p = _count_stereo(parent)
    out["n_tet_parent"], out["n_bnd_parent"] = tet_p, bnd_p

    try:
        canon = _TAUT.Canonicalize(parent)
        tet_c, bnd_c = _count_stereo(canon)
        # Tautomer canonicalisation is skipped where it would destroy a tetrahedral
        # centre: that merges enantiomers, which are different compounds with
        # different labels. Counted and reported; ~0.09% of molecules.
        if tet_c < tet_p:
            canon, tet_c, bnd_c = parent, tet_p, bnd_p
            out["tautomer_skipped"] = True
        out["tautomer"] = Chem.MolToSmiles(canon)
        if Chem.MolFromSmiles(out["tautomer"]) is None:
            # charge neutralisation can produce impossible valences on organometallics
            # and aromatic carbanions; the mol object survives but its SMILES will not
            # re-parse. Caught here rather than by the audit three steps later.
            out["fail"] = "roundtrip_fail"
            return out
        out["inchikey"] = Chem.MolToInchiKey(canon)
        out["n_tet_final"], out["n_bnd_final"] = tet_c, bnd_c
        out["stereo_lost"] = tet_p - tet_c            # must always be 0 now
        out["bond_stereo_lost"] = bnd_p - bnd_c       # informational
    except Exception as exc:
        out["fail"] = f"tautomer_fail:{type(exc).__name__}"
        return out

    if not out["inchikey"]:
        out["fail"] = "inchikey_fail"
    return out


# --- assay-aware aggregation (2.4b) -----------------------------------------
# v1 took the median over every activity record for a compound. 88% of the
# high-variance within-document groups turned out to span more than one assay:
# p38alpha measured in human whole blood against the same compound measured
# biochemically (3.7 log units apart), EGFR wild-type against L858R/T790M
# recombinant constructs. Averaging those is averaging an experiment's
# independent variable. Worse for this project, assay formats came into fashion
# at different times, so the resulting label error correlates with publication
# year - the axis of the temporal split - and would confound H2.

OFFSET_MAX = 1.0   # log units; |assay offset| above this is a different measurement
MIN_SHARED = 5     # compounds an assay must share before its offset is estimable
SPAN_MAX   = 1.0   # log units; compounds whose retained assays disagree more are dropped


def assay_offsets(m: pd.DataFrame, key: str = "inchikey",
                  n_iter: int = 6) -> pd.Series:
    """Per-assay offset against the target consensus, by median polish.

    m: one row per (inchikey, assay_chembl_id) with column `label`.
    Median rather than mean at every step: the disagreements are large and
    one-sided, so a whole-blood assay reporting three logs weaker would drag any
    mean-based consensus toward itself and hide its own offset.
    """
    off = pd.Series(0.0, index=m.assay_chembl_id.unique())
    for _ in range(n_iter):
        cmpd = (m.assign(v=m.label - m.assay_chembl_id.map(off))
                 .groupby(key).v.median())
        off = (m.assign(v=m.label - m[key].map(cmpd))
                .groupby("assay_chembl_id").v.median())
    return off


def flag_assays(df: pd.DataFrame, key: str = "inchikey",
                offset_max: float = OFFSET_MAX, min_shared: int = MIN_SHARED):
    """Assays whose systematic offset marks them as measuring something else.

    Returns (bad_assay_ids, offsets, n_shared). Deliberately not keyword-based:
    classifying assay descriptions is what made bao_format unusable at 2.1. An
    offset is only actionable where the assay shares compounds with other assays,
    otherwise it is unidentifiable from a compound effect.
    """
    m = (df.groupby([key, "assay_chembl_id"], as_index=False)
           .pchembl.median().rename(columns={"pchembl": "label"}))
    off = assay_offsets(m, key=key)
    n_per_cmpd = m.groupby(key).assay_chembl_id.nunique()
    shared = m[m[key].map(n_per_cmpd) > 1]
    n_shared = (shared.groupby("assay_chembl_id")[key].nunique()
                      .reindex(off.index).fillna(0).astype(int))
    bad = set(off.index[(off.abs() > offset_max) & (n_shared >= min_shared)])
    return bad, off, n_shared


def aggregate_compound(g: pd.DataFrame) -> pd.Series:
    """Assay-aware label for one compound.

    Each assay is reduced to its own median first, then the label is the median
    across assays, so one heavily-replicated assay cannot outvote the rest.

    year_first is the earliest document year: a compound exists from its first
    disclosure, which is the right semantics for a prospective temporal split.
    """
    if "assay_chembl_id" not in g.columns:
        g = g.assign(assay_chembl_id="_single")   # TDC: one measurement per structure

    per = g.groupby("assay_chembl_id").pchembl
    med = per.median()
    w_stats = per.agg(["count", "var"])
    w = w_stats["count"] - 1
    ok = (w > 0) & np.isfinite(w_stats["var"])
    sd_within = (float(np.sqrt((w[ok] * w_stats["var"][ok]).sum() / w[ok].sum()))
                 if ok.any() else 0.0)

    has_year = "year" in g.columns and g.year.notna().any()
    return pd.Series({
        "label": med.median(),
        "n_records": len(g),
        "n_assays": int(med.size),
        "label_sd": float(med.std()) if med.size > 1 else 0.0,
        "label_sd_within_assay": sd_within,
        "assay_span": float(med.max() - med.min()) if med.size > 1 else 0.0,
        "assay_ids": "|".join(sorted(str(a) for a in med.index)),
        "year_first": int(g.year.min()) if has_year else None,
        "year_last": int(g.year.max()) if has_year else None,
        "smiles_deposited": g.smiles_deposited.iloc[0],
        "chembl_id": g.chembl_id.iloc[0],
    })


DEDUP_SELFTEST_CASES = [
    # (name, smiles_a, smiles_b, should_merge, why)
    ("salt_form", None, None, True,
     "a hydrochloride must collapse onto its parent after salt stripping"),
    ("tautomer_pair", "Oc1ccccn1", "O=c1cccc[nH]1", True,
     "2-hydroxypyridine and 2-pyridone are the same compound"),
    ("enantiomers", "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", False,
     "enantiomers have different potencies and must stay separate"),
    ("bond_stereo", "C/C=C/C", "C/C=C\\C", False,
     "cis and trans isomers are different compounds"),
]


def dedup_selftest(parent_smiles: str) -> list[dict]:
    """Prove the InChIKey dedup key fires when it should and not when it shouldn't.

    Operates on throwaway structures only. Nothing here reaches a curated table,
    so the no-synthetic-molecules rule is untouched.
    """
    results = []
    for name, a, b, should_merge, why in DEDUP_SELFTEST_CASES:
        if name == "salt_form":
            a, b = parent_smiles, parent_smiles + ".Cl"
        ka = standardise(a).get("inchikey")
        kb = standardise(b).get("inchikey")
        merged = (ka is not None) and (ka == kb)
        results.append(dict(case=name, merged=merged, expected=should_merge,
                            passed=(merged == should_merge),
                            key_a=(ka or ""), key_b=(kb or ""), why=why))
    return results
