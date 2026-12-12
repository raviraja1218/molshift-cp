"""Phase 2.2 pilot: full curation on ~100 molecules from one endpoint, every
intermediate inspectable. Locks the output schema for 2.3."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import paths, seeds                       # noqa: E402
from src.data.curate import (SCHEMA, Counts, aggregate_compound,   # noqa: E402
                             dedup_selftest, fetch_activities, standardise)

TARGET, ASSAY, N_PILOT, SEED = "CHEMBL234", "Ki", 100, 0
ENDPOINT = f"{TARGET}_{ASSAY}"
OUT = paths.ARTIFACTS / "interim" / "pilot"
OUT.mkdir(parents=True, exist_ok=True)

seeds.set_all_seeds(SEED)
counts = Counts()
db = next((paths.DATA_RAW / "chembl35").rglob("*.db"))

# --- stage 1: raw records --------------------------------------------------
raw = fetch_activities(db, TARGET, ASSAY)
counts.add("1_raw_activity_records", len(raw), len(raw),
           f"target={TARGET} assay_type={ASSAY}, filters applied in SQL")
print(f"stage 1: {len(raw):,} records, {raw.molregno.nunique():,} compounds")

# --- stage 2: deterministic ~100-compound sample --------------------------
mols = np.sort(raw.molregno.unique())
pick = set(np.random.choice(mols, size=min(N_PILOT, len(mols)), replace=False))
raw = raw[raw.molregno.isin(pick)]
counts.add("2_pilot_sample", len(mols), len(pick), f"seed={SEED}", kind="sample")
print(f"stage 2: sampled {len(pick)} compounds -> {len(raw):,} records")

# --- stage 3: aggregate records per compound ------------------------------
agg = raw.groupby("molregno").apply(aggregate_compound, include_groups=False).reset_index()
counts.add("3_aggregate_records", len(raw), len(agg),
           "median pChEMBL per compound", kind="aggregate")
print(f"stage 3: {len(agg)} compounds after aggregation")
print(f"         multi-record compounds: {(agg.n_records > 1).sum()}, "
      f"median label_sd among them: {agg.loc[agg.n_records>1,'label_sd'].median():.3f}")

# --- stages 4-7: standardisation ------------------------------------------
std = pd.DataFrame([standardise(s) for s in agg.smiles_deposited])
work = pd.concat([agg.reset_index(drop=True), std], axis=1)

parsed = work[work.fail != "parse_fail"]
counts.add("4_rdkit_parse", len(work), len(parsed), "SMILES -> mol")
ok = work[work.fail.isna()]
counts.add("5_standardise_parent_tautomer", len(parsed), len(ok),
           "chembl_structure_pipeline + RDKit TautomerEnumerator")
print(f"stage 4-7: {len(ok)}/{len(work)} survived standardisation")
if (work.fail.notna()).any():
    print("  failures:"); print(work.fail.value_counts().to_string())

lost = ok[ok.stereo_lost.fillna(0) > 0]
counts.add("6a_stereo_preserved", len(ok), len(ok) - len(lost),
           f"{len(lost)} molecules lost stereochemistry", kind="filter")
print(f"           tetrahedral: {int(ok.n_tet_parent.sum())} parent -> "
      f"{int(ok.n_tet_final.sum())} final, {len(lost)} molecules lost any")
print(f"           bond stereo lost (benign): "
      f"{int((ok.bond_stereo_lost.fillna(0) > 0).sum())} molecules")
print(f"           tautomer canonicalisation skipped to protect stereo: "
      f"{int(ok.tautomer_skipped.sum())}")
if len(lost):
    print("  STEREO LOSS - investigate before 2.3:")
    print(lost[["chembl_id","n_tet_parent","n_tet_final","parent","tautomer"]].to_string(index=False))

multi = ok[ok.n_frags > 1]
counts.add("6_fragment_check", len(ok), len(ok), f"{len(multi)} rows still multi-fragment")
print(f"           multi-fragment after parent extraction: {len(multi)}")

# --- stage 8: deduplicate on InChIKey -------------------------------------
before = len(ok)
grp = ok.groupby("inchikey")
rows = []
for key, g in grp:
    rows.append({
        "endpoint_id": ENDPOINT, "source": "chembl35",
        "chembl_id": g.chembl_id.iloc[0],
        "source_record_id": "|".join(str(m) for m in sorted(g.molregno)),
        "smiles": g.tautomer.iloc[0], "smiles_deposited": g.smiles_deposited.iloc[0],
        "inchikey": key,
        "label": g.label.median(),
        "n_records": int(g.n_records.sum()),
        "label_sd": (g.label.std() if len(g) > 1 else g.label_sd.iloc[0]),
        "n_merged": len(g),
        "year_first": int(g.year_first.min()), "year_last": int(g.year_last.max()),
        "assay_type": ASSAY, "task": "regression",
    })
final = pd.DataFrame(rows)[SCHEMA]
counts.add("7_inchikey_dedup", before, len(final),
           f"{before - len(final)} compounds merged by InChIKey", kind="aggregate")
print(f"stage 8: {len(final)} rows after dedup ({before - len(final)} merged)")

merged = final[final.n_merged > 1]
if len(merged):
    print("\n  merged groups (tautomer canonicalisation or duplicate structures):")
    print(merged[["chembl_id","source_record_id","label","label_sd","n_merged"]].to_string(index=False))

# --- dedup self-test ------------------------------------------------------
st = pd.DataFrame(dedup_selftest(final.smiles.iloc[0]))
st.to_csv(OUT / f"{ENDPOINT}__dedup_selftest.csv", index=False)
print("\n=== deduplication self-test ===")
print(st[["case","merged","expected","passed","why"]].to_string(index=False))
if not st.passed.all():
    print("\nSELF-TEST FAILED - the dedup key is wrong; do not proceed to 2.3")

# --- write outputs --------------------------------------------------------
final.to_parquet(OUT / f"{ENDPOINT}__pilot.parquet", index=False)
counts.frame(ENDPOINT).to_csv(OUT / f"{ENDPOINT}__pilot_counts.csv", index=False)
work.to_csv(OUT / f"{ENDPOINT}__pilot_stages.csv", index=False)

changed = ok[ok.parsed != ok.tautomer]
print(f"\nstructures altered by standardisation: {len(changed)}/{len(ok)}")
if len(changed):
    pairs, legends = [], []
    for r in changed.head(24).itertuples():
        a, b = Chem.MolFromSmiles(r.parsed), Chem.MolFromSmiles(r.tautomer)
        if a and b:
            pairs += [a, b]
            legends += [f"{r.chembl_id} deposited", f"{r.chembl_id} curated"]
    if pairs:
        img = Draw.MolsToGridImage(pairs, molsPerRow=4, subImgSize=(260, 220), legends=legends)
        p = OUT / f"{ENDPOINT}__changed_structures.png"
        if hasattr(img, "data"):
            p.write_bytes(img.data)
        else:
            img.save(str(p))
        print(f"wrote {p}")

print("\n=== stage counts ===")
print(counts.frame(ENDPOINT).to_string(index=False))
print(f"\n=== labels ===\n{final.label.describe().to_string()}")
print(f"\n=== years === {final.year_first.min()} - {final.year_last.max()}")
print(f"\n=== schema ===\n{list(final.columns)}")
print(final.dtypes.to_string())
