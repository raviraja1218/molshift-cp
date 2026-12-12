"""Phase 2.2: write reports/phase2_pilot_review.md from the pilot artefacts."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import paths  # noqa: E402

ENDPOINT = "CHEMBL234_Ki"
PIL = paths.ARTIFACTS / "interim" / "pilot"

final  = pd.read_parquet(PIL / f"{ENDPOINT}__pilot.parquet")
counts = pd.read_csv(PIL / f"{ENDPOINT}__pilot_counts.csv")
stages = pd.read_csv(PIL / f"{ENDPOINT}__pilot_stages.csv")

selftest = pd.read_csv(PIL / f"{ENDPOINT}__dedup_selftest.csv")
changed = stages[(stages.fail.isna()) & (stages.parsed != stages.tautomer)]
multi   = final[final.n_records > 1]
merged  = final[final.n_merged > 1]

def trunc(s, n=58):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"

L = []
L.append(f"# Phase 2.2 pilot review — {ENDPOINT} (dopamine D3 receptor, Ki)\n")
L.append(f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} · "
         f"seed 0 · {len(final)} compounds\n")
L.append("Pilot target chosen for being representative rather than easy: 4,721 compounds, "
         "replicate noise floor 0.318 log units against a cross-endpoint median of 0.366, "
         "single assay type, and one of the five endpoints MoleculeACE also covers so the "
         "output can be cross-checked against an independently curated set.\n")

L.append("## Stage counts\n")
L.append(counts.to_markdown(index=False))

L.append("\n## Structure standardisation\n")
L.append(f"- RDKit parse rate: **{(stages.fail != 'parse_fail').sum()}/{len(stages)}**")
L.append(f"- Survived full standardisation: **{stages.fail.isna().sum()}/{len(stages)}**")
L.append(f"- Multi-fragment after parent extraction: "
         f"**{int((stages.n_frags.fillna(0) > 1).sum())}**")
L.append(f"- Structures altered: **{len(changed)}/{stages.fail.isna().sum()}**")
L.append(f"- Merged by InChIKey: **{len(final[final.n_merged > 1])}** groups\n")

if len(changed):
    L.append("### Every altered structure, deposited vs curated\n")
    L.append("| chembl_id | deposited | curated |")
    L.append("| --- | --- | --- |")
    for r in changed.itertuples():
        L.append(f"| {r.chembl_id} | `{trunc(r.parsed)}` | `{trunc(r.tautomer)}` |")
    L.append("\nStructures drawn side by side in "
             f"`artifacts/interim/pilot/{ENDPOINT}__changed_structures.png`.\n")

L.append("## Deduplication self-test\n")
L.append("The InChIKey dedup key is only trustworthy if it fires when it should and stays "
         "silent when it should not. Zero merges on a 100-compound sample proves neither, so "
         "three cases are asserted directly. All run on throwaway structures; nothing here "
         "reaches a curated table.\n")
L.append(selftest[["case","merged","expected","passed","why"]].to_markdown(index=False))
L.append(f"\n**Verdict: {'PASS' if selftest.passed.all() else 'FAIL'}** "
         f"({int(selftest.passed.sum())}/{len(selftest)} cases)\n")

L.append("## Labels\n")
L.append(f"- pChEMBL range: **{final.label.min():.2f} – {final.label.max():.2f}**, "
         f"median {final.label.median():.2f}")
L.append(f"- Compounds with >1 record: **{len(multi)}**")
if len(multi):
    L.append(f"- Median per-molecule label_sd among those: **{multi.label_sd.median():.3f}** log units")
    L.append(f"- Maximum per-molecule label_sd: **{multi.label_sd.max():.3f}** log units\n")
    L.append("### Multi-record compounds\n")
    L.append(multi[["chembl_id","label","n_records","label_sd","year_first","year_last"]]
             .sort_values("label_sd", ascending=False).to_markdown(index=False))

L.append(f"\n## Document years\n\n- Range: **{final.year_first.min()} – {final.year_last.max()}**")
L.append(f"- Distinct first-disclosure years: **{final.year_first.nunique()}**")
L.append("- `year_first` is the earliest document year for the compound: a compound exists "
         "from its first disclosure, which is the correct semantics for a prospective "
         "temporal split.\n")

L.append("## Locked output schema\n")
L.append("Fixed here and not changed in 2.3. Phase 3 reads it; Phase 4's prediction schema "
         "joins against it.\n")
L.append("| column | dtype | meaning |")
L.append("| --- | --- | --- |")
MEAN = {
    "endpoint_id": "target + assay type, e.g. CHEMBL234_Ki",
    "source": "chembl35 or tdc",
    "chembl_id": "molecule ChEMBL identifier",
    "source_record_id": "pipe-joined molregno list — lock condition 7 traceability",
    "smiles": "curated structure after standardisation and tautomer canonicalisation",
    "smiles_deposited": "structure as deposited, retained for audit",
    "inchikey": "standard InChIKey of the curated structure, deduplication key",
    "label": "median pChEMBL across the compound's records",
    "n_records": "number of activity records aggregated",
    "label_sd": "per-molecule label noise — separates wrong from honestly uncertain",
    "n_merged": "compounds collapsed into this row by InChIKey",
    "year_first": "earliest document year — the temporal split axis",
    "year_last": "latest document year",
    "assay_type": "IC50 / Ki / EC50, one per endpoint",
    "task": "regression or classification",
}
for c_, d_ in final.dtypes.items():
    L.append(f"| `{c_}` | {d_} | {MEAN.get(c_,'')} |")

L.append("\n## Inspection notes\n")
L.append("_To be completed by eye before 2.3 runs. The plan requires this; a pilot signed "
         "off without it is not a pilot._\n")
L.append("- [ ] Altered structures reviewed in the PNG; no salt stripped to the wrong fragment")
L.append("- [ ] No tautomer canonicalised into an implausible form")
L.append("- [ ] Label distribution has the shape a pChEMBL distribution should have")
L.append("- [ ] No spike at a round number suggesting censored or imputed values")
L.append("- [ ] Label range plausible for Ki, units confirmed as pChEMBL")
L.append("- [ ] Exactly one assay type present")
L.append("- [ ] Year spread wide enough for a temporal split")
L.append("- [ ] Per-stage drop counts match expectation; no stage removed more than expected")
L.append("- [ ] Output reads back from parquet with no type coercion surprises")
L.append("\nReviewer: ______________  Date: ______________\n")

out = paths.REPORTS / "phase2_pilot_review.md"
out.write_text("\n".join(L) + "\n")
print("wrote", out, f"({len(L)} lines)")
