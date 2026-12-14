# Phase 7.1 - model checkpoints

Cached once to `~/Research/Models/`, hashed per file, recorded in
`locks/model_checkpoints.json` with the environment hash and git commit.

| key | repo | files | size | parameters |
| --- | --- | ---: | ---: | ---: |
| chemberta_77m_mtr | DeepChem/ChemBERTa-77M-MTR | 10 | 13.4 MiB | 3,427,825 |
| chemberta_77m_mlm | DeepChem/ChemBERTa-77M-MLM | 10 | 13.1 MiB | 3,427,825 |
| molformer_xl | ibm/MoLFormer-XL-both-10pct | 10 | 178.9 MiB | 44,375,040 |

ESM-2 is not downloaded. The proteochemometric arm at 7.4 is optional and the
recommendation is no-go; the decision is taken at 7.4 with the criterion stated
in the Phase 7 plan, and checkpoints are fetched then if it is reversed.

Hashes are per FILE, not per model, because a model directory is several files
and a partial download looks like a complete one from the outside.

## Verified on load, not assumed

- ChemBERTa-2 MTR: 3,427,825 parameters, vocabulary 591, max length 512.
- MoLFormer-XL: 44,375,040 parameters, vocabulary 2,362, forward pass checked.
- Token lengths over all 51 endpoints and 224,775 molecules: median of medians
  49, worst p99 502, 8 molecules over the limit (D32).
- The newly initialised pooler trap, caught by reading the load report (D33).
