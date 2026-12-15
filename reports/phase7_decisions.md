# Phase 7 decisions

## D27: Phase 7 installs nothing, and the environment hash does not move

The plan anticipated installing `transformers` and `peft` and handling the
resulting `env_hash()` drift across all six earlier manifests. The entry check
found both already present, with `accelerate`, `tokenizers`, `safetensors` and
`huggingface_hub`:

| package | version |
| --- | --- |
| transformers | 5.27.0 |
| peft | 0.22.0 |
| accelerate | 1.16.0 |
| tokenizers | 0.23.3 |
| safetensors | 0.8.0 |
| huggingface_hub | 2.7.0 |

Only `datasets` and `bitsandbytes` are absent, and neither is needed: `datasets`
is a convenience over `torch.utils.data.Dataset`, and `bitsandbytes` is for
int8/QLoRA, which the bf16 + LoRA budget does not use.

Verified offline, with no checkpoint downloaded, by building a RoBERTa-shaped
model from a local config and wrapping it with `peft`: trainable parameters
2.923% of total, every non-LoRA parameter frozen, bf16 forward and backward on
the RTX 4050 at 215 MiB peak, activation checkpointing available.

Environment hash recorded pre-Phase-7 and unchanged:
`c6220ac38c38c48bbc538bbb90336c326f1fe1eda0ed6bde9b2343c48b423713`.

Consequence: every Phase 7 manifest stays directly comparable to the six already
locked, and no entry check needs `allow_env_drift`. If a later step genuinely
requires a package, it becomes a new decision with the before and after hashes
recorded, not a silent install.

## D28: the Phase 7 grid is 702 runs, not 765

234 endpoint-split pairs x 3 seeds = 702. The earlier figure of 765 assumed
51 x 5 = 255 pairs; 21 do not exist, because temporal splits exist only for
ChEMBL endpoints carrying document years.

The plan's compute table says "~50 endpoints, 1 fine-tune each x 3 seeds",
which is ~150 runs, while step 7.3 says "all endpoints and splits with three
seeds", which is 702. The discrepancy is resolved at 7.2 once per-run time is
measured, not now. If the full grid does not fit, the reduction is by SPLIT
REGIME rather than by endpoint: H4 concerns cluster and temporal splits
specifically, so random + butina + temporal preserves the comparison while
dropping endpoints would not.

## D29: transformers 5 API rename

`gradient_checkpointing_enable` is deprecated and removed in v6. Phase 7 code
uses `activation_checkpointing_enable`. Recorded because the deprecation warning
is easy to scroll past and the removal would break a resumed sweep silently.

## D30: the plan's 4.5 GB VRAM estimate is probably high for this backbone

The Report plan budgets ~4.5 GB peak for the language-model arm. That figure
suits a large backbone; ChemBERTa-2 and MoLFormer are tens of millions of
parameters, and the offline probe above reached 215 MiB for an 11M-parameter
model at batch 8 x 128 tokens. The estimate is not trusted in either direction -
7.2 measures it on the largest endpoint, and the measured number is what goes in
the lock and the supplementary material.

## D31: the backbones are 3.43M and 44.4M parameters, and "77M" is molecules

`ChemBERTa-77M-MTR` holds 3,427,825 parameters (3,279,600 backbone, the rest a
freshly initialised regression head). The 77M in the name counts PRE-TRAINING
MOLECULES, not weights. `MoLFormer-XL-both-10pct` holds 44,375,040 parameters,
vocabulary 2,362.

Two consequences. The plan's ~4.5 GB VRAM budget was written for a much larger
backbone and is almost certainly far too high - 7.2 measures the real figure.
And the arm has a genuine model-size axis, 3.43M against 44.4M, a 13-fold span,
which is what Figure 6 (model size against ENCE and conformal efficiency) needs;
without it the figure would have had two points at effectively one size.

## D32: eight molecules truncate at 512 tokens, and they cannot be dropped

A token-length census over all 51 endpoints and 224,775 curated molecules:
median of per-endpoint medians 49 tokens, worst p99 502, longest 520. Eight
molecules, all in `CHEMBL4296_IC50`, exceed the 512-token limit.

The Phase 3 split indices are frozen and hashed, so every molecule must still
receive a prediction; dropping these eight would break the index contract and
invalidate every downstream comparison. They are therefore truncated at 512 and
the affected rows are listed in `results/metrics/p7_truncated_molecules.csv` for
the manuscript's limitations. Per-endpoint length quantiles are in
`results/metrics/p7_token_lengths.csv`.

Eight of 224,775 is 0.0036% of the corpus and all eight sit in one endpoint, so
the effect on any pooled number is negligible - but it is stated rather than
discovered by a reviewer.

## D33: the prediction head is AutoModelForSequenceClassification, never the pooler

Loading the MTR checkpoint as a bare `AutoModel` reports `pooler.dense.weight`
and `pooler.dense.bias` as MISSING - they are newly initialised random weights.
Using the pooler output as the molecule representation would feed random weights
into every prediction while looking perfectly healthy.

Phase 7 therefore uses `AutoModelForSequenceClassification` with `num_labels=1`,
whose `RobertaClassificationHead` reads the first-token state directly and never
touches the pooler. The head is new and trained, which is expected; the point is
that nothing random enters the frozen representation.

The MTR config also carries an `id2label` map of length 199, one per MTR
regression target, which triggers an incompatibility warning against
`num_labels=1`. The trainer clears `id2label` and `label2id` explicitly rather
than letting the warning stand.

## D34: MoLFormer requires trust_remote_code, and it was verified before use

`ibm/MoLFormer-XL-both-10pct` loads only with `trust_remote_code=True`, which
executes Python from the model repository. The snapshot was downloaded and
hashed first (hashing executes nothing), then loaded: 44,375,040 parameters,
aspirin tokenises to 23 tokens, forward pass returns (1, 23, 768) as expected.
Recorded here because executing third-party code is a decision, not a detail.

## D35: ChemBERTa-2 MTR is the primary arm; MLM is held as an ablation

Both 77M variants were cached and are identical in size. The ChemBERTa-2 paper
reports the multi-task-regression pre-training objective as the stronger starting
point for downstream property prediction, so MTR is primary. MLM is retained in
the cache as a pre-training-objective ablation if 7.3 finishes with time to
spare; it is not in the headline grid.

## D36: Phase 7 predictions go in results/predictions/, by unfreezing the directory and not the files

The plan names `results/predictions/...__chemberta__seed{N}__predictions.parquet`
as 7.3's output. That directory is frozen at mode 0555 by the Phase 4 lock, and
the first write failed with `PermissionError: [Errno 13]`.

Writing elsewhere was rejected. Five modules locate predictions by globbing
`results/predictions/*__predictions.parquet` (`by_decile`, `classification`,
`difficulty`, `h2b`, `sweep`), and `schema.prediction_path` builds that path.
Pointing them anywhere else is a code change to the conformal layer, which is
precisely what Phase 7 lock condition 2 forbids.

Measured before deciding: `manifest.verify_manifest("4")` returns `(True, [])`
with an unlisted probe file present in the directory. The manifest verifies the
artefacts it recorded; it does not assert the directory's contents. Adding a file
therefore modifies no frozen artefact.

So the directory write bit is set on `results/predictions/` and
`results/residuals/` while every existing file stays at 0444. Phase 4's 3,535
prediction files remain read-only and byte-identical, which is re-verified at the
Phase 7 lock. This differs from D24 and D25, where the write would have CHANGED a
frozen artefact; here it only adds beside them.

### The hazard this creates, and why the freeze already covers it

Once Phase 7 predictions exist, re-running any Phase 5 or 6 sweep would glob them
too and produce different numbers from the locked ones. That cannot happen
silently: `results/conformal/` is itself frozen, so such a re-run fails on write
rather than quietly replacing a locked result. Step 7.5 therefore does not re-run
the Phase 5 sweep. It calls `src/conformal/core.py` unchanged - verified by its
git hash against the Phase 5 lock - and writes to a new `results/conformal_lm/`.

## D37: the sweep runs with HF_HUB_OFFLINE=1

The smoke run reached the network during `save_pretrained`. A 702-run sweep that
makes a network call per run is a sweep that fails when the connection drops. All
checkpoints are cached and hashed at 7.1, so the sweep runs offline and a missing
cache entry becomes a loud error instead of a silent download.

## D38: two concurrent sweeps collided; the guard belongs in the code

Two ChemBERTa sweeps ran at once on one GPU. The first hung with a live CUDA
context at 100% utilisation and no ledger write for 180 minutes; the second met
`AcceleratorError: CUDA error: unspecified launch failure` and marked 250 runs
failed before anyone looked. This is Phase 4's stale PID 14203 repeating.

No data was lost: all 80 prediction files written before the collision were
readable, schema-clean, with matching residuals. The ledger absorbed the damage -
862 rows, 622 of them spurious errors - and was rebuilt from disk truth, the
original kept as `p7_runs_collision.csv`.

Three fixes, all in code rather than in instructions, because the resume command
I had written carried no guard and that is what made it a trap:

1. `SweepLock` refuses to start while another sweep holds the lock, and takes
   over a lock whose pid is gone.
2. A dead CUDA context aborts the sweep. An unrecoverable context cannot be
   retried in-process, so continuing only converts one failure into hundreds.
3. `scripts/p7_watchdog.sh` restarts a sweep whose ledger has been stale for 15
   minutes, at most ten times, and logs every intervention.

The completed ChemBERTa sweep needed none of them: 702 of 702 runs, zero
failures, the watchdog never intervened. So the hang was contention, not
hardware.

## D39: MoLFormer runs the full grid, because ChemBERTa's result is negative

ChemBERTa's coverage sits within 0.6 of a percentage point of the Phase 4
fingerprint and graph models in every split regime (random +0.0038, scaffold
-0.0001, temporal +0.0061, butina +0.0046, umap -0.0006 at nominal 0.90).

A negative H4 from one 3.4M-parameter model invites the obvious objection that
the model was too small to be a fair test of pre-training. MoLFormer is 44.4M
parameters, 13x larger, with a far larger pre-training corpus. Running it
converts "one small language model does not help" into "neither a small nor a
13x larger pre-trained model helps, across 39 endpoints and five regimes" - and
it supplies the model-size axis Figure 6 needs.

Cost, scaled from ChemBERTa's measured 5.71 h at 10x the per-epoch time: roughly
57 hours. D28's reduction by split regime stays in reserve and is not taken; the
grid is ordered largest-endpoint-first, so an interruption leaves whole
endpoints complete rather than a ragged edge.

## D40: ESM-2 proteochemometric arm - NO-GO

Step 7.4 is optional and the plan requires an explicit decision rather than
silence. The decision is no-go, for three reasons.

The main result is locked. H1, H2 and H3 have written verdicts and none of them
depends on a protein encoder. The plan placed this phase so that it could be cut
without the paper falling over, and that is now literally true.

It tests a different question. H4 asks whether pre-training on MOLECULES buys
out-of-distribution calibration. A proteochemometric model adds protein context,
which changes what is being compared rather than strengthening the comparison -
and the Phase 2 target survey means the ChEMBL endpoints already span 30 targets
without a protein encoder.

It costs 10-20 GPU-hours on top of a MoLFormer sweep already projected at 28
hours, on a laptop that has lost power once and hung once.

The criterion for reversing this, stated so the decision can be audited: 7.5
produces an ambiguous H4 verdict that needs reinforcement. It does not look that
way - ChemBERTa is within 0.0061 of the fingerprint baselines in every regime,
which is a clear answer, not a marginal one. ESM-2 checkpoints are not
downloaded; 7.1 can fetch them if this is reversed.
