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
