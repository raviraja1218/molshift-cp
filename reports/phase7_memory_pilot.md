# Phase 7.2 - memory pilot

Measured on two endpoints rather than one: `cyp2d6_veith` is the largest by
molecule count (13,039, p99 86 tokens) and `CHEMBL4296_IC50` holds the longest
sequences (5,554, p99 502 tokens, 8 over the limit). Peak memory scales with
batch x sequence length, so the largest endpoint alone understates it.

Free VRAM on this machine is **5,072 MiB** of 6,140 total; 1,068 MiB is held
Windows-side and never recovered.

## Peak VRAM, MiB

| model | endpoint | b8 | b12 | b16 | b32 | b64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| chemberta | cyp2d6_veith | | | 248 | 530 | 1,296 |
| chemberta | CHEMBL4296_IC50 | | | 834 | 1,356 | 2,940 |
| molformer | cyp2d6_veith | | | 1,676 | 3,220 | **6,920** |
| molformer | CHEMBL4296_IC50 | 2,294 | 3,302 | 4,430 | **7,426** | OOM |

## Seconds per epoch

| model | endpoint | b8 | b12 | b16 | b32 | b64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| chemberta | cyp2d6_veith | | | 10.45 | 4.77 | **3.19** |
| chemberta | CHEMBL4296_IC50 | | | **7.01** | 8.92 | 10.49 |
| molformer | cyp2d6_veith | | | 53.58 | **32.07** | 49.41 |
| molformer | CHEMBL4296_IC50 | **59.98** | 66.14 | 60.04 | 187.32 | OOM |

## The finding that changes how the sweep is run

**Exceeding free VRAM does not reliably raise an out-of-memory error here. The
driver spills to host RAM and the run silently slows three to six times.**

Two cells prove it. MoLFormer at batch 64 on `cyp2d6_veith` reported a 6,920 MiB
peak - larger than the entire 6,140 MiB card - and *still completed*, at 49.41
s/epoch against batch 32's 32.07: a bigger batch that ran slower. On
`CHEMBL4296_IC50`, batch 32 reported 7,426 MiB at **187.32 s/epoch against 60.04
at batch 16**, three times slower for twice the batch. Only batch 64 there
finally raised a true OOM (`free: 0`).

Phase 7 lock condition 7 guards against an out-of-memory masked by a silent
batch-size change. On this machine the real hazard is the mirror image: no error
at all, and a sweep that takes four days instead of two for reasons nothing in
the logs would explain. The pilot catches it only because it measures time
alongside memory. Both are recorded per run in the ledger.

## Settled configuration

Batch size follows a declared rule from measured token lengths. It is not
adjusted per run, and it is in `configs/p7/lm.yaml` under the config hash that
every prediction file records.

| model | p99 <= 256 tokens | p99 > 256 tokens |
| --- | --- | --- |
| chemberta | batch 64 | batch 16 |
| molformer | batch 32 | batch 8 |

Exactly one endpoint of 51 crosses the threshold: `CHEMBL4296_IC50`. Every peak
under this rule sits at or below 3,302 MiB, against 5,072 MiB free - a margin of
at least 1.5x, chosen so that a transient allocation cannot tip a run into the
spill regime.

On the long endpoint MoLFormer runs at ~60 s/epoch at batch 8, 12 and 16 alike:
time there is sequence-bound, not batch-bound. Batch 8 is therefore strictly
better - identical speed at half the memory.

## Mixed precision and the frozen backbone, confirmed

- bf16 autocast active on forward and backward; gradients reach the LoRA weights.
- Trainable fraction 2.9% of parameters; every non-LoRA, non-head parameter
  frozen, asserted at build time in every run rather than checked once here.
- Adapter 1.01 MiB per run. All 702 runs come to 0.69 GiB against 725 GiB free.

## Sweep projection

Scaled from the largest endpoint to the median one (3,866 molecules), at the
settled batch sizes, assuming a median of 20 epochs under early stopping with
patience 5 and a 30-epoch ceiling:

| model | s/epoch at the median endpoint | 702 runs x 20 epochs |
| --- | ---: | ---: |
| chemberta | 0.95 | 3.7 h |
| molformer | 9.51 | 37.1 h |

**The full 702-run grid is feasible for both models, about 41 hours in total.**
The reduction by split regime that D28 held in reserve is not needed, and is not
taken. MoLFormer is 10x the cost of ChemBERTa for 13x the parameters, which is
itself the scale axis H4 is about.

41 hours is still nearly two days of continuous GPU on a machine that has lost
power once mid-sweep, so 7.3 runs sharded with resume from the first line and the
ledger is the source of truth for what completed.
