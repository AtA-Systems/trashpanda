# D: random coordinates with pretrained initialization

Owner: [COG-EXP-071](../research/record/COG-EXP-071.md)

## Fixed intervention

Use the [066 factorial design](COG-EXP-066-protocol.md) and [069 stock-start checks](COG-EXP-069-protocol.md). Reconstruct B’s exact locations, not another draw. Require all 72 per-matrix counts, seed 6601 and sorted index SHA-256 `544cec2ca0de5da7a2916cb2009e3c4691a2f3a80920373d35f921b521f501e6`. Offline, the reconstructed D IDs equal B’s elementwise; gathering from stock confirmed all 273,802 values nonzero and original FP32 SHA-256 `e0af0c263f5fc4f00abedb035d79399376cdcb202e9f103dd30a1d0a7873d3a0`. After scratch zeroing restore these values and require this digest before creating AdamW. No checkpoint or optimizer reuse.

Inherit [062](COG-EXP-062-protocol.md) model, corpus, licensing, runtime and archive requirements, not historical deadlines. One T4, deterministic FP32, no TF32, training seed 42, AdamW at 1e-5 with decay 0.01, clip 1. Require pristine stock, initialized, hooked and first backward losses to agree. Same 26,614 examples in order, one update each. Audit selected weights and 493,758,966 frozen values at each boundary. The receipt counts nonzero values, not changes from stock. No adapter, retuning, early selection or inference. Only the terminal step may be evaluated under a separate registration.

## Replay and stopping

Use [the matched runner](../../scripts/ms8_train66.py) with `run(directory, checkpoint, "d", mask_folder)` and the four-part callback as in 069. Save result.json. After release run `OMP_NUM_THREADS=1 python -m scripts.ms8_train66 d DIRECTORY --mask MASK_FOLDER`. Check all 26 optimizer and history recoveries, 104 durable parts, physical identities, source hashes and timing independently.

Require previous publication, exclusive lock, idle session and assignment checks, noninteractive storage probe and at least 14,400 remaining seconds. Shared cap 46,800 seconds; 18,214.13 left after 070 including failed 068. One attempt, maximum 15,300 seconds or remaining budget if smaller, with 600 seconds reserved for release. Verify release, audit and publish any failure; no retry or partial endpoint.
