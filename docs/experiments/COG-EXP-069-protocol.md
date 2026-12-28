# C: reclaimed positions with verified pretrained values

Owner: [COG-EXP-069](../research/record/COG-EXP-069.md)

## Correction and scope

A separately approved study after the [068 startup failure](../research/evidence/COG-EXP-068-evidence.md). Preserve the original attempt, historical code at its registration commit and all allocation charges. Use the same [intended C treatment](COG-EXP-068-protocol.md), including the 061 mask and original FP32 selection digest, 062 model, corpus, licensing, ordering, runtime, optimizer and archive checks. Do not reuse any optimizer state or choose checkpoints by results.

The [scalar editor](../../scripts/ms8_scalar62.py) still requires zero initialization by default. The [matched runner](../../scripts/ms8_train66.py) supplies the exact pinned stock digest only in stock mode. After scratch zeroing and restoration, require finite, nonzero selected values and matching ordered FP32 bytes **before** constructing AdamW. Require stock-equivalent initial loss before hooks, after hooks and at first backward. The [CPU integration test](../../tests/test_ms8_train69.py) exercises the actual trainer through two updates and two four-part recovery boundaries on small 72-matrix fixtures for both modes. Before registration, also loaded the 72 real projections on CPU and checked the editor masters for B, C and D against the expected starting values without inference or training.

One T4, deterministic FP32, seed 42, no TF32, 26,614 ordered examples, AdamW 1e-5, decay 0.01, clip 1. Train only the 273,802 reclaimed positions, auditing the other 493,758,966 parameters in scratch at every boundary. Record nonzero counts separately from the question of change from stock. Use only the last step. No generation during training.

## Replay and stopping

Call `run(directory, checkpoint, "c", mask_folder)` as in 068 from a fresh checkout at this registration, save result.json, then after release run `OMP_NUM_THREADS=1 python -m scripts.ms8_train66 c DIRECTORY --mask MASK_FOLDER`. Require 26 boundaries, all 104 durable shard recoveries, exact optimizer and history reloads, frozen identities, and independent release and timing audit.

Use the [066 cumulative cap](COG-EXP-066-protocol.md) of 46,800 seconds. The first three allocations consumed 13,896.29 seconds including 068, leaving 32,903.71 seconds before 069. No reset. Order: corrected C training, C evaluation, D training, D evaluation, each separately registered and published. No other arms. Require verified previous publication, exclusive ownership, no active assignments, successful noninteractive storage probe, at least 14,400 remaining seconds. This one attempt is capped at the lesser of 15,300 seconds and remaining budget including 600 seconds for release. Stop and publish on failure, without retry or partial endpoint.
