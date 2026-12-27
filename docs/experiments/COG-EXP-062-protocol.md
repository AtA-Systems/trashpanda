# One pass on the qualified scalar zeros

Owner: [COG-EXP-062](../research/record/COG-EXP-062.md)

## Intervention

A new training study, not a restart or re-evaluation of a completed arm. Start with pristine FP32 Qwen2.5-Coder-0.5B-Instruct revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. Use only the [061 qualified index set](COG-EXP-061-protocol.md), ascending little-endian int64 SHA-256 `5bdad8ebb25728fde96462a65ec4b33c7e6962edbdc0646fbc5f639fccc6bcbf`. The four private mask parts must match the [round 16 receipt](../../reports/cognition/COG-EXP-060-boundaries.json); exact replay requires those files, not just public hashes. No mask search or use of held-out outcomes.

Physically write positive zeros at all 273,802 coordinates across 72 gate, up and down matrices. Only these existing scalars can be updated. Freeze the other 493,758,966 parameters. Use [scalar hooks](../../scripts/ms8_scalar62.py) on ordinary projections to compute the linear weight gradients, gather only selected entries, and write AdamW updates back to those entries. No adapters or trainable forward branches. Check stock first-example loss against 056, stock fingerprint with the edits undone in scratch, and exact equality of masked first-example losses before hooking, after hooking and at the first backward. Do not require the masked loss to equal stock.

## Matched recipe

Adopt the [056 corpus pins, rights, ordering, runtime and loss](COG-EXP-056-protocol.md) without modification. NVIDIA OpenCodeInstruct, CC BY 4.0, revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`, [verified preparation](../implementation/ms8-corpus.md). Require manifest SHA-256 `6892b8ffa4828a402d4b0cbab008e52f1c9920233a2eb4a904397769a57f94bc` and training SHA-256 `c1f7159d60099df1aad9baffd1d7fcfc71a617fc5890fe73d711e9f6e6c416f6`. Exactly 26,614 distinct updates, one record each, 4,817,883 supervised tokens including EOS. Use only the user prompt and assistant target. No development examples, generated-code execution or evaluation during training.

One Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6, seed 42, deterministic FP32, TF32 off, CUBLAS_WORKSPACE_CONFIG=:4096:8, model in evaluation mode. Mean per-example assistant cross entropy, global selected norm clip 1, AdamW default betas and epsilon, weight decay 0.01 and fixed learning rate 0.00001.

## Persistence and interpretation

Call [the runner](../../scripts/ms8_train62.py) as `run(directory, checkpoint, mask_folder)` with a fresh directory and a folder containing part0.bin through part3.bin. Every 1,024 updates and at step 26,614, require exact physical writes, at least one nonzero edited scalar per matrix, and the pristine digest after scratch restoration. For each closed STEP/partN.pt, the callback must return its durable off-machine bytes. Use four ordered splits of the concatenated FP32 values and AdamW moments, with plan and float64 loss history in each. Verify all recovered bytes, history and structured state digest, reload and match again before continuing. No partial endpoint or minimum-loss selection.

Save the returned mapping as result.json. After release run `OMP_NUM_THREADS=1 python -m scripts.ms8_train62 DIRECTORY --mask MASK_FOLDER`. Independently check 26 boundaries, 104 durable shards, source pins, training times, release and frozen identity. Report training means and resources alongside [056](../../reports/cognition/COG-EXP-056-report.md). Parameter count, selection, gradient gathering and initialization differ. Training loss is not capability evidence; a generated comparison requires separate registration. Treat previously observed panels as reuse, not fresh tests.

One attempt only, successful noninteractive storage probe and no active sessions required before allocation. Stop at the earlier of seven hours from controller start or 9:00 PM CST on 27 December 2026, reserving the final 15 minutes for release and verification. No automatic recovery or extension. Preserve failures, verify release, publish and report before any next study. Never exceed the campaign cutoff of 9:17 PM CST.
