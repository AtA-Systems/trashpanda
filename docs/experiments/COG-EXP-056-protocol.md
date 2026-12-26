# Single full pass on the verified Python corpus

Owner: [COG-EXP-056](../research/record/COG-EXP-056.md)

## Scope

Run exactly one training arm from fresh stock, not a 055 checkpoint. No sweeps, random retraining, LoRA, larger model or interim evaluation. The question here is whether direct editing can complete a materially larger training pass with every other parameter frozen. This is not an accuracy study. Keep the last complete state, not a selected loss minimum. Any subsequent capability comparison must be separately registered and restricted to trained versus stock and stock with only the same original selected values shuffled. Do not use validation tasks during training.

## Frozen data

Follow the [corpus recipe](../implementation/ms8-corpus.md) at `061b4e6`: NVIDIA OpenCodeInstruct, CC BY 4.0, revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`. Of 600,000 source rows, 72,947 passed initial code and test eligibility, 28,540 survived initial exclusions and deduplication, and 28,110 reached isolated WASI execution. Exclude 57 assertion failures, nine runtime failures and five timeouts. Environment-dependent failures may vary: require exact digests rather than silently substituting a new build.

The verified 26,614 training examples cover 20,548 normalized function names and 264,651 supplied assertions. The 1,425 development examples are excluded. Independent CPU replay of both outcome logs and split reconstruction found no cross-split IDs, normalized entry names, normalized instructions, solution structures or normalized solution text in common. Maximum cross-split prompt four-word shingle Jaccard was 0.678. Tests are synthetic and inherited; related skills and pretraining overlap remain possible. The larger set is single-function generation, not a scaled replica of 055's repair mix.

- Manifest SHA-256 `6892b8ffa4828a402d4b0cbab008e52f1c9920233a2eb4a904397769a57f94bc`.
- Train SHA-256 `c1f7159d60099df1aad9baffd1d7fcfc71a617fc5890fe73d711e9f6e6c416f6`.
- Dev SHA-256 `337b99c260b4cbf87b575089b9827df058cd6cd5ad97b30f55a05c5b19f7b606`.

## Training and gates

Use the [runner](../../scripts/ms8_train56.py) and [055 FP32 environment](COG-EXP-055-protocol.md) with seed 42, one T4, deterministic algorithms, TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, pinned Qwen2.5-Coder-0.5B-Instruct. Use 054 refined indices, 1,080 channels across 22 layers updating 2,903,040 original FP32 gate/up/down values. Neither the physical count nor the selection changes during the run. Verify stock identity against 053 and exact zero-edit loss on the first example. One item per step in the file's deterministic hashed-ID order. Use only `user` in the chat template and `assistant` plus EOS as targets, never checks or IDs. Content counts before wrappers: 6,804,142 prompt tokens and 4,791,269 answer tokens; 4,817,883 targets including EOS. Mean per-example assistant cross entropy, AdamW default betas and epsilon, weight decay 0.01, global selected norm clip 1. Use a fixed 0.00001 learning rate for the longer horizon, one fifth of 055. Changes in data, training duration and learning rate preclude attributing any differences solely to scale.

Call `scripts.ms8_train56.run(directory, checkpoint)` with a fresh Path. Block every 1,024 steps and at 26,614 (26 boundaries). Each callback accepts a closed `directory/STEP/partN.pt` and returns bytes retrieved from durable independent storage. Archive four parts per step as in 055, verify values, AdamW state and loss history, physical writes and frozen parameter identity, reload and match the full structured digest. Require all 104 durable shards. Save the returned mapping as `result.json` and run `OMP_NUM_THREADS=1 python -m scripts.ms8_train56 DIRECTORY` after release. Report resource use, state hashes, training means and identity checks, not interpreted as unseen performance. No raw corpus or checkpoint publication.

One attempt only. Require a successful noninteractive storage probe and zero active sessions. Deadline is the earlier of 24 hours from controller start and 9:00 PM CST on 27 December 2026; reserve the final 15 minutes for release and verification. Never extend or restart a failed attempt. Preserve any verified boundaries, publish failure and stop without substituting a partial endpoint. No additional work beyond the separate 9:17 PM CST campaign cutoff.
