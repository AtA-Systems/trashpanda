# B combined evaluation on the previously observed panels

Owner: [COG-EXP-067](../research/record/COG-EXP-067.md)

## Intervention and comparisons

Apply the [066 design](COG-EXP-066-protocol.md) to B only. Restore step 26,614 using [the training receipt](../../reports/cognition/COG-EXP-066-b.json), SHA-256 `b64cd76fabe54eba09fa1f6354b2289a55bdee5e9b80626625357eecf093e342`. Require exact plan, mask, four part hashes, state fingerprint and selected FP32 digest. Check stock before physical writes and audit selected and frozen weights before and after each generation process.

On one Tesla T4 run [064 MBPP](COG-EXP-064-protocol.md) first, then in a fresh process [065 HumanEval, maintenance and repairs](COG-EXP-065-protocol.md). Inherit model, environment, licenses, ordering, inputs, seed 42, greedy decoding, extraction and isolated grading. MBPP 256 tasks excluding 123, batch eight, cap 512. HumanEval 164, two-file 48 leads over 24 issues, single repairs 24, batch 16, caps 768/1,024/768 respectively.

Compare B to stock and A using identical ordered IDs and the frozen 061, 051, 057, 064 and 065 receipts. Count gains, losses, passes retained, shared failures, net changes and exact outputs separately for each generation panel. Report public and full repairs, two-file paired passes, caps and failure categories. No pooled score. This is a descriptive location contrast conditional on zero initialization, one random draw and one training order; it includes any initial damage. No new claim of independent confirmation.

## Replay

Using the [runner](../../scripts/ms8_eval67.py), supply the original mask as in 066, private B parts under `runs/tp8-train-066/b/26614/` and original 061 prepared test JSON at `runs/mbpp58/test61.json`. Use the same WASI assets as 064 and 065.

```sh
python -m scripts.ms8_eval67 generate b mbpp >mbpp.jsonl
python -m scripts.ms8_eval67 generate b code >code.jsonl
# After release, locally with PyArrow 27.0.0 and Wasmtime 51.0.0:
python -m scripts.ms8_eval67 grade b mbpp mbpp.jsonl >mbpp.json
python -m scripts.ms8_eval67 grade b code code.jsonl >code.json
```

Require 258 and 240 records, independent MBPP token decoding and byte-identical separate grading replay for both receipts. Never run generated answers natively or publish them. No partial score. One attempt only, successful noninteractive storage probe, prior publication and idle gate required. Require 1,800 seconds remaining in the shared 46,800-second allocation ledger. Maximum 1,800 seconds through confirmed release including 300 reserved for cleanup. Grading and publication after release do not consume allocation. On failure preserve, verify release, publish and stop without retry.
