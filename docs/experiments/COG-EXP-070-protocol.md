# C combined evaluation on the previously observed panels

Owner: [COG-EXP-070](../research/record/COG-EXP-070.md)

Use the [066 design](COG-EXP-066-protocol.md) with the [corrected C endpoint](../../reports/cognition/COG-EXP-069-c.json), SHA-256 `01358d1836396fc35b6786173669e05139a74ffa194f29eb6ab45259720491c9`. Only step 26,614 qualifies. Check plan, reclaimed mask, four shard hashes, state fingerprint, selected FP32 digest, pristine stock before writing, and selected and frozen values before and after each generation process.

Inherit [067](COG-EXP-067-protocol.md) unchanged except the endpoint, paths and additional published comparisons. Same FP32 model, licenses, inputs, order, extraction, greedy decoding and seed 42. One T4, [064 MBPP](COG-EXP-064-protocol.md) first (256 excluding 123, batch eight, cap 512), then a separate process for [065](COG-EXP-065-protocol.md) HumanEval, two-file maintenance and repairs (164/48/24 prompts, batch 16, caps 768/1,024/768).

Compare C versus A for initialization, versus stock for net changes and versus B descriptively only. Use existing 061, 051, 057, 064, 065 and 067 receipts, matching ordered IDs. Report gains, losses, retained passes, shared failures and identical outputs per generation panel; public and full repairs, paired maintenance by issue, failure categories and caps. No pooled score or fresh confirmation.

## Replay

Supply the mask, prompts and isolated WASI assets as in 067 and private C shards in `runs/tp8-train-069/c/26614/`. Use the [runner](../../scripts/ms8_eval67.py):

```sh
python -m scripts.ms8_eval67 generate c mbpp >mbpp.jsonl
python -m scripts.ms8_eval67 generate c code >code.jsonl
# After release with PyArrow 27.0.0 and Wasmtime 51.0.0
python -m scripts.ms8_eval67 grade c mbpp mbpp.jsonl >mbpp.json
python -m scripts.ms8_eval67 grade c code code.jsonl >code.json
```

Require 258 and 240 records, independent token decoding for MBPP and byte-identical isolated grading replay. No native execution or public outputs of generated solutions. One attempt after previous publication, exclusive lock, idle and noninteractive storage checks. Require 1,800 seconds available in the original 46,800-second ledger including failed 068. Cap at 1,800 seconds through release with 300 reserved for cleanup. Verify release and publish any failure, no partial score or retry.
