# D combined evaluation on the previously observed panels

Owner: [COG-EXP-072](../research/record/COG-EXP-072.md)

Use the [066 design](COG-EXP-066-protocol.md) with the [071 receipt](../../reports/cognition/COG-EXP-071-d.json), SHA-256 `e11ed3f8cfd6448dd7e453015f49af8afbdc1f55de343690f1cde03a3ee2462d`. Only D at step 26,614 qualifies. Check plan, B’s random mask, four part hashes, state fingerprint, selected FP32 digest, pristine stock before writing and selected and frozen values before and after each generation process.

Inherit [070](COG-EXP-070-protocol.md) except for the endpoint, paths and additional published comparison. Same FP32 model, licenses, inputs, order, extraction, greedy decoding and seed 42. One T4, [064 MBPP](COG-EXP-064-protocol.md) first (256 excluding 123, batch eight, cap 512), then a fresh process for [065](COG-EXP-065-protocol.md) HumanEval, two-file maintenance and repairs (164/48/24 prompts, batch 16, caps 768/1,024/768).

Compare D with B for initialization, C for location, stock for overall changes and A descriptively. Reuse 061, 051, 057, 064, 065, 067 and 070 receipts with matching ordered IDs. For each generation panel report gains, losses, retained passes, shared failures and identical outputs. Report public and full repairs, paired maintenance by issue, caps and failure categories. No pooled score, extra controls or fresh confirmation.

## Replay

Supply the mask, prompts and isolated WASI assets as in 070 and private D shards in `runs/tp8-train-071/d/26614/`. Use the [runner](../../scripts/ms8_eval67.py):

```sh
python -m scripts.ms8_eval67 generate d mbpp >mbpp.jsonl
python -m scripts.ms8_eval67 generate d code >code.jsonl
# After release with PyArrow 27.0.0 and Wasmtime 51.0.0
python -m scripts.ms8_eval67 grade d mbpp mbpp.jsonl >mbpp.json
python -m scripts.ms8_eval67 grade d code code.jsonl >code.json
```

Require 258 and 240 records, independent MBPP token decoding and byte-identical isolated grading replay. No native execution or publication of generated solutions. One attempt after prior publication, exclusive lock, idle and noninteractive storage checks. Require 1,800 seconds available in the original 46,800-second ledger including failed 068. Cap at 1,800 seconds through release with 300 reserved for cleanup. Verify release and publish any failure, no partial score or retry. End campaign after this study.
