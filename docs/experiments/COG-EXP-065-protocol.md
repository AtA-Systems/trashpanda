# Final scalar endpoint on HumanEval and both custom repair panels

Owner: [COG-EXP-065](../research/record/COG-EXP-065.md)

## Matched comparison

Use one new Tesla T4 arm. Restore only the final step 26,614 of [062](COG-EXP-062-protocol.md) using [064 restoration](../../scripts/ms8_eval64.py), including the four shard hashes, mask, optimizer fingerprint and ordered selected values. Verify pristine FP32 Qwen2.5-Coder-0.5B-Instruct, then audit the 273,802 selected physical values and all frozen weights before and after generation. No adapter, training or interim checkpoint.

Reuse the [057 protocol](COG-EXP-057-protocol.md) environment, original tokenized inputs, order, extraction, tests, licenses and scoring. Pin its stock, shuffled-channel and trained-channel receipts in the [runner](../../scripts/ms8_compare65.py); stock uses the original [051](COG-EXP-051-protocol.md) FP32 receipt for the first two panels. No control inference. These previously observed panels are descriptive. The shuffled control is not a permutation of the scalar mask. Do not equate the CPU diagnostic with this setting or isolate an effect of selection independently of initialization and trainable count.

Seed 42, TF32 off, SDPA, greedy batch 16, one completion, no feedback. In order:

1. HumanEval, 164 tasks, cap 768. Primary directional criterion: strictly more passes than stock. Separately report gains, losses, shared successes and failures against all controls.
2. Two-file maintenance, 24 issues with two wordings, cap 1,024. Report public and full passes /48 and both full /24, separating format errors.
3. Single-function debugging, 24 tasks, cap 768. Report public and full passes, hidden failures, invalid format and changes in solved problems.

No pooled score or inference of broad superiority. Report regressions even if the primary count improves.

## Replay and stopping

With the same private parts and paths as [064](COG-EXP-064-protocol.md), run from the repository root:

```sh
python -m scripts.ms8_compare65 scalar >private.jsonl
python -m scripts.ms8_compare65 scalar --grade private.jsonl >receipt.json
```

Run generation on T4, grading locally after verified release using the pinned 051 assets and Wasmtime 51.0.0. Require 240 records, repeated isolated WASI verdicts and byte-identical independent replay. No native execution or publication of completions, benchmark text or checkpoints. One attempt including setup, release and verification within 60 minutes; reserve 1,000 seconds for cleanup and grading. Do not start without a full hour before 9:17 PM CST on 27 December 2026. On failure preserve evidence and defer without retries or partial scores.
