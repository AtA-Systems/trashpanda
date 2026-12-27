# Final scalar checkpoint on sanitized MBPP

Owner: [COG-EXP-064](../research/record/COG-EXP-064.md)

## Frozen comparison

Use only the 256 test IDs, order, pinned Google Research data and exclusions of [061](COG-EXP-061-protocol.md), including exclusion of 123. These problems were held out during mask search but have since been observed. No fresh-confirmation claim. Reuse [stock](../../reports/cognition/COG-EXP-061-stock.json) and [masked](../../reports/cognition/COG-EXP-061-masked.json) unchanged (116 passes and identical outputs); no development inference, checkpoint choice or feedback. Both control receipts and prompt hashes must match the 061 evidence.

Restore only step 26,614 from the [062 receipt](../../reports/cognition/COG-EXP-062-scalar.json). Check four original part digests, optimizer fingerprint, index and ordered FP32 bytes. Load pristine pinned Qwen2.5-Coder-0.5B-Instruct FP32, verify stock identity, overwrite just the 273,802 selected scalars. Audit physical values and frozen identity before and after generation. Same Tesla T4 runtime pins as 061, deterministic seed 42, greedy batch eight, cap 512, unchanged prompt, input, extraction and repeated isolated WASI tests. No native execution.

Primary success requires at least one gain and zero lost passes. Also publish net change, both-pass and both-fail counts, individual flips, exact token sequences, verdict categories, caps, throughput and memory. Compare ordered task IDs and token hashes, not just totals. Descriptive only: no inference of statistical superiority, full repository ability or convergence.

## Replay

From the repository root with the [061 mask](COG-EXP-061-protocol.md) and the private [062](COG-EXP-062-protocol.md) final parts at `runs/tp8-train-062/scalar/26614/part{0,1,2,3}.pt`, follow 061 setup. The hashes alone cannot restore the weights. Prepare and grade locally with PyArrow 27.0.0 and Wasmtime 51.0.0; send only model inputs, code, receipts, mask and checkpoint parts for generation.

```sh
python -m scripts.ms8_eval64 prepare scalar prompts.json
python -m scripts.ms8_eval64 generate scalar prompts.json --mask runs/tp8-search60/16 >private.jsonl
python -m scripts.ms8_eval64 grade scalar private.jsonl >receipt.json
```

One new T4 attempt, 35 minutes total through release and grading, ending no later than 9:17 PM CST on 27 December 2026. Reserve 1,000 seconds after the remote command for cleanup and grading. Require verified zero assignments, independent tokenizer decoding and byte-identical grading replay before publication. Any failed gate: preserve and defer without retry or partial scores.
