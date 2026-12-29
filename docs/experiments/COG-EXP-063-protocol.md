# Intermediate checkpoint: local CPU function repairs

Owner: [COG-EXP-063](../research/record/COG-EXP-063.md)

## Scope

The user separately authorized CPU inference concurrent with [062](COG-EXP-062-protocol.md). No access to its running model, no GPU, no changes to the training process, deadline or selection. Read only the immutable step 18,432 snapshot (latest durable at request, 4:15 PM CST on 27 December 2026). This exploratory diagnostic does not replace the required final checkpoint or support early stopping.

Test the scalar snapshot first, then a new matched CPU stock control. Use all 24 previously observed [057 repairs](COG-EXP-057-protocol.md) in original order. No HumanEval or two-file score in this diagnostic. Report public and full counts, paired full gains and losses, exact text matches, caps, timing and failures. Compare CPU arms directly; 057 T4 results are context only. No optimization, retry or inference of broad capability.

## Reproduction

Use the [CPU runner](../../scripts/ms8_cpu63.py) with the stock model.safetensors and tokenizer/config files from Qwen2.5-Coder-0.5B-Instruct revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25` (Apache-2.0). The runner pins stock bytes, expanded parameters, inputs, four 062 shards and optimizer fingerprint `c452912d087930f10d0dd19a3eae4cf0cf53f3a3127505bde3834635ddaa752c`. Exact scalar replay requires the private checkpoint and qualified index mask. Restore values, not deltas. Memory-map BF16 source storage, expand matrices to FP32 on use, substitute FP32 values at the 273,802 selected positions before projection and split the tied vocabulary projection into 8,192-row chunks. Stock uses the same operations without edits.

PyTorch 2.15.0+cpu, Transformers 5.27.0, SDPA, one low-priority CPU thread, deterministic seed 42, left padding, batches of eight, greedy single-beam generation up to 768 tokens or EOS. Run `python -m scripts.ms8_cpu63 generate ARM PRIVATE --weights FILE --tokenizer DIR --checkpoint STEP_DIR --mask MASK_DIR` for scalar then stock. Omit the last two options for stock. Require tokenizer decode checks and byte-identical repeated `python -m scripts.ms8_cpu63 grade ARM PRIVATE` using Wasmtime 51.0.0 and the frozen 057 isolated guest, strict extraction and repeated public and hidden tests. Never execute generated code natively or publish raw generations.

One attempt per arm, 120 minutes maximum per arm including grading and no later than 9:00 PM CST on 27 December 2026. Protect the training controller first. On failure or resource conflict record the interruption, do not score a partial panel and stop. Verify, commit, push and report each arm before starting the next. Campaign ends at 9:17 PM CST.
