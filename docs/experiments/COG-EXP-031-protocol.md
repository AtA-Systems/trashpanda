# Does a larger coding model improve two-module maintenance on one T4?

Owner: [COG-EXP-031](../research/record/COG-EXP-031.md)

## Fixed deployment alternatives

Run in order, one T4 at a time, no CPU model inference or offload. Allow 90 minutes per arm including loading, grading and recovery from its original start, never beyond 26 December 2026 15:17 UTC. No scores for partial panels. Preserve failed attempts separately. Up to three backed-off transient retries within the same budget; do not repeat completed generations or retry memory or compatibility failures unchanged.

- C14: stock Qwen/Qwen2.5-Coder-14B-Instruct `aedcc2d42b622764e023cf882b6652e646b95671`.
- I14: stock Qwen/Qwen2.5-14B-Instruct `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`.
- ICI: Trashpanda hybrid, I14 with entire blocks 12 through 35 inclusive replaced by C14, including norms and biases. Keep I14 embeddings, outer blocks, final norm and untied head.
- SVD: same hybrid but replace the 24 middle MLP down projections with two serial, bias-free factors each. No additional training or selection by outcome.

Use [NF4 assembly](../../scripts/ms8_nf4.py) for all arms: 14,770,033,664 logical parameters before factorization, 336 projections quantized with bitsandbytes 0.49.2, FP16 arithmetic and non-projection weights, no double quantization. Use each shell’s native chat template. Compare hashes of all initial rendered prompt token sequences; if they differ, interpret as deployment alternatives only. Feedback histories may differ by construction.

## Factorization

Use [rank 3072](../../scripts/ms8_svd.py) for each original unquantized 5120 × 13824 coder matrix W. Compute the leading left singular subspace via FP32 symmetric eigendecomposition of W Wᵀ one matrix at a time on T4. Apply Σᵣ⁻¹ᐟ² Uᵣᵀ W followed by Uᵣ Σᵣ¹ᐟ², zeroing null directions. Quantize factors separately to NF4. No full reconstruction during generation. This avoids a full right singular basis but squares the condition number; weak directions can be inaccurate. Record retained squared spectrum before quantization, not a guarantee about quantized reconstruction or behavior. Compare SVD against ICI as a compound intervention (truncation plus changed quantization), not an isolated rank effect. Measure relative Frobenius reconstruction error against W in 128-row FP32 tiles before and after dequantizing the two NF4 factors. This is a weight diagnostic, not a simulation of FP16 activation arithmetic. Report logical savings separately from actual allocations.

## Evaluation and interpretation

Reuse the [paired maintenance protocol](COG-EXP-030-protocol.md) unchanged for cases, order, prompting, extraction, grading, examples and repair: 12 paired issues, direct and negative lead, greedy seed 42, batches of four, cap 1,024 per response, one category-only follow-up for public failures, hidden checks only in isolated WASI. Primary outcome is final full passes per wording; also report all first and repair outcomes from that protocol. Compare exact issue-level changes versus each intact parent for ICI and versus ICI for SVD. Compare C14 with the earlier C7 descriptively. These are previously inspected tasks, not fresh confirmation, independent paraphrases or a frontier comparison. Do not use them to tune parameters. No external panel.

Record the deployment JSON from stderr, device and environment, load time including assembly, generation-phase peak allocated bytes from the footer, resident bytes before generation, and maximum across assembly, transformation and generation. Report generated tokens including EOS over elapsed seconds including public checks and repairs, not pure decoding speed. Verify sanitized recounts and transcript digests before publication.

## Replay

Use the [original dependencies](COG-EXP-029-protocol.md), including Wasmtime 51.0.0 during inference and grading, and bitsandbytes 0.49.2. Keep transcripts private. Substitute each registered arm for C14.

```sh
python -m scripts.ms8_wasi setup
python -m pytest -q tests/test_ms8_{large,svd,nf4,cases,repair}.py
python -m scripts.ms8_large --arm C14 > runs/C14.private.jsonl 2> runs/C14.stderr
python -m scripts.ms8_large --grade runs/C14.private.jsonl > runs/C14.jsonl
python -m scripts.ms8_large --score runs/C14.jsonl
```
