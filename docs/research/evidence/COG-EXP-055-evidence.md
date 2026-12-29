# One-pass specialization checkpoint evidence

Owner: [COG-EXP-055](../record/COG-EXP-055.md)

[Protocol](../../experiments/COG-EXP-055-protocol.md) · [Report](../../../reports/cognition/COG-EXP-055-report.md)

## Refined

[Receipt](../../../reports/cognition/COG-EXP-055-refined.json), source `41d4c24`, 26 December 2026, 1:34:04–1:37:41 PM CST through release. One Tesla T4, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. One attempt. Noninteractive checkpoint probe passed. No sessions and zero assignments after release.

Verified archived sources and eight durable shard digests. CPU reconstruction reproduced state digests for 64 and 256, both histories and the pinned token-length sequence (65,658 positions, 17,539 supervised tokens at 256). Initial reference losses matched 052 stock exactly. The worker checked zero-edit identity, physical writes in all 66 selected slices across 22 layers, frozen parameter identity, and exact state and probe recovery at each boundary. Both generations are retained independently of diagnostic results.

## Matched random

[Receipt](../../../reports/cognition/COG-EXP-055-matched.json), source `4ec3e2b`, 26 December 2026, 1:39:14–1:42:56 PM CST through release. One attempt, one Tesla T4, same seed and runtime versions. Storage probe passed, release and zero assignments confirmed. Verified both four-shard generations against durable receipts, recomputed both state digests, checked training histories and token counts, all 66 edited slices, and matched stock NLL and frozen identity to refined. Compared all 12 paired issue means at each checkpoint.

## Original target

[Receipt](../../../reports/cognition/COG-EXP-055-target.json), source `8f8399a`, 26 December 2026, 1:48:31–1:52:17 PM CST through release. One attempt, one Tesla T4, same seed and runtime versions. Storage probe passed; release, no sessions and zero assignments confirmed. CPU verification matched all eight archived shards to durable receipts, reconstructed both optimizer state digests and checked the two histories, token lengths and 72 changed slices. Frozen identity and initial stock measurements matched both earlier arms. Compared issue means after averaging the two leads.

## Uniform random

[Receipt](../../../reports/cognition/COG-EXP-055-random.json), source `0215547`, 26 December 2026, 1:54:29–1:58:18 PM CST through release. One attempt, one Tesla T4, same seed and runtime versions. Noninteractive storage probe passed; release, no sessions and zero assignments verified. Checked eight durable component digests, reconstructed both optimizer states, checked history and token lengths, all 72 changed slices, and identical frozen identity and stock probe measurements across the four direct arms. Compared the 12 paired issue means against each prior arm at both steps.

## LoRA

[Receipt](../../../reports/cognition/COG-EXP-055-lora.json), source `b4d0265`, 26 December 2026, 1:59:40–2:03:34 PM CST through release. One attempt, one Tesla T4, same seed and versions. Noninteractive storage probe passed; no sessions and zero assignments confirmed. CPU verification reconstructed both optimizer digests from eight durable shards, checked all 144 trainable tensors, histories and ordered lengths, and confirmed identical base fingerprint and stock measurements across all five arms. Both checkpoints were compared with all four direct arms on 12 issue means.
