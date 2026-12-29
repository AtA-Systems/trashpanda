# Stock MBPP development results

Owner: [COG-EXP-058](../../docs/research/record/COG-EXP-058.md)

[Protocol](../../docs/experiments/COG-EXP-058-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-058-evidence.md) · [Task receipt](COG-EXP-058-stock.json)

Unmodified Qwen2.5-Coder-0.5B-Instruct in FP32 passed **49 of 120 tasks (40.83%)** on the sanitized MBPP train split, used here for development. The remaining 71 outcomes were 56 assertion failures, 13 runtime errors, one format failure and one timeout. One generation reached the 512-token limit.

The single T4 generated 12,067 completion tokens in 138.22 seconds (87.30 tokens/s in aggregate). Loading and stock checks took 34.19 seconds. Peak PyTorch allocation was 2.04 GiB.

The mixed outcomes meet the baseline gate. The trace preserves all 120 ordered completions, not just passing ones: a later mask that trades one solve for another would not preserve the original behavior. This is a short-function development benchmark, not a held-out score or evidence that any weight is removable. No weights changed and no model ran on the test split.
