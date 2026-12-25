# MMLU-Pro direct choice on a Tesla T4

Owner: [COG-EXP-023](../../docs/research/record/COG-EXP-023.md)

**Intact Instruct answered 5,063 of 12,032 questions correctly.** This is a control, not evidence of an architectural gain. The model scored highest in biology (75.31%) and lowest in business (28.39%).

## Accuracy

Letters identify input, middle and output blocks in order: I = Qwen3-4B-Instruct-2507 and T = Qwen3-4B-Thinking-2507. We used zero examples, a common plain-text prompt and one forced answer choice. The [published panel](../../docs/research/evidence/COG-EXP-023-evidence.md#published-comparison-panel) uses five examples and different settings. Neighbors are numeric context, not head-to-head rankings.

| Combination | Correct | Published below | Published above |
| --- | --- | --- | --- |
| III | 5063/12032 (42.08%) | google/gemma-2-9b (41.03%) | Qwen/Qwen2.5-7B-Instruct (42.87%) |

## Resources

Times exclude provisioning and dataset download. Inference includes output logging. Peak GPU memory is PyTorch allocation, not total device usage. Different sessions can vary in speed.

| Combination | Parameters | Load (s) | Prepare (s) | Inference (s) | Peak GiB |
| --- | --- | --- | --- | --- | --- |
| III | 4,022,468,096 | 129.5 | 6.6 | 1366.0 | 7.81 |

III ran 25 December 2026, 08:19–08:45 UTC, without restart. The Colab balance decreased by 0.52 units. All 12,032 IDs were present exactly once. The identical-weight reload check passed.

## Correct by subject

| Subject | Questions | III |
| --- | --- | --- |
| biology | 717 | 540 |
| business | 789 | 224 |
| chemistry | 1132 | 350 |
| computer science | 410 | 199 |
| economics | 844 | 486 |
| engineering | 969 | 382 |
| health | 818 | 427 |
| history | 381 | 170 |
| law | 1101 | 324 |
| math | 1351 | 411 |
| other | 924 | 391 |
| philosophy | 499 | 221 |
| physics | 1299 | 423 |
| psychology | 798 | 515 |

[Protocol](../../docs/experiments/COG-EXP-023-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-023-evidence.md#receipts)
