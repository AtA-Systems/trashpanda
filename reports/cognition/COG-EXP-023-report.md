# MMLU-Pro direct choice on a Tesla T4

Owner: [COG-EXP-023](../../docs/research/record/COG-EXP-023.md)

**Intact Instruct led Thinking by 300 correct answers.** Thinking outscored Instruct in math and business, but trailed in the other 12 subjects. The controls alone do not establish a benefit from exchanging blocks.

## Accuracy

Letters identify input, middle and output blocks in order: I = Qwen3-4B-Instruct-2507 and T = Qwen3-4B-Thinking-2507. We used zero examples, a common plain-text prompt and one forced answer choice. The [published panel](../../docs/research/evidence/COG-EXP-023-evidence.md#published-comparison-panel) uses five examples and different settings. Neighbors are numeric context, not head-to-head rankings.

| Combination | Correct | Published below | Published above |
| --- | --- | --- | --- |
| III | 5063/12032 (42.08%) | google/gemma-2-9b (41.03%) | Qwen/Qwen2.5-7B-Instruct (42.87%) |
| TTT | 4763/12032 (39.59%) | google/gemma-2-9b-it (38.75%) | google/gemma-2-9b (41.03%) |

## Paired comparisons

Wins and losses count questions only the first or only the second model got right. Ties include shared errors. Differences and 95% paired bootstrap intervals are in percentage points. These exploratory intervals describe variation across items, not repeated runs or selection across swaps.

| Comparison | Wins | Losses | Ties | Difference | 95% interval |
| --- | --- | --- | --- | --- | --- |
| TTT vs III | 810 | 1110 | 10112 | -2.49 | -3.21 to -1.79 |

## Resources

Times exclude provisioning and dataset download. Inference includes output logging. Peak GPU memory is PyTorch allocation, not total device usage. Different sessions can vary in speed.

| Combination | Parameters | Load (s) | Prepare (s) | Inference (s) | Peak GiB |
| --- | --- | --- | --- | --- | --- |
| III | 4,022,468,096 | 129.5 | 6.6 | 1366.0 | 7.81 |
| TTT | 4,022,468,096 | 143.7 | 7.8 | 1308.2 | 7.81 |

III ran 25 December 2026, 08:19–08:45 UTC, without restart. The Colab balance decreased by 0.52 units. All 12,032 IDs were present exactly once. The identical-weight reload check passed.

TTT ran 25 December 2026, 08:47–09:13 UTC. The identical-weight reload check passed. No restart; the balance decreased by 0.43 units.

## Correct by subject

| Subject | Questions | III | TTT |
| --- | --- | --- | --- |
| biology | 717 | 540 | 500 |
| business | 789 | 224 | 227 |
| chemistry | 1132 | 350 | 297 |
| computer science | 410 | 199 | 191 |
| economics | 844 | 486 | 468 |
| engineering | 969 | 382 | 316 |
| health | 818 | 427 | 411 |
| history | 381 | 170 | 159 |
| law | 1101 | 324 | 308 |
| math | 1351 | 411 | 434 |
| other | 924 | 391 | 385 |
| philosophy | 499 | 221 | 196 |
| physics | 1299 | 423 | 393 |
| psychology | 798 | 515 | 478 |

[Protocol](../../docs/experiments/COG-EXP-023-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-023-evidence.md#receipts)
