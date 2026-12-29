# AI2 ARC-Challenge transfer on a Tesla T4

Owner: [COG-EXP-024](../../docs/research/record/COG-EXP-024.md)

**TIT passed the registered transfer test.** It answered 25 more questions correctly than Thinking and 44 more than Instruct. Both paired lower bounds exceeded zero. The same combination led on [MMLU-Pro](COG-EXP-023-report.md), but not [AIME](COG-EXP-022-report.md). Both positive tests share the direct-choice prompt; neither establishes a free-generation advantage. This benchmark covers multiple-choice science, not ARC-AGI.

## Accuracy

I = Qwen3-4B-Instruct-2507; T = Qwen3-4B-Thinking-2507. Letters select input, middle and output blocks respectively. All runs use direct choice with no demonstrations. Published neighbors come from the [fixed comparison panel](../../docs/research/evidence/COG-EXP-024-evidence.md#published-comparison-panel); the source key and example count identify the evaluation. These are not matched trials.

| Combination | Correct | Published below | Published above |
| --- | --- | --- | --- |
| III | 1006/1172 (85.84%) | Mistral-Nemo 12B (84.8%, P, 10-shot) | Gemma 2 9B (87.6%, L, 0-shot) |
| TTT | 1025/1172 (87.46%) | Mistral-Nemo 12B (84.8%, P, 10-shot) | Gemma 2 9B (87.6%, L, 0-shot) |
| TIT | 1050/1172 (89.59%) | Mixtral 8x22B (88.7%, L, 0-shot) | Gemma 2 9B (89.8%, P, 10-shot) |

## Paired comparisons

Wins and losses count questions only the first or second model answered correctly. Differences and paired 95% bootstrap intervals are in percentage points.

| Comparison | Wins | Losses | Ties | Difference | 95% interval |
| --- | --- | --- | --- | --- | --- |
| TTT vs III | 64 | 45 | 1063 | +1.62 | −0.09 to +3.41 |
| TIT vs III | 63 | 19 | 1090 | +3.75 | +2.30 to +5.29 |
| TIT vs TTT | 43 | 18 | 1111 | +2.13 | +0.85 to +3.41 |

## Resources

Times exclude environment setup and dataset download. Inference includes logging. Peak allocation is measured by PyTorch. Each model has 4,022,468,096 parameters.

| Combination | Load (s) | Prepare (s) | Inference (s) | Peak GiB |
| --- | --- | --- | --- | --- |
| III | 135.4 | 0.3 | 40.1 | 7.70 |
| TTT | 123.1 | 0.3 | 39.2 | 7.70 |
| TIT | 189.9 | 0.5 | 37.4 | 7.70 |

III ran 25 December 2026, 12:18–12:21 UTC without restart. The native reload probe passed. No change was visible in the reported compute balance at release; this does not establish zero cost.

TTT ran 25 December 2026, 12:27–12:31 UTC without restart. The native reload probe passed. The reported balance again remained unchanged at release.

TIT ran 25 December 2026, 12:37–12:42 UTC without restart. The finite-logits probe passed. The reported balance remained unchanged at release. The hybrid took longer to assemble than either parent. Single-session timings do not demonstrate a speed advantage.

[Protocol](../../docs/experiments/COG-EXP-024-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-024-evidence.md#receipts)
