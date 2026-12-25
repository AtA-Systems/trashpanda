# NF4 memory and accuracy on ARC-Challenge

Owner: [COG-EXP-028](../../docs/research/record/COG-EXP-028.md)

**Four-bit projection weights reduced peak allocation for intact Instruct by 51.4%, but cost 43 correct answers.** Accuracy fell from 85.84% to 82.17%. Scoring throughput was 10.8% lower in this pair of sessions. This measures direct-choice science questions, not coding or decoding speed.

Thinking lost 14 correct answers (87.46% to 86.26%) at the same peak memory reduction. Its paired interval includes zero. Scoring throughput fell 11.1% in this comparison.

## Accuracy

Q4 and Q14 denote model sizes, not precision. All rows use NF4 with FP16 exceptions. The [published panel](../../docs/research/evidence/COG-EXP-024-evidence.md#published-comparison-panel) provides context, not matched comparisons. Source keys and example counts distinguish protocols.

| Arm | Correct | Published below | Published above |
| --- | --- | --- | --- |
| Q4III | 963/1172 (82.17%) | Llama 3 8B (79.3%, O, 5-shot) | Llama 3.1 8B Instruct (83.1%, P, 10-shot) |
| Q4TTT | 1011/1172 (86.26%) | Mistral-Nemo 12B (84.8%, P, 10-shot) | Gemma 2 9B (87.6%, L, 0-shot) |

## Paired differences

Unprefixed controls come from [FP16 evaluation](COG-EXP-024-report.md). Wins and losses count uniquely correct answers in each direction. Intervals are paired 95% bootstrap intervals in percentage points.

| Contrast | Wins | Losses | Ties | Difference | Interval |
| --- | --- | --- | --- | --- | --- |
| Q4III vs III | 34 | 77 | 1061 | −3.67 | −5.46 to −1.96 |
| Q4TTT vs TTT | 18 | 32 | 1122 | −1.19 | −2.39 to 0.00 |

## Resources

One Tesla T4 per run. Peak includes assembly. Inference includes logging and excludes loading and input preparation; tokens are unpadded input tokens. These are single runs, not repeated timing trials.

| Arm | Load s | Inference s | Peak GiB | Questions/s | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| Q4III | 96.03 | 44.93 | 3.75 | 26.09 | 1779.39 |
| Q4TTT | 109.22 | 44.13 | 3.75 | 26.56 | 1811.38 |

[Protocol](../../docs/experiments/COG-EXP-028-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-028-evidence.md)
