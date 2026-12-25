# NF4 memory and accuracy on ARC-Challenge

Owner: [COG-EXP-028](../../docs/research/record/COG-EXP-028.md)

**The 4B hybrid retained its advantage over both parents at NF4.** Both paired lower bounds exceeded zero. Relative to its own FP16 result, the hybrid lost 17 correct answers and 9.8% of scoring throughput while peak allocation fell from 7.70 to 3.75 GiB. This is a precision check on the same panel, not an independent replication.

Four-bit projection weights reduced peak allocation for intact Instruct by 51.4%, but cost 43 correct answers. Accuracy fell from 85.84% to 82.17%. Scoring throughput was 10.8% lower in this pair of sessions. This measures direct-choice science questions, not coding or decoding speed.

Thinking lost 14 correct answers (87.46% to 86.26%) at the same peak memory reduction. Its paired interval includes zero. Scoring throughput fell 11.1% in this comparison.

The quantized Qwen2.5-14B Base answered 45 more questions correctly than the FP16 Qwen3-4B hybrid, using 3.57 GiB more peak memory and scoring at 27.8% of its throughput. This comparison changes family, size and precision together. It does not measure a 14B quantization penalty.

The 14B Instruct retry completed on a fresh T4 within the original budget. It tied Base overall, but each parent solved 24 questions the other missed (descriptive comparison).

**The 14B hybrid did not clear the paired threshold.** It answered three more questions correctly than each parent. Both intervals include zero. Its score exceeds the FP16 4B hybrid by 4.10 points, but it took nearly four times as long to score the panel. The 14B family uses different donors; this is not a pure test of scaling.

## Accuracy

Q4 and Q14 denote model sizes, not precision. All rows use NF4 with FP16 exceptions. The [published panel](../../docs/research/evidence/COG-EXP-024-evidence.md#published-comparison-panel) provides context, not matched comparisons. Source keys and example counts distinguish protocols.

| Arm | Correct | Published below | Published above |
| --- | --- | --- | --- |
| Q4III | 963/1172 (82.17%) | Llama 3 8B (79.3%, O, 5-shot) | Llama 3.1 8B Instruct (83.1%, P, 10-shot) |
| Q4TTT | 1011/1172 (86.26%) | Mistral-Nemo 12B (84.8%, P, 10-shot) | Gemma 2 9B (87.6%, L, 0-shot) |
| Q4TIT | 1033/1172 (88.14%) | Gemma 2 9B (87.6%, L, 0-shot) | Mixtral 8x22B (88.7%, L, 0-shot) |
| Q14BBB | 1095/1172 (93.43%) | Gemini 1.5 Flash (92.8%, P, 10-shot) | GPT-4o mini (93.5%, P, 10-shot) |
| Q14III | 1095/1172 (93.43%) | Gemini 1.5 Flash (92.8%, P, 10-shot) | GPT-4o mini (93.5%, P, 10-shot) |
| Q14BIB | 1098/1172 (93.69%) | GPT-4o mini (93.5%, P, 10-shot) | Llama 3 70B (93.7%, O, 5-shot) |

## Paired differences

Unprefixed controls come from [FP16 evaluation](COG-EXP-024-report.md). Wins and losses count uniquely correct answers in each direction. Intervals are paired 95% bootstrap intervals in percentage points.

| Contrast | Wins | Losses | Ties | Difference | Interval |
| --- | --- | --- | --- | --- | --- |
| Q4III vs III | 34 | 77 | 1061 | −3.67 | −5.46 to −1.96 |
| Q4TTT vs TTT | 18 | 32 | 1122 | −1.19 | −2.39 to 0.00 |
| Q4TIT vs TIT | 16 | 33 | 1123 | −1.45 | −2.65 to −0.34 |
| Q4TIT vs Q4III | 100 | 30 | 1042 | +5.97 | +4.10 to +7.94 |
| Q4TIT vs Q4TTT | 49 | 27 | 1096 | +1.88 | +0.43 to +3.33 |
| Q14BBB vs TIT | 76 | 31 | 1065 | +3.84 | +2.13 to +5.63 |
| Q14III vs TIT | 73 | 28 | 1071 | +3.84 | +2.22 to +5.46 |
| Q14III vs Q14BBB | 24 | 24 | 1124 | 0.00 | −1.19 to +1.19 |
| Q14BIB vs TIT | 76 | 28 | 1068 | +4.10 | +2.47 to +5.80 |
| Q14BIB vs Q14BBB | 20 | 17 | 1135 | +0.26 | −0.77 to +1.28 |
| Q14BIB vs Q14III | 9 | 6 | 1157 | +0.26 | −0.43 to +0.94 |

## Resources

One Tesla T4 per run. Peak includes assembly. Inference includes logging and excludes loading and input preparation; tokens are unpadded input tokens. These are single runs, not repeated timing trials.

| Arm | Load s | Inference s | Peak GiB | Questions/s | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| Q4III | 96.03 | 44.93 | 3.75 | 26.09 | 1779.39 |
| Q4TTT | 109.22 | 44.13 | 3.75 | 26.56 | 1811.38 |
| Q4TIT | 212.25 | 41.43 | 3.75 | 28.29 | 1929.60 |
| Q14BBB | 364.02 | 134.51 | 11.28 | 8.71 | 594.33 |
| Q14III | 307.66 | 144.01 | 11.28 | 8.14 | 555.10 |
| Q14BIB | 590.68 | 147.01 | 11.28 | 7.97 | 543.77 |

[Protocol](../../docs/experiments/COG-EXP-028-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-028-evidence.md)

## Unscored attempts

Q14III attempt 1 stopped on 25 December 2026 at 15:43 UTC. A checkpoint shard download broke during model loading, before any predictions. The controller released the T4. No score or recoverable model state exists. Treat this as a transient transfer failure; a fresh attempt must use the same pinned revision, settings and original budget.
