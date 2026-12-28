# Starting from zero helped on one random mask but not on reclaimed positions

Owner: [COG-EXP-072](../../docs/research/record/COG-EXP-072.md)

The same random locations produced the highest and lowest generation scores among the four trained endpoints. With zero initialization, random selection beat reclaimed selection by two MBPP and three HumanEval tasks. With the original pretrained values, random selection trailed by three and five. No location strategy won at both starts.

## Matched results

All four trained 273,802 existing MLP weights in Qwen2.5-Coder-0.5B-Instruct, with the same count per matrix, one ordered pass over 26,614 examples and seed 42. B and D used the same draw (6601). A and C used coordinates whose removal had preserved greedy MBPP outputs. Only step 26,614 was scored. See the [design](../../docs/experiments/COG-EXP-066-protocol.md).

| Endpoint | MBPP /256 | HumanEval /164 | Public repairs /24 | Full /24 | Paired maintenance /24 |
|---|---:|---:|---:|---:|---:|
| Stock | 116 (45.31%) | 91 (55.49%) | 7 | 2 | 0 |
| [A reclaimed, zero](COG-EXP-064-report.md) | 127 (49.61%) | 98 (59.76%) | 5 | 1 | 0 |
| [B random, zero](COG-EXP-067-report.md) | 129 (50.39%) | 101 (61.59%) | 6 | 1 | 0 |
| [C reclaimed, stock](COG-EXP-070-report.md) | 127 (49.61%) | 98 (59.76%) | 5 | 1 | 0 |
| D random, stock | 124 (48.44%) | 93 (56.71%) | 6 | 1 | 0 |

### Paired evidence

Each row counts gains and losses for the first endpoint relative to the second. Identity means equal MBPP token sequences or equal HumanEval texts. A’s other panels are in [065](COG-EXP-065-report.md).

| MBPP | Gains | Losses | Net | Both pass | Both fail | Identical |
|---|---:|---:|---:|---:|---:|---:|
| A vs stock | 25 | 14 | +11 | 102 | 115 | 10 |
| B vs stock | 28 | 15 | +13 | 101 | 112 | 9 |
| C vs stock | 25 | 14 | +11 | 102 | 115 | 10 |
| D vs stock | 25 | 17 | +8 | 99 | 115 | 10 |
| B vs A | 6 | 4 | +2 | 123 | 123 | 114 |
| D vs C | 3 | 6 | −3 | 121 | 126 | 155 |
| A vs C | 0 | 0 | 0 | 127 | 129 | 255 |
| B vs D | 7 | 2 | +5 | 122 | 125 | 144 |
| D vs A | 3 | 6 | −3 | 121 | 126 | 156 |
| C vs B | 4 | 6 | −2 | 123 | 123 | 114 |

| HumanEval | Gains | Losses | Net | Both pass | Both fail | Identical |
|---|---:|---:|---:|---:|---:|---:|
| A vs stock | 18 | 11 | +7 | 80 | 55 | 32 |
| B vs stock | 19 | 9 | +10 | 82 | 54 | 25 |
| C vs stock | 18 | 11 | +7 | 80 | 55 | 32 |
| D vs stock | 14 | 12 | +2 | 79 | 59 | 30 |
| B vs A | 12 | 9 | +3 | 89 | 54 | 83 |
| D vs C | 5 | 10 | −5 | 88 | 61 | 91 |
| A vs C | 0 | 0 | 0 | 98 | 66 | 164 |
| B vs D | 9 | 1 | +8 | 92 | 62 | 103 |
| D vs A | 5 | 10 | −5 | 88 | 61 | 91 |
| C vs B | 9 | 12 | −3 | 89 | 54 | 83 |

All four gained the same 24 MBPP and 12 HumanEval tasks over stock and lost the same 11 and five, respectively, in addition to endpoint-specific changes. D retained 99/116 and 79/91 stock passes. B versus D had only nine and ten discordant pairs. Exploratory two-sided exact binomial probabilities under equally likely directions are 0.180 and 0.0215, respectively, unadjusted for multiple comparisons. These describe task-level flips, not replication across masks or seeds.

**Why might the starts differ?** The root mean square of the original selected values was 0.00003256 on reclaimed positions and 0.01966 on random ones. Zeroing therefore made a roughly 604-fold larger change in weight-space norm on the random mask, despite identical counts. This does not measure behavioral damage or explain the score differences. A and C differed on one MBPP output and no other texts. B and D differed on 112 MBPP sequences and 61 HumanEval texts. No untrained random-zero control was measured.

### Failures and scope

D had 109 MBPP assertion failures, 22 runtime errors and one format failure; one answer hit the cap. HumanEval had 63 assertion failures and eight runtime errors. No other answers were capped. For repairs, D failed 17 public assertions and had one public runtime error. Five public passes failed hidden assertions: `courier_tip`, `receipt_tail`, `stock_snapshot`, `config_pairs`, `archive_path`. All four trained models solved only `cheapest_slot`, losing stock’s `badge_label`. Every trained endpoint failed the required format on all 48 two-file responses. This prevents a behavioral maintenance comparison.

The [Multiple Ticket Hypothesis](https://arxiv.org/abs/2602.01599) reports competitive random sparse adaptation in reinforcement learning. [Super-Tuning](https://arxiv.org/abs/2607.09287) compares sparse selection methods with a zero-initialized update, retaining the base weights. Neither directly tests resetting these pretrained weights before supervised code training. Our single draw, one training order, reused benchmarks and noncontemporaneous A limit inference. No general superiority, safe random deletion or independent confirmation follows.

## Resources and closure

D inference used one Tesla T4 on 28 December 2026, 4:06:01–4:16:54 PM CST, seed 42, FP32, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Loads took 36.45 and 21.30 seconds. Generation seconds / tokens: MBPP 262.04 / 28,353; HumanEval 222.37 / 31,522; maintenance 26.00 / 2,851; repairs 14.23 / 2,549. Peak allocated 2,709,633,024 bytes.

Final allocation 653.38 seconds. Across 066–072, including the failed 068 startup, the campaign consumed 42,290.02 of 46,800 T4 seconds. A was reused, not charged. Confirmed release and zero assignments. No additional work scheduled under this allocation.

[Audit, paired IDs and receipts](../../docs/research/evidence/COG-EXP-072-evidence.md)
