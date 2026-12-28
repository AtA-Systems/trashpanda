# Random locations matched or exceeded the reclaimed mask on these panels

Owner: [COG-EXP-067](../../docs/research/record/COG-EXP-067.md)

B used the same number of weights per matrix, training order, seed and zero initialization as A, but sampled different locations. The reclaimed mask had no observed advantage after this pass. The small differences between A and B do not establish that random locations are generally better or equivalent.

| Endpoint | MBPP /256 | HumanEval /164 | Repairs public /24 | Full /24 | Two-file both /24 |
|---|---:|---:|---:|---:|---:|
| Stock | 116 | 91 | 7 | 2 | 0 |
| A reclaimed, zero | 127 | 98 | 5 | 1 | 0 |
| B random, zero | 129 (50.39%) | 101 (61.59%) | 6 | 1 | 0 |

## Paired execution

| B against | Gains | Losses | Net | Both pass | Both fail | Identical outputs |
|---|---:|---:|---:|---:|---:|---:|
| MBPP stock | 28 | 15 | +13 | 101 | 112 | 9 |
| MBPP A | 6 | 4 | +2 | 123 | 123 | 114 |
| HumanEval stock | 19 | 9 | +10 | 82 | 54 | 25 |
| HumanEval A | 12 | 9 | +3 | 89 | 54 | 83 |

Identity means equal token lists on MBPP and equal decoded texts on HumanEval. B retained 101/116 and 82/91 stock passes respectively. MBPP had 102 assertion, 24 runtime and one format failure, with one capped answer. HumanEval had 55 assertion failures, seven runtime errors and one timeout. No other caps.

Both trained endpoints solved only `cheapest_slot`, losing stock’s `badge_label`. B failed 18 public assertions; five public passes failed hidden checks, including `stock_snapshot`, the additional public success over A. All 48 maintenance responses failed formatting, giving 0/48 public and full, 0/24 paired. Behavioral maintenance ability remains unresolved.

This compares one random draw with one selected mask, on previously observed panels. Both started from zero, but the initial effect of removing B’s weights is unmeasured. The result cannot establish that random removal is safe, nor isolate recovery from training gains.

## Resources

One Tesla T4, 27 December 2026, 11:14:35–11:25:34 PM CST. Allocation 659.74 s, cumulative 13,811.61 s, remaining 32,988.39 s. Seed 42, FP32, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Separate process loads 40.11 and 20.80 s. Generation seconds / tokens: MBPP 251.43 / 28,053; HumanEval 235.87 / 31,916; maintenance 33.84 / 3,065; debugging 12.51 / 2,491. Peak allocated 2,709,633,024 bytes.
