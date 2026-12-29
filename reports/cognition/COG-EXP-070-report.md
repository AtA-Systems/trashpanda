# Keeping reclaimed weights at stock changed one completion and no pass decisions

Owner: [COG-EXP-070](../../docs/research/record/COG-EXP-070.md)

C retained the pretrained starting values where A started from zero. After matched training, the checkpoints were distinct but **the same tasks passed**. Only MBPP 160 had different output tokens; both failed an assertion. All 236 texts on the other panels matched A. This is a result for the reclaimed mask, not evidence that initialization never matters.

| Endpoint | MBPP /256 | HumanEval /164 | Repairs public /24 | Full /24 | Maintenance paired /24 |
|---|---:|---:|---:|---:|---:|
| Stock | 116 | 91 | 7 | 2 | 0 |
| A reclaimed, zero | 127 | 98 | 5 | 1 | 0 |
| B random, zero | 129 | 101 | 6 | 1 | 0 |
| C reclaimed, stock | 127 (49.61%) | 98 (59.76%) | 5 | 1 | 0 |

## Paired outcomes

| C against | Gains | Losses | Net | Both pass | Both fail | Identical outputs |
|---|---:|---:|---:|---:|---:|---:|
| MBPP stock | 25 | 14 | +11 | 102 | 115 | 10 |
| MBPP A | 0 | 0 | 0 | 127 | 129 | 255 |
| MBPP B | 4 | 6 | −2 | 123 | 123 | 114 |
| HumanEval stock | 18 | 11 | +7 | 80 | 55 | 32 |
| HumanEval A | 0 | 0 | 0 | 98 | 66 | 164 |
| HumanEval B | 9 | 12 | −3 | 89 | 54 | 83 |

Identity compares MBPP token lists and HumanEval decoded text. C retained 102/116 and 80/91 stock passes. MBPP failures: 104 assertion, 23 runtime, two format; two caps. HumanEval: 58 assertion and eight runtime failures. No other caps.

C solved only `cheapest_slot` and lost stock’s `badge_label`. Nineteen repairs failed public assertions. Four passed public but failed hidden checks: `courier_tip`, `receipt_tail`, `config_pairs`, `archive_path`. All 48 two-file responses failed format, preventing behavioral assessment. C versus B changes both location and initialization. One training order and previously observed panels limit generalization.

## Resources

One Tesla T4, 28 December 2026, 12:03:38–12:14:40 PM CST. Allocation 662.20 seconds; cumulative 28,585.87 of 46,800 seconds; remaining 18,214.13. Seed 42, greedy FP32, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Process loads 44.94 and 21.96 seconds. Generation seconds / tokens: MBPP 267.50 / 28,280; HumanEval 230.02 / 31,534; maintenance 19.49 / 2,800; repairs 13.00 / 2,509. Peak allocated 2,709,633,024 bytes.

[Audit and receipts](../../docs/research/evidence/COG-EXP-070-evidence.md)
