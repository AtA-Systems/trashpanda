# The final scalar checkpoint improved HumanEval but not debugging

Owner: [COG-EXP-065](../../docs/research/record/COG-EXP-065.md)

The final checkpoint solved **seven more HumanEval tasks than stock (+4.27 percentage points)**. It did not add any single-function repairs over stock and lost one. No two-file response met the format requirement.

| FP32 T4 endpoint | HumanEval /164 | Public repairs /24 | Full repairs /24 | Two-file full /48 | Both wordings /24 |
|---|---:|---:|---:|---:|---:|
| Stock | 91 (55.49%) | 7 | 2 | 0 | 0 |
| Shuffled channels | 88 (53.66%) | 5 | 2 | 0 | 0 |
| Trained channels | 92 (56.10%) | 5 | 1 | 0 | 0 |
| Trained scalars | 98 (59.76%) | 5 | 1 | 0 | 0 |

Only the last row is new. The [057 controls](COG-EXP-057-report.md) used the same prompts, generation settings and grading. Both trained models used the same coding pass but differ in selection, initialization and number of weights changed.

## HumanEval

| Scalar relative to | Gained | Lost | Both pass | Both fail | Identical text |
|---|---:|---:|---:|---:|---:|
| Stock | 18 | 11 | 80 | 55 | 32 |
| Shuffled channels | 22 | 12 | 76 | 54 | 26 |
| Trained channels | 15 | 9 | 83 | 57 | 33 |

The scalar model had 58 assertion and eight runtime failures. The higher count meets the directional criterion, but 18 gains versus 11 losses gives a descriptive two-sided exact paired p = 0.265. The previously observed panel does not establish a reliable general advantage.

## Debugging and maintenance

All 24 single-function answers met the format rule. Nineteen failed public assertions. Four passed public checks but failed hidden assertions: `courier_tip`, `receipt_tail`, `config_pairs` and `archive_path`. For example, the configuration parser discarded text between equals signs instead of preserving everything after the first separator.

The only full repair was `cheapest_slot`, also solved by stock and shuffle. The scalar model used the correct minimum-price comparison. On `badge_label` it removed a trailing marker rather than a leading one, losing a stock success. It did not solve the channel-trained model's sole success, `retry_batches`. The [intermediate CPU comparison](COG-EXP-063-report.md) used a different stack and cannot isolate a training-duration effect.

Two-file maintenance: 0/48 public, 0/48 full, 0/24 paired. All 48 responses contained just two triple-backtick delimiters, insufficient for two complete fenced modules. None reached behavioral testing. This does not tell us how many would work under a different output contract.

## Resources

27 December 2026, 6:04–6:11 PM CST. One Tesla T4, FP32, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Load and audit 37.18 s. HumanEval 237.43 s, maintenance 20.62 s, single-function repairs 13.95 s. Peak allocated 2,709,633,024 bytes. No capped answers or retries.
