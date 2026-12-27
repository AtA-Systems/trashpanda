# Final scalar training gained 25 MBPP passes and lost 14

Owner: [COG-EXP-064](../../docs/research/record/COG-EXP-064.md)

The final checkpoint solved **11 more problems overall (+4.30 percentage points)**. It did not preserve all existing solutions. Unlike zeroing, training changed the generated sequence on 246 of 256 problems.

| Model | Passes | Rate | Generated tokens | Caps |
|---|---:|---:|---:|---:|
| Stock (061) | 116 | 45.31% | 22,977 | 1 |
| Zeroed (061) | 116 | 45.31% | 22,977 | 1 |
| Trained (062 step 26,614) | 127 | 49.61% | 28,274 | 2 |

Both [original controls](COG-EXP-061-report.md) had identical outputs. Against either, 102 passed both (87.93% of earlier passes retained), 25 became passes, 14 became failures and 115 failed both. Of the gains, 22 previously failed assertions and three had runtime errors. Nine losses failed assertions and five had runtime errors. Across the entire trained panel: 104 assertion failures, 23 runtime failures, two format failures, no timeouts. Ten token sequences and ten decoded texts were identical.

## What changed

- On task 98 stock described multiplication but used addition. The trained version actually multiplied the numbers before dividing, and passed.
- On task 70 the trained answer changed the capitalization of one reference to the argument. Python consequently tried to index a built-in function instead of the supplied list. Stock passed; trained failed at runtime.

These are examples from static inspection after grading, not new tests. The same panel was previously observed. A descriptive two-sided exact paired test on 25 vs 14 discordances gives p = 0.108; this small advantage does not establish a general improvement. Supplied tests can miss errors. Nothing here determines optimal training duration, the effect of zero initialization alone, or repository-level ability.

## Resource use

27 December 2026, 5:30–5:36 PM CST. One Tesla T4, FP32, seed 42, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Loading and verification 38.24 s, generation 252.60 s (111.93 aggregate tokens/s), peak allocated 2,174,618,624 bytes. No retry or model rerun.
