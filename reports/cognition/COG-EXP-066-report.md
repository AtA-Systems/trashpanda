# B completed the random-zero pass

Owner: [COG-EXP-066](../../docs/research/record/COG-EXP-066.md)

The matrix-matched random draw (seed 6601) completed all 26,614 updates from zero with training seed 42. All 273,802 selected values were nonzero at the end, all 72 matrices participated, and the remaining 493,758,966 parameters matched pristine stock at every boundary. No restart or checkpoint selection.

On 27 December 2026, 7:28:18–11:07:30 PM CST, one Tesla T4 consumed 13,151.87 allocation seconds. Worker 13,103.42 s, updates 12,246.63 s (2.17/s), peak allocation 5.39 GiB. FP32, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Remaining shared budget after release: 33,648.13 seconds.

| Training diagnostic | [A](COG-EXP-062-report.md) | B |
|---|---:|---:|
| First example after zeroing | 0.306846 | 0.308337 |
| First 1,024 mean | 0.32896 | 0.32851 |
| Last 1,014 mean | 0.28279 | 0.28183 |
| Full pass mean | 0.29657 | 0.29545 |

These are training cross entropies, not capability scores. No assumption that zeroing B preserved stock outputs. This comparison does not separate initial damage from subsequent learning.
