# One pass on 273,802 scalar coordinates

Owner: [COG-EXP-062](../../docs/research/record/COG-EXP-062.md)

On 27 December 2026, 1:37:03–5:18:46 PM CST, one Tesla T4 completed 26,614 distinct updates from the fixed zero initialization. All 273,802 scalars were nonzero at the final step. All 493,758,966 other values matched pristine stock at every checkpoint. All 72 projection matrices participated. No restart, selection or change to training during the separate read-only CPU diagnostic.

Seed 42, FP32, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. Controller through release: 13,302.26 s. Worker: 13,246.66 s; updates: 12,478.14 s (2.13 updates/s, 386 supervised tokens per update-second). Peak allocated memory 5.39 GiB.

## Training diagnostics only

| Same ordered corpus | [056](COG-EXP-056-report.md) | 062 |
|---|---:|---:|
| Trainable coordinates | 2,903,040 | 273,802 |
| First 1,024 mean | 0.31514 | 0.32896 |
| Last 1,014 mean | 0.26181 | 0.28279 |
| Full-pass mean | 0.27612 | 0.29657 |

First stock loss 0.3068524003; masked loss 0.3068464696 before and after installing hooks and at the first update. Means describe per-example training cross entropy, not code correctness. Different initial values, selection, capacity and gradient gathering prevent attributing differences to any one factor. One pass was a recipe choice, not a convergence test.
