# D completed the matched pass at B’s random positions

Owner: [COG-EXP-071](../../docs/research/record/COG-EXP-071.md)

D trained 273,802 existing Qwen2.5-Coder-0.5B-Instruct weights from their original values, on the exact random mask used by [B](COG-EXP-066-report.md). At step 26,614, 273,801 differed from stock and one had returned to its original value. The remaining 493,758,966 frozen weights matched stock at every audited boundary.

One FP32 pass, seed 42, mask seed 6601, AdamW learning rate 0.00001, weight decay 0.01, gradient norm cap 1. The first loss remained 0.3068524003 after initialization. First and last checkpoint intervals averaged 0.327725 and 0.281195. Mean training loss was 0.29475841 versus B’s 0.2954546. This is not a generation score or a convergence test.

One Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. On 28 December 2026, 12:24:52–4:02:23 PM CST, allocation took 13,050.76 seconds, worker time 13,003.53 seconds and updates 12,200.85 seconds (2.18/s). Peak allocation 5.39 GiB. The shared ledger had 5,163.36 seconds left out of 46,800, including the failed 068 charge.

[Receipt](COG-EXP-071-d.json) · [Audit](../../docs/research/evidence/COG-EXP-071-evidence.md)
