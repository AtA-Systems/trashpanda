# C completed the matched training pass from pretrained values

Owner: [COG-EXP-069](../../docs/research/record/COG-EXP-069.md)

C trained the same 273,802 existing Qwen2.5-Coder-0.5B-Instruct weights as A, but started from their stock values. All 273,802 differed from stock at step 26,614. The other 493,758,966 matched stock at every audited boundary. No adapter was added.

One FP32 pass, seed 42, AdamW learning rate 0.00001, weight decay 0.01, gradient norm cap 1. First-example loss was 0.3068524003 both before and after initialization. The first and last checkpoint intervals averaged 0.328964 and 0.282788. The full mean was 0.29656671, close to [A](COG-EXP-062-report.md). This is neither a convergence test nor evidence that the models generate the same programs.

One Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. On 28 December 2026, 8:06:22 AM–12:00:10 PM CST, allocation took 14,027.38 seconds, worker time 13,982.45 seconds and updates 13,159.23 seconds (2.02/s). Peak allocation 5.39 GiB. The campaign had 18,876.32 of 46,800 seconds left after release, including the charge for the separate failed 068 attempt.

[Training receipt](COG-EXP-069-c.json) · [Audit](../../docs/research/evidence/COG-EXP-069-evidence.md)
