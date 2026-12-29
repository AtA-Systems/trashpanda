# The scalar editor rejected C before training

Owner: [COG-EXP-068](../../docs/research/record/COG-EXP-068.md)

**No model result.** The single attempt failed before the first optimizer update. There is no checkpoint or benchmark score for C. D was not launched.

C called for the original pretrained values at the same 273,802 positions as A. The runner restored those values after the scratch audit, then called the editor used for A and B. That editor explicitly rejects any nonzero initial master weight. The preflight checked the original value digest but did not construct the editor with those values. This was an integration error, not evidence against pretrained initialization.

The [B comparison](COG-EXP-067-report.md) remains valid for zero initialization. It cannot answer whether retaining the original values changes the relative performance of the two masks. D would encounter the same guard under the unchanged runner.

One Tesla T4, seed 42, FP32, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6. On 27 December 2026, 11:35:08–11:36:32 PM CST, the attempt consumed 84.68 allocation seconds. Total charged across B training, B evaluation and C startup: 13,896.29 of 46,800 seconds. Unused: 32,903.71 seconds. No retry, checkpoint recovery or further allocation.
