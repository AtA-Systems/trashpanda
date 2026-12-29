# 30B coding model: T4 placement remains untested

Owner: [COG-EXP-034](../../docs/research/record/COG-EXP-034.md) · [Protocol](../../docs/experiments/COG-EXP-034-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-034-evidence.md)

**The worker could not query the GPU.** The launcher detected a Tesla T4, but the isolated worker’s first NVIDIA management query exited with code 12. The pilot stopped before downloading llama.cpp or the IQ3_XXS conversion of Qwen3-Coder-30B-A3B-Instruct. No weights were loaded, no request ran and no peak model memory or engineering score exists.

[NVIDIA’s return codes](https://docs.nvidia.com/deploy/nvidia-smi/index.html#return-value) associate 12 with an unavailable NVML shared library. The worker used a clean environment without a driver library search path. The launcher and worker differed in other respects too, including query fields. The failed process did not retain its diagnostic stdout, so the exact library location and cause are unconfirmed. A follow-up should compare the same query with and without explicitly approved driver paths while retaining unprivileged execution.

This is an environment failure, not evidence that a 30B model fits or exceeds a T4. The 11.04 GiB artifact size excludes runtime memory, caches and work buffers.
