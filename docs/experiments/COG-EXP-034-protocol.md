# Can one T4 serve a short request with a 30B coding model?

Owner: [COG-EXP-034](../research/record/COG-EXP-034.md)

## Scope and identity

This is a feasibility pilot, not a coding score or a Trashpanda hybrid. Test a third-party low-bit conversion of stock [Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/tree/b2cff646eb4bb1d68355c01b18ae02e7cf42d120). Its 48 blocks route each token to eight of 128 experts per block. All expert weights must still fit. Use only [mradermacher i1 IQ3_XXS](https://huggingface.co/mradermacher/Qwen3-Coder-30B-A3B-Instruct-i1-GGUF/tree/4234cd8b2fbbf28c29249f2174b5f3edf19e90e8), 11,849,329,696 bytes, SHA-256 `291ccf9b610e6b74348459b49f27ccc8037a3ffc49530ce52a5cbbcdb0993ecc`. The public Apache-2.0 model card and file hash do not establish the converter’s exact source revision, calibration data or fidelity. Do not redistribute the model.

Pin [llama.cpp b13712](https://github.com/ggml-org/llama.cpp/releases/tag/b13712), commit `0376b39f91ade6d482b3a863771cb18114c6fa9e`. The [runner](../../scripts/ms8_gguf.py) pins both Ubuntu x86-64 CUDA 12.8 release archives, byte counts and SHA-256 values, verifies before use and checks dependencies. No alternate runtime, model, CPU model offload or unified-memory oversubscription. No model-provided Python code. Run unprivileged with an authenticated loopback-only server. Never execute model output.

## Fixed test

One Tesla T4, one sequence, context capacity 2,048, batch 128, microbatch 64, FP16 keys and values, flash attention on. Require explicit CUDA0 placement including the input embedding. Request one short English number sequence using the exact single-user message and ChatML framing in the runner. Greedy, seed 42, at most 16 new tokens. No retry based on text quality. No benchmark tasks. Count at most one hour from the original start, including recovery and release, never after 26 December 2026 15:17 UTC. At most three backed-off retries for transient infrastructure failure before inference; verify release and publish failures separately. A completed request is not repeated even if evidence is insufficient. Stop on incompatibility, allocation failure, or unverifiable placement; changes require separate registration.

## Interpretation

Distinguish archive and ABI readiness, loader placement, completed generation and scheduler validation. Require a CUDA-only inventory of expected weights and KV, including packed experts, plus traced prefill and single-token decode with CUDA graph assignments for embedding lookup, attention, expert operations, KV writes and output projection. A layer count alone is insufficient. Record software and hardware, sampled peak device use, server high-water host memory, timing, input and output counts and trace digest if available. Keep logs and any server secrets private. Do not treat host-side tokenization, sampling, control or file staging as model offload. GPU scheduler assignments are not physical residency proof: absent a profiler or copy trace, report residency as unverified. The short request cannot establish long-context fit, throughput at scale, tokenizer parity on programming tasks or engineering utility. A strict log-parser rejection is not itself evidence of CPU fallback or insufficient memory.

## Replay

On Linux x86-64 with Python 3.13, NVIDIA driver branch 580 or newer (runner requirement, not the minimum for CUDA 12.8), one otherwise unused T4 with at least 14,000 MiB free before loading and at least 20 GiB free on the working filesystem, use a new private directory under an existing writable parent. The runner downloads public pinned artifacts and removes its temporary runtime on exit.

```sh
python -m pytest -q tests/test_ms8_gguf.py
python -I scripts/ms8_gguf.py --run runs/gguf-private
```
