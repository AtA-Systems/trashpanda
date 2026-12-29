# Stock MBPP development trace

Owner: [COG-EXP-058](../research/record/COG-EXP-058.md)

## Scope

Collect exactly one stock FP32 trace for the proposed same-seed cumulative zeroing search. No edits, optimization, inference on the test split or search in this study. Greedy generation rather than a score alone provides the answer prefixes needed for fast candidate screening. A separate protocol must freeze search and verification before trying any deletion. An unchanged pass count is not sufficient: retain the original per-task outcomes. A development result is not a generalization result.

## Inputs

Use the sanitized [Mostly Basic Python Problems](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c) by Austin et al., Google Research, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [adapter](../../scripts/ms8_mbpp.py) pins the Parquet hashes. In upstream train order, use all 120 descriptions and append the reference interface signatures plus the fixed instruction. Do not provide function bodies, tests or examples beyond the description. Do not publish private inputs or generations.

The pre-inference WASI fixture audit passed all 120 train references and 256/257 test references. Test ID 123 timed out; exclude it from any later runnable test subset before seeing model results. Test IDs 71 and 141 share a normalized stem. No shared train/test IDs or exact normalized HumanEval stem matches were detected. These checks cannot rule out semantic duplication or pretraining exposure. The held-out model results must never guide search. This measures short Python implementation, not repository maintenance.

## Execution

Use [the baseline runner](../../scripts/ms8_baseline58.py) with [trace generation](../../scripts/ms8_trace58.py). On the controller run `python -m scripts.ms8_baseline58 prepare DEV.json` using PyArrow 27.0.0. The compact ordered prompt SHA-256 must be `e8941447f6e387a30bb7043c87cb41cfa0c3501a3c596daf9e72c556151b76cd`; the templated token ID digest must be `57d300b290b803fb72dc9922f8ba6fae54b101debb269b9f28dee1daf31b6db8`.

Use one Tesla T4 and the [051 stock FP32 loader](../../scripts/ms8_small.py), Qwen2.5-Coder-0.5B-Instruct (Apache-2.0) revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. Require the 056 stock parameter fingerprint. PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6, Accelerate 1.16.0, bitsandbytes 0.49.2, SDPA, deterministic algorithms, no TF32, PYTHONHASHSEED=0, CUBLAS_WORKSPACE_CONFIG=:4096:8. Seed 42, user-only chat template with generation prompt, left padding, batches of eight, greedy single beam, no feedback, 512 new tokens or EOS 151645. Run `python -m scripts.ms8_baseline58 generate DEV.json > PRIVATE.jsonl`.

After release run `python -m scripts.ms8_baseline58 grade PRIVATE.jsonl` with PyArrow 27.0.0 and the [051 WASI environment](COG-EXP-051-protocol.md). Accept stripped unfenced text or the body of one Python, py or unlabelled fenced block, ignoring surrounding prose. Empty or ambiguous blocks fail format. No code repair or native execution. Run supplied imports and assertions in the guest twice per extracted program, require stable verdicts and byte-identical controller receipt replay. Check all decoded strings against the pinned tokenizer. Report passes /120, failure categories, caps, runtime, peak allocation and hashes. Fail closed on any missing or inconsistent record. Require at least one pass and one failure to proceed to a separately registered search.

## Budget and stopping

One attempt, at most 60 minutes from controller start, with 1,000 seconds reserved for release and grading. Start only with no active sessions and a full hour available before 27 December 2026 at 9:17 PM CST. Never retry or extend. Preserve any failure, verify release, publish and stop. Never use partial scores. Verify, commit, push and report the baseline before any new allocation.
