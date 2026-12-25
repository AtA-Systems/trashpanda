# Python function generation on a single T4

Owner: [COG-EXP-029](../research/record/COG-EXP-029.md)

## Question and scope

Does TIT retain its [direct-choice advantage](COG-EXP-024-protocol.md) when asked to write executable functions under a short response budget? Compare it to intact models on the same harness and a quantized coding specialist as a deployment alternative. Original HumanEval is public, small and potentially present in training. Its tests do not establish repository engineering, architecture skill, security or parity with a frontier assistant. This is not HumanEval+.

## Configurations

Run C7, III, TTT, TIT in that order, one Tesla T4 at a time. C7 is Apache-2.0 `Qwen/Qwen2.5-Coder-7B-Instruct` at `c03e6d358207e414f1eca0bb1891e29f1db0e242`, 7,615,616,512 logical parameters, NF4 linear projections, no double quantization, FP16 compute and native chat template. The other three are [pinned 4B FP16 configurations](COG-EXP-022-protocol.md) with the same Instruct tokenizer and template across arms. Verify matching input digests within this trio. C7 differs in size, training, template and precision; no causal attribution. No model offload. Each arm has 90 minutes including setup and grading, no reset and no launches without a full budget before 26 December 2026 15:17 UTC.

## Inputs and grading

Use all 164 original [OpenAI HumanEval](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf) Python tasks (MIT), numeric ID order, compressed source SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`. Only the given function prompt and entry point enter the model request. Ask for complete Python including imports and signature. No examples, repair, feedback or answer selection. Seed 42, left-padded batches of four, one greedy response per task, EOS or 768 new tokens. This is a bounded direct-code configuration, not native extended reasoning for Thinking. It can penalize verbosity, and neither sampling nor solo decoding is evaluated.

Discard text through the last explicit closing reasoning tag and reject an unfinished reasoning section. Take the first complete Python-labelled fence, otherwise the first unlabelled fence, otherwise remaining raw text. Do not add missing signatures or imports. Score even capped candidates if executable. The original check must pass in a fresh isolated CPython WASI instance per answer (read-only standard library, no network, 128 MiB guest memory, 64 KiB output threshold, 30 billion fuel units, ten seconds). Syntax, assertion, runtime and timeout failures count as incorrect. The grader shares an interpreter with the candidate inside the guest: it is not adversarially tamper-proof. During preflight one reference timed out at three billion fuel and five seconds. At the final limits all 164 canonical solutions passed before inference. Keep raw files private. Publish only verdicts, digests, task IDs, counts, timing and environment, never solutions. Digests alone cannot independently verify execution.

## Decision

Report one-shot pass count divided by 164, cap incidence, failure categories, time and peak memory. Require TIT to beat both FP16 parents with strictly positive lower bounds of two-sided paired 95% intervals (10,000 question resamples, seed 42). Report all three versus C7 descriptively. Published neighbors and numerical differences are context only, not controlled shortfalls. Do not infer performance for unverified model aliases. Include the first task by numeric ID for each available discordant direction between TIT and C7, noting the actual test failure where observable without releasing generated code. Distinguish isolated anecdotes from rates.

## Replay

Use Transformers 4.57.6, Accelerate 1.16.0, bitsandbytes 0.49.2 and PyTorch on T4. Grading needs Wasmtime 51.0.0 on the controller, comparisons need NumPy. Never execute generated Python natively. Substitute each arm and keep private data under ignored storage.

```sh
python -m scripts.ms8_wasi setup
python -m scripts.ms8_code --validate
python -m scripts.ms8_code --arm C7 > runs/C7.private.jsonl
python -m scripts.ms8_code --grade runs/C7.private.jsonl > runs/C7.jsonl
python -m scripts.ms8_code --score runs/TIT.jsonl --against runs/III.jsonl runs/TTT.jsonl runs/C7.jsonl
```
