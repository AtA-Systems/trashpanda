# Three coding requests on one 30B server

Owner: [COG-EXP-038](../research/record/COG-EXP-038.md)

## Question

Can the same stock IQ3_XXS 30B coder complete small Python functions, and what speed does it sustain after the first request? The [earlier smoke](COG-EXP-037-protocol.md) had only five decode intervals. These are three new original fixtures, not a standard benchmark. Do not compare their pass fraction with HumanEval or infer an isolated warm-up effect: tasks and lengths differ.

## Fixed panel

Use the [runner](../../scripts/ms8_gguf_code.py) in source order: per-file page rounding, activation order with reactivation, and keyed throttling from the last accepted event. Independent single-user prompts on one fresh server, no chat history, repairs, prompt caching or retries. Reference lengths 51, 54, 64 tokens checked before registration with the [pinned tokenizer](COG-EXP-037-protocol.md) on `render(text)` without added special tokens. Require exact token equality across the panel before generation. Keep the [original T4, runtime, conversion, placement and context](COG-EXP-034-protocol.md), [driver lookup](COG-EXP-035-protocol.md) and [delivery policy](COG-EXP-036-protocol.md). Seed 42, greedy, 256 new tokens per response, 1,800 seconds per completion socket timeout, 100 minutes total including release and grading, never past 26 December 2026 15:17 UTC. No generation outside the T4.

## Evidence and scoring

Check startup placement, detailed first-request prefill and decode scheduler evidence, CUDA-only observed assignments across the full log, per-request timing, uncached inputs, stops and sampled memory. Later graphs may be reused: do not claim separate full traces for every request or physical residency. Report first and subsequent prompt and prediction times, wall times, cap counts, runtime decode rates and sample peak. Require three validated responses before scoring. Keep raw logs, credentials and answers private. Do not execute answers on the server or natively anywhere.

Use the [original extraction and isolated WASI limits](COG-EXP-029-protocol.md) without repair. Give one pass per function only when every fixed `REGRESSIONS` assertion passes. These tests are withheld from prompts; they include large-integer rounding, repeated enables, reactivation and rejection without delaying future acceptance. Reference implementations passed and null-return controls failed each fixture in WASI before registration. This small pilot does not establish multi-file engineering ability.

## Replay

Run `python -m pytest -q tests/test_ms8_gguf*.py` then `python3 -I scripts/ms8_gguf_code.py --run runs/code-private` on an unprivileged Linux T4 worker meeting the original prerequisites. On a separate controller with Wasmtime 51.0.0 and verified original WASI assets, pass the parsed private `report.json` and asset directory to `scripts.ms8_gguf_code.score`. Regrade independently and check digests before publication.
