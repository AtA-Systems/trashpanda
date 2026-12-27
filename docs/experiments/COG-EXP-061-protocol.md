# Independent fixed-mask qualification and paired MBPP execution

Owner: [COG-EXP-061](../research/record/COG-EXP-061.md)

## Intervention and gate

The user terminated [060](../research/record/COG-EXP-060.md) early. There is no eligible completed search result. This separate, user-authorized study tests a single fixed intervention from scratch, not search effectiveness. Freeze the latest fully archived index set at the stop (round 16, identical to 15), not the unconfirmed proposal. No alternate masks, search, feedback or training. The [receipt](../../reports/cognition/COG-EXP-060-boundaries.json) and [runner](../../scripts/ms8_eval61.py) pin all four parts and the ordered index digest. Exact replay requires the retained private mask, not recoverable from hashes alone.

Use a fresh stock model for each arm. Verify all stock parameters before any writes. For qualify and masked only, unpack four parts, verify ordered indices, physically zero exactly 273,802 nonzero FP32 scalars, then verify positive zero bits and recover the stock digest in scratch before and after generation. For stock verify pristine identity again after generation.

1. **qualify**: generate all 120 development answers with the restored intervention. Require exact 058 ordered token digest (12,067 tokens), decoded text and all repeated WASI outcomes against the pinned receipt, including 49 passes. No repeated stock development inference. On any difference stop without testing.
2. **stock**: after successful qualification and publication, evaluate the full fixed test panel with unmodified weights.
3. **masked**: after stock publication, evaluate exactly the same test panel with the qualified intervention. No adaptive decisions from stock results.

## Data and execution

Adopt [058](COG-EXP-058-protocol.md) data rights, interface extraction, pinning, runtime, batching, greedy decoding, grading and tokenizer checks. Sanitized MBPP by Austin et al., Google Research, CC BY 4.0, revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`. Test split in original order excluding only the predeclared reference timeout ID 123 (256 runnable tasks); keep both tasks with a shared normalized stem. No test task was used to select zeros. Holdout is relative to search, not a guarantee against pretraining exposure. Only descriptions, signatures and instructions reach generation. Never publish test content, generated programs, or raw model files.

Use Qwen2.5-Coder-0.5B-Instruct revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`, FP32, SDPA, deterministic seed 42, no TF32, batch eight, cap 512 or EOS 151645, Tesla T4. Run `python -m scripts.ms8_eval61 prepare ARM prompts.json` with PyArrow 27.0.0; then `python -m scripts.ms8_eval61 generate ARM prompts.json --mask DIRECTORY > private.jsonl` (omit mask argument for stock). Directory contains part0.bin through part3.bin. After release run `python -m scripts.ms8_eval61 grade ARM private.jsonl` twice with Wasmtime 51.0.0 and PyArrow 27.0.0 and compare bytes. Only isolated WASI execution; verify all decoded strings independently. No repairs, partial scores or native fallback.

## Interpretation and budget

Primary preservation criterion: zero stock passes lost on the 256 paired tasks, regardless of gains. Report both totals, gains, losses, shared successes and failures, per-task category changes and exact completion matches. Separately require 256/256 token equality to claim identical behavior. No significance or equivalence claim about wider engineering capability. Do not tune on held-out differences.

One attempt per arm, sequential, one T4 at a time. Require noninteractive storage probe and no active session before allocation. Each arm allows 35 minutes from controller start through release and first grading, including 1,000 seconds reserved for cleanup and grading. Never start unless that interval fits before 9:17 PM CST on 27 December 2026. Verify release, replay, commit, push and report each arm before proceeding. On any failure preserve evidence and stop without retry. No change to earlier stopping rules or deadlines.
