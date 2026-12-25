# Does the MMLU-Pro core swap transfer to AI2 ARC-Challenge?

Owner: [COG-EXP-024](../research/record/COG-EXP-024.md)

## Locked candidate and controls

On 25 December 2026 at 10:18 UTC, after the [first two MMLU-Pro swaps](../research/record/COG-EXP-023.md), we selected TIT regardless of later swaps. Test III, TTT and TIT, in that order, on a new question set. T means Qwen3-4B-Thinking-2507; I means Qwen3-4B-Instruct-2507. Retain the [9/18/9 block partition](COG-EXP-022-protocol.md), pinned weights, FP16, seed 42 and [direct-choice prompt and batching](COG-EXP-023-protocol.md). Do not optimize prompts, fit weights, sample answers or select examples. One Colab T4 only, at most 30 minutes per attempt including assembly; never run beyond 26 December 2026 15:17 UTC. Preserve failures; stop on invalid controls, timeout or input mismatch. No partial-set scores.

## Questions

Use all 1,172 [AI2 Reasoning Challenge, Challenge test](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge) items under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This is a science multiple-choice dataset, **not ARC-AGI-2**. Preserve option order and map numeric labels to letters by position. Publish IDs, token counts and option scores, not questions. `scripts/ms8_arc.py` pins the source digest and the 79,940-token input fingerprint. The 1,172 unique IDs have 1,170 distinct question stems after NFKC normalization, case folding and whitespace collapse. None matches a normalized stem in MMLU-Pro or AIME 2025. This does not exclude paraphrases, training exposure or dependence between questions.

## Primary comparison

Use accuracy on every ID. Test TIT against both controls separately with matched wins, losses and ties. For transfer require both percentage-point gains to be positive and both lower bounds of the two-sided 95% paired percentile intervals to exceed zero. Use the existing multinomial bootstrap (10,000 draws, seed 42); this is an intersection rule, not a search across additional hybrids. Report the intervals even if the rule fails. Interpret a pass only as transfer under this shared direct-choice protocol, not a general capability claim. Compare time, parameters and allocated GPU memory separately; single sessions do not establish speed gains. Published neighbors are contextual only.

## Replay

Use the environment from the [MMLU-Pro protocol](COG-EXP-023-protocol.md#replay). Run `python -m scripts.ms8_choice --dataset arc --combo III > III.jsonl` for each registered combination, then `python -m scripts.ms8_choice --dataset arc --score TIT.jsonl --against III.jsonl TTT.jsonl` to compare the three receipts without model inference.
