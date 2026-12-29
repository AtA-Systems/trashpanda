# MMLU-Pro direct-choice component screen

Owner: [COG-EXP-023](../research/record/COG-EXP-023.md)

## Design

Use the same pinned Qwen3-4B-2507 Instruct (I) and Thinking (T) blocks and [partition](COG-EXP-022-protocol.md) as the AIME screen. On one T4, evaluate the intact controls III and TTT, then ITI and TIT, then the remaining four exchanges IIT, TII, ITT and TTI if resources allow. In each triplet, read input, middle and output blocks from left to right. Mixed outer blocks require an untied projection, so count the added parameters. No fitting, selection of examples or answer sampling. Allow up to 90 minutes per combination including loading, never beyond 26 December 2026 15:17 UTC. Stop on runtime, input, hardware or numerical failure; preserve failures and never score partial sets.

## Input and endpoint

Use all 12,032 test items in [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be), MIT per dataset card. Do not publish question text. The revision and parquet digest are in `scripts/ms8_mmlu.py`. Training overlap of the source checkpoints is unknown. Both tokenizers must reproduce the same SHA-256 over token sequences, IDs and option counts in dataset order. The fixed plain-text prompt ends in `Answer:`; neither native chat template nor demonstrations nor explanations are used. Select the highest next-token logit among space-prefixed letters corresponding to actual choices (3–10); ties go to the earliest letter. Score exact accuracy over all questions, with per-subject counts. Uniform random choice would average 11.09%. This is a zero-shot forced-choice diagnostic, **not** the official five-shot chain-of-thought protocol. Published comparisons are numerical context only.

## Controls and interpretation

FP16, seed 42. Sort by input length then string ID and left-pad batches of up to 16 questions and 4,096 padded tokens. Record model assembly, preparation, inference including output logging, peak PyTorch allocation, parameters and failures. Compare every exchange question by question with both intact parents. Report wins, losses, ties and percentage-point gaps, with descriptive paired item bootstrap intervals (10,000 draws, seed 42). Compare to the better parent, not just the weaker one. Account for time variation across T4 sessions, checkpoint sharing, extra storage and multiple comparisons. Confirm any apparent advantage on a fresh task before generalizing. A lower score need not imply worse free-response reasoning.

## Replay

From repository root with PyTorch CUDA, Transformers 4.57.6, Accelerate, safetensors and PyArrow, run `python -m scripts.ms8_choice --combo III > III.jsonl`. Substitute the registered triplet. Run `python -m scripts.ms8_choice --score III.jsonl` to rescore stored predictions without model inference.

For paired estimates use `python -m scripts.ms8_choice --score ITI.jsonl --against III.jsonl TTT.jsonl` with NumPy. The paired item bootstrap draws multinomial counts of wins, losses and ties rather than materializing a large array of question indices.
