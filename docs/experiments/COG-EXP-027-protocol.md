# AIME 2024 free generation with a uniform merge control

Owner: [COG-EXP-027](../research/record/COG-EXP-027.md)

## Question

Does the previously selected TIT exchange outperform both intact parents and a simple weight average outside direct choice? This is a different year from [the 2025 screen](COG-EXP-022-protocol.md); year and token budget change together. No exact problem strings overlap between those two panels. Training exposure is unknown.

## Frozen design

Run all 30 AIME 2024 questions (both parts, IDs 60–89 in source order) for each arm. A requests step-by-step reasoning and B requests a concise solution; both request a boxed integer. Exact suffixes are in `scripts/ms8_aime24.py`. Use the native output donor's chat template, with Instruct for the merge. Thus TIT and Thinking share a template; Instruct and the merge share another. This evaluates deployable configurations, not the isolated causal effect of blocks. Order within each wording: III, TTT, AVG, TIT. Run A before B. Do not tune B after A. Do not pool the two wordings as independent questions.

Use the same pinned checkpoints and contiguous boundaries as the 2025 screen. AVG is the elementwise arithmetic mean of the two original weight sets in FP32, cast to FP16 once. Include embeddings, all attention and feedforward projections and norms; keep the output tied. Require complete matching keys and shapes and a finite probe. All models use 4,022,468,096 parameters. Seed 42, greedy FP16 on a single Tesla T4, batch five, stop at tokenizer EOS or 8,192 new tokens. This doubles the prior cap but cannot guarantee uncensored reasoning. Report capped and invalid counts separately. Each arm has 150 minutes including setup, one runtime at a time. No start without its full budget before 26 December 2026 15:17 UTC. Preserve failed attempts and never score incomplete panels.

## Decision and replay

Use the 2025 parser: last matched box must contain a one- to three-digit integer, ignoring surrounding whitespace. Accept a valid answer even if capped. Invalid is incorrect. Compare TIT to each control separately under each wording using paired item bootstrap intervals (10,000 draws, seed 42). Require all six lower bounds of two-sided 95% intervals above zero to support superiority across controls and wordings. Otherwise report differences descriptively, not equivalence. The small panel limits precision. Published pass@1 neighbors are context only, from the [fixed panel](../research/evidence/COG-EXP-027-evidence.md).

Use the [2025 runtime](COG-EXP-022-protocol.md) with Transformers 4.57.6, PyArrow and NumPy. Download the public [Parquet file](https://huggingface.co/datasets/HuggingFaceH4/aime_2024/resolve/2fe88a2f1091d5048c0f36abc874fb997b3dd99a/data/train-00000-of-00001.parquet) as `aime24.parquet`; the runner checks SHA-256 `26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf`. Do not redistribute question text or raw generations.

```sh
python -m scripts.ms8_aime24 aime24.parquet --arm IIIA > IIIA.jsonl
python -m scripts.ms8_aime24 aime24.parquet --score TITA.jsonl --against IIIA.jsonl TTTA.jsonl AVGA.jsonl
```

Substitute the other arm names as needed. Here suffix A or B denotes **wording**, never the arithmetic adapter. Verify matching input digests within each template and wording. Digests cannot independently verify answer extraction.
