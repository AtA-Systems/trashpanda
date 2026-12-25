# Original HumanEval comparisons and receipts

Owner: [COG-EXP-029](../record/COG-EXP-029.md)

## Published comparison panel

Use the chat column below for strict published neighbors before rounding; keep ties and list exact matches separately. Direct completion scores are context only. Retrieved 25 December 2026. Neither the grading environment nor prompt is matched. Numerical gaps do not estimate controlled differences. No verified original HumanEval scores for Astra-6.3, Opus-5.5, Kimi-K-3.1 or GPT-5.6-Luna were established in these sources. Do not substitute aliases.

## Explicit greedy pass@1 — EvalPlus independent evaluation

[Leaderboard protocol](https://evalplus.github.io/leaderboard.html) and [published data](https://evalplus.github.io/results.json): read `pass@1.humaneval`, **not** `humaneval+`; `prompted` distinguishes chat from direct completion. The [evaluator](https://github.com/evalplus/evalplus/blob/master/evalplus/evaluate.py#L311-L349) scores base tests separately. This is the non-plus score, not a claim that EvalPlus reproduces the stock OpenAI harness byte for byte. [Dataset corrections](https://github.com/evalplus/evalplus/blob/master/README.md) and prompt handling matter.

| Model | Direct completion (%) | Chat (%) |
|---|---:|---:|
| CodeQwen1.5-7B / -Chat | 51.8 | 83.5 |
| Qwen2.5-Coder-32B-Instruct | — | 92.1 |
| DeepSeek-Coder-6.7B base / instruct | 47.6 | 74.4 |
| DeepSeek-Coder-33B base / instruct | 51.2 | 81.1 |
| DeepSeek-Coder-V2-Instruct | — | 85.4 |
| StarCoder2-15B / -Instruct-v0.1 | 46.3 | 67.7 |
| Codestral-22B-v0.1 | — | 79.9 |
| Claude 3.5 Sonnet (June 2024) | — | 87.2 |
| GPT-4o mini (July 2024) | — | 88.4 |
| GPT-4o (August 2024) | — | 92.7 |

## Grader calibration

The [protocol](../../experiments/COG-EXP-029-protocol.md) specifies the CPython WASI archive and checks through the [grader](../../../scripts/ms8_wasi.py). Reference solution 75 timed out at the preliminary limits. After increasing the budget before model evaluation, all 164 passed. Use the frozen limits for every candidate, without a native execution fallback.

## Receipts

Seed 42, one T4 per arm. UTC on 25 December 2026. Private generation files are not distributed. Each sanitized receipt contains environment metadata, per-task digests and verdicts, and a resource footer. Recount with `python -m scripts.ms8_code --score FILE`. Verification checked each raw and extracted source digest against the private generation file.

| Arm | Source | Window | Restarts | Sanitized SHA-256 | Private SHA-256 |
| --- | --- | --- | --- | --- | --- |
| [C7](../../../reports/cognition/COG-EXP-029-C7.jsonl) | `51b8f9b` | 16:18–16:42 | 0 | `753e1cea263a823e749dd8564d611b3a3b1b21d28c81a9339704d728968cf845` | `eb86064a3bd0fecf74068d17b77d8afe619cbb52b4f522d32afc35dd9b6a11f4` |
| [III](../../../reports/cognition/COG-EXP-029-III.jsonl) | `8d93b5d` | 16:48–17:07 | 0 | `786abf716dd3e35fed43b98a4fe04f500c8d3d33e25932772ba73a47be44e7b9` | `48f366dfb11e8fce6fe873825dae0fac1624ac91587d3599f42a688b48569bda` |
| [TTT](../../../reports/cognition/COG-EXP-029-TTT.jsonl) | `17f5921` | 17:08–17:52 | 0 | `f447182f6bb87f48d07609355dc5e9e742ccd1d334d75f6db0df1fe86c76003b` | `b6962e89a598d3f8473fc1afc5329e226edcf6ff01d665d4df0afad815232a5e` |
| [TIT](../../../reports/cognition/COG-EXP-029-TIT.jsonl) | `47f31e3` | 17:54–18:08 | 0 | `bec4d75b3395597fd749ed71393595c063aea808fa0cdd426007d114bc7576a5` | `ffbd932e3a517a8a3b8a8c92915f3ba7f37cdbf8ec5208ee025420529dbf97b6` |
