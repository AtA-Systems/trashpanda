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
