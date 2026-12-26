# MMLU-Pro direct-choice evidence

Owner: [COG-EXP-023](../record/COG-EXP-023.md)

## Published comparison panel

Use the nearest strictly lower and higher raw accuracy in this fixed 29-model panel. These are not global ranks or paired evaluations. Source: [Open LLM Leaderboard contents](https://huggingface.co/datasets/open-llm-leaderboard/contents/blob/9c09a7cae43334062a82cb164f2ef255013dafa2/data/train-00000-of-00001.parquet), `MMLU-PRO Raw` × 100, **not** the normalized column. We selected unflagged Llama 3.1/3.2, Qwen2.5, Gemma 2 and Mistral 7B v0.3 releases below, preferring bfloat16 for duplicate names. The [leaderboard task](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/leaderboard/mmlu_pro/mmlu_pro.yaml) specifies five-shot multiple choice, not our zero-shot prompt. Chat templates and precision also vary. Counts below are reconstructed from raw accuracy × 12,032, checked to be integer within 0.000001.

Parquet SHA-256: `f13a7061e63133bc8745d89f8c7a56148584940ede22d3b27e21cad1e078dca5`.

| Model | Correct | Raw % | Precision | Chat template |
| --- | --- | --- | --- | --- |
| meta-llama/Llama-3.2-1B | 1448 | 12.03 | bfloat16 | False |
| meta-llama/Llama-3.2-1B-Instruct | 2024 | 16.82 | bfloat16 | True |
| Qwen/Qwen2.5-0.5B-Instruct | 2042 | 16.97 | bfloat16 | True |
| Qwen/Qwen2.5-0.5B | 2293 | 19.06 | bfloat16 | False |
| google/gemma-2-2b | 2623 | 21.80 | bfloat16 | True |
| meta-llama/Llama-3.2-3B | 2993 | 24.88 | bfloat16 | False |
| google/gemma-2-2b-it | 3068 | 25.50 | bfloat16 | True |
| Qwen/Qwen2.5-1.5B-Instruct | 3368 | 27.99 | bfloat16 | True |
| Qwen/Qwen2.5-1.5B | 3435 | 28.55 | bfloat16 | False |
| mistralai/Mistral-7B-Instruct-v0.3 | 3700 | 30.75 | bfloat16 | True |
| meta-llama/Llama-3.2-3B-Instruct | 3844 | 31.95 | bfloat16 | True |
| Qwen/Qwen2.5-3B | 3854 | 32.03 | bfloat16 | False |
| Qwen/Qwen2.5-3B-Instruct | 3916 | 32.55 | bfloat16 | True |
| meta-llama/Llama-3.1-8B | 3956 | 32.88 | float16 | False |
| meta-llama/Llama-3.1-8B-Instruct | 4570 | 37.98 | float16 | False |
| google/gemma-2-9b-it | 4663 | 38.75 | bfloat16 | True |
| google/gemma-2-9b | 4937 | 41.03 | bfloat16 | False |
| Qwen/Qwen2.5-7B-Instruct | 5158 | 42.87 | bfloat16 | True |
| Qwen/Qwen2.5-7B | 5252 | 43.65 | bfloat16 | False |
| google/gemma-2-27b | 5259 | 43.71 | bfloat16 | False |
| google/gemma-2-27b-it | 5356 | 44.51 | bfloat16 | True |
| meta-llama/Llama-3.1-70B | 5600 | 46.54 | bfloat16 | True |
| Qwen/Qwen2.5-14B-Instruct | 5901 | 49.04 | bfloat16 | True |
| Qwen/Qwen2.5-14B | 6315 | 52.49 | bfloat16 | False |
| meta-llama/Llama-3.1-70B-Instruct | 6388 | 53.09 | bfloat16 | True |
| Qwen/Qwen2.5-72B-Instruct | 6769 | 56.26 | bfloat16 | True |
| Qwen/Qwen2.5-32B-Instruct | 6818 | 56.67 | bfloat16 | True |
| Qwen/Qwen2.5-32B | 6985 | 58.05 | bfloat16 | False |
| Qwen/Qwen2.5-72B | 7181 | 59.68 | bfloat16 | False |

## Receipts

Follow the [replay instructions](../../experiments/COG-EXP-023-protocol.md#replay) with the linked JSONL paths. Each receipt begins with hardware, software, seed and input fingerprints, followed by one record per question with its ID, token count and option logits. The final record contains peak allocated bytes and runtime. Scoring requires the pinned dataset but no model or GPU.

| Combination | Runner commit | JSONL SHA-256 |
| --- | --- | --- |
| [III](../../../reports/cognition/COG-EXP-023-III.jsonl) | `8d7b2aae19dd` | `e99d2031de46a13556e889b57b6d17f0c039bcbfef131fee1b5d1d1a9c430f6d` |
| [TTT](../../../reports/cognition/COG-EXP-023-TTT.jsonl) | `dfaf8510ea34` | `ed243d9c65a2c95623c6c288dc8b0d8e29a5f53ad4e830c8584ab8c8dea4caeb` |
| [ITI](../../../reports/cognition/COG-EXP-023-ITI.jsonl) | `fc3cc0b55339` | `0e33928d426ebc9de40b1318e3c8e20341c7a5cf04b10a952b014f082e3e50ed` |
| [TIT](../../../reports/cognition/COG-EXP-023-TIT.jsonl) | `8403ae2b5e39` | `35c9a9e8fd3b6fad5f80ec56f53159c57c28619b14470d2e04f5d1d82f6faa72` |
| [IIT](../../../reports/cognition/COG-EXP-023-IIT.jsonl) | `f30e3b795615` | `eab17c620f990dd0dc5c1d9f92e65ddd6650df84d196ee302a7cf4106b777432` |
| [TII](../../../reports/cognition/COG-EXP-023-TII.jsonl) | `f07bc8854d84` | `c62c3dffddfc466c1c57945e3c03edf5ccbb1b4ea445aa20ae5ac992c2dc516c` |
| [ITT](../../../reports/cognition/COG-EXP-023-ITT.jsonl) | `65fb27cfbdac` | `ff27623cff7e9e3d1356c31bcb0e741d3e76291978869a44704e26eb0621e5ab` |
| [TTI](../../../reports/cognition/COG-EXP-023-TTI.jsonl) | `88d15d46bd60` | `bddb78f02231d5880111d8c361dce870f6cce28c4b382364bfb3e6026f0d2699` |
