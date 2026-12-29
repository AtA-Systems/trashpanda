# AIME 2025 replay and receipts

Owner: [COG-EXP-022](../record/COG-EXP-022.md)

Follow the [protocol](../../experiments/COG-EXP-022-protocol.md) to fetch the SHA-checked input and replay a combination. To audit a score without inference, substitute the linked JSONL receipt for `III.jsonl` in the scoring command. Receipts contain the hardware, library versions, parameter count, predictions, generation digests, token counts, timing and peak allocator usage. Generation digests are not independent proof of parsing; checking extraction requires regenerating outputs. Exact numerical replay across runtime versions is not guaranteed.

## Published comparison panel

Nearest strict neighbors by reported AIME 2025 percentage **within this fixed panel**, not a global ranking. No interpolation. These are published references, not reruns. The [Qwen3 technical report](https://arxiv.org/html/2505.09388v1#S4.SS6) averages 64 samples per question for Qwen3 with up to 38,912 output tokens; our screen uses one greedy response capped at 4,096. Do not assume equivalent compute, prompts, parsers or training exposure.

| Source | Models and AIME 2025 percentages |
| --- | --- |
| [Table 20](https://arxiv.org/html/2505.09388v1#S4.T20) | Qwen2.5-1.5B-Instruct 0.4; Gemma-3-1B-IT 0.8; Qwen3-0.6B non-thinking 2.6; Qwen2.5-3B-Instruct 4.2; Phi-4-mini 5.3; Qwen3-1.7B non-thinking 9.8 |
| [Table 19](https://arxiv.org/html/2505.09388v1#S4.T19) | Qwen3-0.6B thinking 15.1; DeepSeek-R1-Distill-Qwen-1.5B 22.8; DeepSeek-R1-Distill-Llama-8B 27.8; Qwen3-1.7B thinking 36.8 |
| [Table 18](https://arxiv.org/html/2505.09388v1#S4.T18) | Llama-3.1-8B-Instruct 2.7; Qwen2.5-7B-Instruct 12.1; Qwen2.5-14B-Instruct 13.6; Gemma-3-12B-IT 18.8; Qwen3 non-thinking 4B 19.1 and 8B 20.9 |
| [Table 17](https://arxiv.org/html/2505.09388v1#S4.T17) | DeepSeek-R1-Distill-Qwen-14B 44.5; Qwen3 thinking 4B 65.6 and 8B 67.3 |
| [Table 14](https://arxiv.org/html/2505.09388v1#S4.T14) | GPT-4o-mini-2024-07-18 8.8 |
| [Instruct card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/README.md) | Qwen3-30B-A3B non-thinking 21.6; GPT-4.1-nano 22.7; Qwen3-4B-Instruct-2507 47.4 |
| [Thinking card](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/blob/768f209d9ea81521153ed38c47d515654e938aea/README.md) | Qwen3-30B-A3B thinking 70.9; Qwen3-4B-Thinking-2507 81.3 |

## Receipts

Use `python -m scripts.ms8_compare aime.parquet reports/cognition/COG-EXP-022-III.jsonl` with NumPy and PyArrow to check the receipt and count capped outputs. Append additional complete receipt paths for paired item comparisons (10,000 bootstrap draws, seed 42). These describe item variability, not model selection or repeated decoding.

| Combination | Runner commit | JSONL SHA-256 |
| --- | --- | --- |
| [III](../../../reports/cognition/COG-EXP-022-III.jsonl) | `fd4c389ac001` | `244df80b14310ee276dfeaa13c0a42bdb2fb90f35b4af5ea02c71dcda19361ba` |
| [TTT](../../../reports/cognition/COG-EXP-022-TTT.jsonl) | `bc742ab6f97a` | `871ee2e3fdf3898cf1039570e84fe5a5c54e2b06f984c177a6dc670bfd1c96f2` |
| [ITI](../../../reports/cognition/COG-EXP-022-ITI.jsonl) | `39da88f0a6dd` | `32cd38725e3cb6c94033f13a7e8307e2ba30164ad1708084526c033404e39d71` |
| [TIT](../../../reports/cognition/COG-EXP-022-TIT.jsonl) | `51759a26b3e6` | `63a407afbdd48d46c5d51b0d7ee07d230bbaef2454694946e3467a199bb282c0` |

## Interrupted attempts

[TIT attempt 1](../../../reports/cognition/COG-EXP-022-TIT-stop01.jsonl) at `01fd20f724a1`, SHA-256 `4148d84cbb2a9999100c128f66b59f755f0d95d97a842ed3bd4969f239ff8edc`. Runtime and loading metadata only. Not a scoreable receipt; exclude from comparison commands.
