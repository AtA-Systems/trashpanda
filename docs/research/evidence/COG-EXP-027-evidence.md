# AIME 2024 reference scores and receipts

Owner: [COG-EXP-027](../record/COG-EXP-027.md)

## Published comparison panel

Source: [DeepSeek-R1 evaluation tables](https://github.com/deepseek-ai/DeepSeek-R1#4-evaluation-results), consulted 25 December 2026. AIME 2024 pass@1 percentages, not consensus. The authors report up to 32,768 generated tokens for their models and 64 responses at temperature 0.6 and top-p 0.95 where sampling is required. The local runs instead use one greedy response at 8,192 tokens. Select strict neighbors before rounding within this panel, retaining ties and reporting exact matches separately. These are not controlled comparisons.

| Model | Percent |
| --- | --- |
| GPT-4o-0513 | 9.3 |
| Claude-3.5-Sonnet-1022 | 16.0 |
| DeepSeek-R1-Distill-Qwen-1.5B | 28.9 |
| DeepSeek V3 | 39.2 |
| QwQ-32B-Preview | 44.0 |
| DeepSeek-R1-Distill-Llama-8B | 50.4 |
| DeepSeek-R1-Distill-Qwen-7B | 55.5 |
| o1-mini | 63.6 |
| DeepSeek-R1-Distill-Qwen-14B | 69.7 |
| DeepSeek-R1-Distill-Llama-70B | 70.0 |
| DeepSeek-R1-Distill-Qwen-32B | 72.6 |
| o1-1217 | 79.2 |
| DeepSeek R1 | 79.8 |

## IIIA attempt 1

[Header-only receipt](../../../reports/cognition/COG-EXP-027-IIIA-stop01.jsonl), SHA-256 `e6b16b8ef5a1d0279d05a5166835d729d5e8fd105f58118dd1ff881b9c79e5fc`. Source `c42f7a7d444028d590d59ec790adbbe1583c9dc8`. Private stderr SHA-256 `d00b7f16cf7089059107d86af01ccb424e09099831c68f4f35bc0a3467c0305c`. Transformers 4.57.6, `integrations/sdpa_attention.py`, `repeat_kv` during value expansion: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 278.00 MiB.` No predictions or footer. Controller exit 1; release verified.
