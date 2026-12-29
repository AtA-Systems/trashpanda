# ARC-Challenge multiple-choice evidence

Owner: [COG-EXP-024](../record/COG-EXP-024.md)

## Published comparison panel

These are published accuracy percentages for the **AI2 Reasoning Challenge, Challenge split** (ARC-C), not ARC-Easy or ARC-AGI. The [OLMES dataset specification](https://arxiv.org/html/2406.08446v1#S2.T2) lists 1,172 test questions, mostly with four choices, some with three or five.

For a score in percent, use the **nearest strictly lower and strictly higher** values among these 24 fixed rows. Compare before rounding the new score; use the published values as printed. Report exact matches separately, retain all ties and leave a missing side empty. Cite the source key and shot count with each neighbor. These are numerical landmarks across protocols, not a leaderboard, paired comparisons or evidence of significant differences.

| Model | Accuracy % | Shots | Source |
| --- | ---: | ---: | --- |
| StableLM2-1.6B | 50.6 | 5 | O |
| Llama 2 7B | 52.6 | 5 | O |
| Llama 3.2 1B Instruct (bf16) | 59.4 | 0 | M |
| OLMo-1.7-7B | 66.9 | 5 | O |
| Llama 2 13B | 67.3 | 5 | O |
| Mistral 7B | 74.2 | 0 | L |
| Mistral 7B | 77.9 | 10 | P |
| Llama 3.2 3B Instruct (bf16) | 78.6 | 0 | M |
| Mistral-7B-v0.1 | 78.6 | 5 | O |
| Llama 3 8B | 79.3 | 5 | O |
| Llama 3.1 8B Instruct | 83.1 | 10 | P |
| Llama 3.1 8B Instruct | 83.4 | 0 | M |
| GPT-3.5 Turbo | 83.7 | 0 | L |
| Phi-3.5-mini 3.8B | 84.6 | 10 | P |
| Mistral-Nemo 12B | 84.8 | 10 | P |
| Gemma 2 9B | 87.6 | 0 | L |
| Mixtral 8x22B | 88.7 | 0 | L |
| Gemma 2 9B | 89.8 | 10 | P |
| Phi-3.5-MoE 16x3.8B | 91.0 | 10 | P |
| Gemini 1.5 Flash | 92.8 | 10 | P |
| GPT-4o mini | 93.5 | 10 | P |
| Llama 3 70B | 93.7 | 5 | O |
| Nemotron 4 340B | 94.6 | 0 | L |
| Llama 3 70B (fine-tuned) | 94.8 | 0 | L |

## Sources and scoring

- **O** — [OLMES, v1, Appendix B, Table 5](https://arxiv.org/html/2406.08446v1#A3.T5), `ARC_C` → `MCF`. Five curated demonstrations; score the answer label with choices visible. Use the multiple-choice column alone, **not** the adjacent PMI-normalized cloze score or the higher of the two. For example, Llama 2 7B scores 52.6 here, not 54.2.
- **M** — [Meta, Llama 3.2 model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md#instruction-tuned-models), instruction-tuned `ARC-C`, zero-shot `acc`. Use the bf16 1B and 3B columns and the 3.1 8B reference, not quantized variants or the pretrained 25-shot `acc_char` row.
- **L** — [The Llama 3 Herd of Models, v3, Table 2](https://arxiv.org/html/2407.21783v3#S1.T2), fine-tuned comparison, `ARC Challenge (0-shot)`. The 8B result already appears under M; count it once.
- **P** — [Phi-3 Technical Report, v4, Table 3](https://arxiv.org/html/2404.14219v4), `ARC Challenge (10-shot)`. Scores for comparison models are from Microsoft’s table, not necessarily their developers’ evaluations.

M explicitly labels the metric `acc`; O evaluates answer labels directly. L and P give benchmark scores and shot counts without labeling the rows `acc` versus `acc_norm`. Treat these as reported, not verified raw harness metrics. No explicitly normalized results enter the panel. Repeated names denote separate published evaluations; checkpoint revisions, prompts and decoding can differ. Do not infer a shot-count effect from their differences.

## Receipts

Use the linked paths with the [replay commands](../../experiments/COG-EXP-024-protocol.md#replay). Each JSONL contains a runtime and input fingerprint header, item IDs with option logits and token counts, then a timing and memory footer. Scoring does not require model inference.

| Combination | Runner commit | JSONL SHA-256 |
| --- | --- | --- |
| [III](../../../reports/cognition/COG-EXP-024-III.jsonl) | `4aec19bc8a0e` | `378b224d9a7f9074df2791b33384f4117f4637d8be81a25a7b3638e68b2b4317` |
| [TTT](../../../reports/cognition/COG-EXP-024-TTT.jsonl) | `73217f9f9195` | `e04f53fe6beed9e4c3e8ead7d9d0bcc4d2f01cc1f6e3f2b034c222039a22fac3` |
| [TIT](../../../reports/cognition/COG-EXP-024-TIT.jsonl) | `6858d64aa79e` | `203324f6edfac922e5c394c9f001bf15b1dae0ed10cec36b52a862d784bef845` |
