# AIME 2025 on one Tesla T4

Owner: [COG-EXP-022](../../docs/research/record/COG-EXP-022.md)

**First control: 9 of 30 correct.** The intact Instruct model returned a valid boxed answer for nine questions, all correct. The other 21 reached the response limit without a parseable answer. This does not show that extra tokens would have solved them. No architectural advantage has been demonstrated.

## Accuracy

Letters identify the input blocks, middle blocks and output blocks in order. I = Qwen3-4B-Instruct-2507; T = Qwen3-4B-Thinking-2507. Each question gets one greedy response with at most 4,096 new tokens. Invalid responses count as wrong. The last two columns are nearest strict neighbors in the [published panel](../../docs/research/evidence/COG-EXP-022-evidence.md#published-comparison-panel), not matched trials or global ranks. The same Instruct model's published 47.4% is not a replication target under this decoding budget.

| Combination | Correct | Valid but wrong | Invalid | At cap | Invalid at cap | Published below | Published above |
| --- | --- | --- | --- | --- | --- | --- | --- |
| III | 9/30 (30.0%) | 0 | 21 | 21 | 21 | DeepSeek-R1-Distill-Llama-8B (27.8%) | Qwen3-1.7B thinking (36.8%) |

## Cost and execution

| Combination | Parameters | Load and probe (s) | Generation and parsing (s) | Peak allocated GPU memory (GiB) |
| --- | --- | --- | --- | --- |
| III | 4,022,468,096 | 116.9 | 3840.9 | 11.98 |

III ran 25 December 2026, 03:19–04:26 UTC including provisioning. The reload probe matched exactly. PyTorch logged recoverable allocation warnings; no batch size change, lost outputs or restart. Colab balance decreased by 1.39 compute units across the run. Timing columns exclude environment setup. Peak allocation excludes memory reserved but unused by PyTorch.

[Protocol](../../docs/experiments/COG-EXP-022-protocol.md) · [Replay and receipts](../../docs/research/evidence/COG-EXP-022-evidence.md#receipts)
