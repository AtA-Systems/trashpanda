# AI2 ARC-Challenge transfer on a Tesla T4

Owner: [COG-EXP-024](../../docs/research/record/COG-EXP-024.md)

**Intact Instruct scored 85.84%.** This is the first control, not a test of transfer by itself. This benchmark covers multiple-choice science, not ARC-AGI.

## Accuracy

I = Qwen3-4B-Instruct-2507; T = Qwen3-4B-Thinking-2507. Letters select input, middle and output blocks respectively. All runs use direct choice with no demonstrations. Published neighbors come from the [fixed comparison panel](../../docs/research/evidence/COG-EXP-024-evidence.md#published-comparison-panel); the source key and example count identify the evaluation. These are not matched trials.

| Combination | Correct | Published below | Published above |
| --- | --- | --- | --- |
| III | 1006/1172 (85.84%) | Mistral-Nemo 12B (84.8%, P, 10-shot) | Gemma 2 9B (87.6%, L, 0-shot) |

## Resources

Times exclude environment setup and dataset download. Inference includes logging. Peak allocation is measured by PyTorch. Each model has 4,022,468,096 parameters.

| Combination | Load (s) | Prepare (s) | Inference (s) | Peak GiB |
| --- | --- | --- | --- | --- |
| III | 135.4 | 0.3 | 40.1 | 7.70 |

III ran 25 December 2026, 12:18–12:21 UTC without restart. The native reload probe passed. No change was visible in the reported compute balance at release; this does not establish zero cost.

[Protocol](../../docs/experiments/COG-EXP-024-protocol.md) · [Receipts](../../docs/research/evidence/COG-EXP-024-evidence.md#receipts)
