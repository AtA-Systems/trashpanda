# Retraining selected channels of the 14B coding specialist

Owner: [COG-EXP-032](../../docs/research/record/COG-EXP-032.md) · [Protocol](../../docs/experiments/COG-EXP-032-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-032-evidence.md)

## Recovery pilot

**The interrupted target run matched uninterrupted training exactly at steps 8 and 16.** We masked 37 channels in the last MLP of stock NF4 Qwen2.5-Coder-14B-Instruct and trained 568,320 replacement parameters on a single Tesla T4. This is functional replacement: the original masked weights are still stored. It is not a physical memory saving or evidence of improved coding.

| Process | Steps | Assistant tokens | Seconds | Peak allocated GiB |
| --- | --- | ---: | ---: | ---: |
| Before interruption | 1–8 | 583 | 370.48 | 10.09 |
| Fresh process after restore | 9–16 | 613 | 193.60 | 10.09 |
| Independent uninterrupted reference | 1–16 | 1,196 | 236.77 | 10.09 |

Process times include model loading and checkpoint acknowledgements. Later processes could reuse downloaded weights. All 12 tensors and all structured checkpoint fields matched at each comparison, including the selected indices, losses, probes and optimizer state. At step 16 the serialized files differed, but their decoded contents agreed. There was no unplanned restart. The 853.88-second pilot passed the recovery gate; no pilot weights enter the 64-update fits.

## Interrupted attempts

**Target attempt 1 — no updates.** The pretrained checkpoint download broke before the model loaded. The worker ended after 278.65 seconds with zero peak PyTorch allocation and no training checkpoint. The T4 was released. No training loss or accuracy is assigned. A backed-off retry from the same pretrained source is eligible within the original hour; no pilot state is reused.

## Main fits

Each fit uses 64 updates and 4,682 assistant tokens, including end markers, with an equal 568,320 trainable parameters. Report mean per-example training cross-entropy over the changing model, not accuracy. Worker time includes loading and checkpoint acknowledgements on the successful attempt.

| Intervention | Mean training loss | Worker seconds | Peak allocated GiB | Verified checkpoints |
| --- | ---: | ---: | ---: | ---: |
| Targeted replacement | 0.2735 | 610.59 | 10.10 | 8/8 |
| Random replacement | 0.2738 | 520.99 | 10.10 | 8/8 |
| Matched LoRA | 0.2680 | 549.04 | 10.10 | 8/8 |

### Off-task probes

Mean per-example negative log likelihood in nats per token, lower is better. Each category contains just three fixed reference answers. The initial replacement has zero output so it measures the effect of suppressing channels before training.

| Condition | Portuguese | Japanese | Facts | All nine |
| --- | ---: | ---: | ---: | ---: |
| Stock | 0.0141 | 0.3855 | 2.6852 | 1.0283 |
| Targeted mask | 0.0213 | 0.4096 | 3.1736 | 1.2015 |
| Targeted replacement, step 64 | 0.0245 | 0.4746 | 3.1106 | 1.2032 |
| Random mask | 0.0141 | 0.3737 | 2.6684 | 1.0187 |
| Random replacement, step 64 | 0.0169 | 0.4253 | 2.6317 | 1.0246 |
| LoRA, initial | 0.0141 | 0.3855 | 2.6852 | 1.0283 |
| LoRA, step 64 | 0.0230 | 0.4638 | 2.3290 | 0.9386 |

**Random replacement:** The random and targeted sets shared no channels. Relative to stock, masking the random set changed mean probe loss by −0.0095 versus +0.1732 for the targeted set. This one draw suggests the selection rule found channels that mattered more to these probes. Similar training losses do not tell us whether either replacement improved engineering.

**Targeted replacement:** Most of the aggregate increase occurred when the original channels were masked, before training. The largest category change was on the three factual answers. This does not establish broad forgetting or productive reuse. A separate coding evaluation is needed to test whether the replacement helped engineering.

**Matched LoRA:** The mean probe loss fell, but only the factual group improved on average. Both translation groups worsened. LoRA also had the lowest mean training loss, by 0.0055 relative to targeted replacement. Neither measurement ranks the models on unseen maintenance work. All three final checkpoints qualify for evaluation; no intermediate checkpoint was selected.
