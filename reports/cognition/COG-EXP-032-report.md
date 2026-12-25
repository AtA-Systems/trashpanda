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
