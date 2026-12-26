# Diverse continuation versus repeated maintenance training

Owner: [COG-EXP-047](../../docs/research/record/COG-EXP-047.md) · [Evidence](../../docs/research/evidence/COG-EXP-047-evidence.md)

## Copied attempt 1 — no new training

A base-weight download ended 1,168,780,750 bytes short. No new optimizer update ran. The runtime was released and the original step-64 checkpoint verified. This attempt does not measure the effect of the new examples.

## Copied channels: diverse examples versus repetition

The [diverse continuation](COG-EXP-047-copied.json) reduced mean validation reference NLL by 0.05140 versus [repetition](COG-EXP-042-copied.json) at step 256. Nine of twelve issue means improved and three worsened. Most of that advantage came from avoiding deterioration: the diverse endpoint only narrowly improved on its own step-64 parent (−0.00357). Lower is better.

| Checkpoint | Original training NLL | Validation NLL | Off-task NLL |
|---|---:|---:|---:|
| Stock | 0.46276 | 0.45289 | 1.02825 |
| Shared 64 | 0.15071 | 0.33336 | 1.35918 |
| Diverse 128 | 0.19512 | 0.35376 | 1.23201 |
| Diverse 256 | 0.17738 | 0.32979 | 1.62347 |
| Repeated 256 | 0.02416 | 0.38119 | 2.00694 |

Repetition fit the original examples much better. Both continuations worsened off-task probes from the parent. The diverse curriculum used 19,946 supervised targets versus 18,728 at the same update count. This one seed and previously examined validation set do not establish better executable repairs or isolate diversity from task mix and token exposure.

## LoRA attempt 1 — no new training

The base-weight transfer stopped 1,595,700,633 bytes short before deployment. No optimizer updates ran. The T4 was released and the original LoRA parent verified. No LoRA comparison is available from this attempt.

## LoRA: diverse examples versus repetition

[Diverse LoRA](COG-EXP-047-lora.json) improved validation NLL on all twelve issues relative to [repeated LoRA](COG-EXP-042-lora.json), mean difference −0.26860. As for copied channels, most of this advantage reflected deterioration under repetition. Compared with its own step-64 parent the diverse continuation improved mean validation NLL by just 0.00725.

| Checkpoint | Original training NLL | Validation NLL | Off-task NLL |
|---|---:|---:|---:|
| Stock | 0.46276 | 0.45289 | 1.02825 |
| Shared 64 | 0.12847 | 0.29663 | 0.93862 |
| Diverse 128 | 0.14522 | 0.29131 | 0.98244 |
| Diverse 256 | 0.16065 | 0.28937 | 0.95950 |
| Repeated 256 | 0.02181 | 0.55797 | 1.34884 |

Diverse LoRA had the lowest validation NLL of the four endpoints. Its off-task average worsened slightly from its parent but remained below stock. These nine probes cannot establish broad retention. The conventional additive control therefore remains competitive; there is no evidence here that replacing channels is necessary. The independent engineering tests, not these reference losses, must determine whether either intervention produces more working fixes.
