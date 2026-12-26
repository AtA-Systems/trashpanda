# Training duration and copied-channel initialization on 14B

Owner: [COG-EXP-042](../../docs/research/record/COG-EXP-042.md) · [Protocol](../../docs/experiments/COG-EXP-042-protocol.md) · [Evidence](../../docs/research/evidence/COG-EXP-042-evidence.md)

## Recovery pilot

**The copied branch matched uninterrupted training exactly** after restoring the step-64 checkpoint and reaching step 128. The peak allocation was 10.20 GiB. This passes the recovery gate, not the 512-step endpoint. The two branches verify one trajectory, not independent training seeds.

Mean assistant-token negative log likelihood per example, lower is better:

| Copied trajectory | Training | Held-out maintenance | Off-task probes |
| --- | ---: | ---: | ---: |
| Stock | 0.46276 | 0.45289 | 1.02825 |
| Copied before training | 0.46277 | 0.45289 | 1.02828 |
| Step 64 | 0.15071 | 0.33336 | 1.35918 |
| Step 128 | 0.03829 | 0.34458 | 1.69613 |

Copying the selected slices closely preserved initial reference likelihood. The first pass improved prediction of held-out solutions relative to stock. The second pass reduced training loss substantially but slightly worsened held-out likelihood relative to step 64. Off-task loss rose on both passes. These are teacher-forced measurements, not executed fixes. The main comparison remains fixed at steps 64 and 512; no checkpoint was selected using these results.

## Targeted replacement: more passes hurt held-out prediction

**Seven more passes over the same examples reduced training NLL but increased held-out NLL by 0.03282.** Averaging the two wordings per issue, three improved, nine worsened and none tied. The final model still predicted the reference answers better than stock (0.45289), but worse than after one pass. This pattern is consistent with overfitting; it does not test adding more varied examples.

| Step | Training | Held-out maintenance | Off-task probes |
| --- | ---: | ---: | ---: |
| 64 | 0.10621 | 0.35941 | 1.20325 |
| 128 | 0.02565 | 0.37278 | 1.19599 |
| 256 | 0.02034 | 0.38762 | 1.20632 |
| 512 | 0.00173 | 0.39224 | 1.22324 |

At step 64 the donor-initialized pilot had lower held-out NLL (0.33336) than the fresh targeted replacement (0.35941), despite higher training NLL. The copied trajectory has not yet reached the second endpoint. No functional improvement follows from these likelihoods alone.

## Random replacement: the same divergence

**Held-out NLL increased by 0.05152 from step 64 to 512.** Three issues improved, nine worsened and none tied. Training NLL fell by about 95%. The random replacement and targeted replacement had nearly identical validation means at step 64. At step 512, target was lower by 0.01909, but both were worse than their own one-pass results. A single random draw and one seed cannot establish a selection advantage. Random replacement had lower off-task loss at both endpoints.

| Step | Training | Held-out maintenance | Off-task probes |
| --- | ---: | ---: | ---: |
| 64 | 0.10662 | 0.35980 | 1.02464 |
| 128 | 0.02422 | 0.37090 | 1.01959 |
| 256 | 0.01329 | 0.37448 | 1.04629 |
| 512 | 0.00521 | 0.41133 | 1.07889 |

## LoRA attempt 1 — no training result

The training connection was refused after setup because the service reported an SSH session already active. No update ran. The T4 was released, and the original step-64 state was verified again. This was a transport failure, not evidence about LoRA or GPU memory.

## LoRA attempt 2: all twelve issues worsened with more passes

**Held-out NLL increased by 0.31297 from step 64 to step 512.** None of the twelve paired issues improved or tied. LoRA had the lowest mean validation loss of the four interventions at step 64, but its mean exceeded stock (0.45289) by step 256. Training loss continued to fall while off-task loss also worsened. This is stronger evidence of overfitting on these repeated examples than for either freshly initialized channel replacement. It does not show that longer training on different data would have the same effect.

| Step | Training | Held-out maintenance | Off-task probes |
| --- | ---: | ---: | ---: |
| 64 | 0.12847 | 0.29663 | 0.93862 |
| 128 | 0.03736 | 0.35892 | 1.09732 |
| 256 | 0.02181 | 0.55797 | 1.34884 |
| 512 | 0.00304 | 0.60959 | 1.51335 |

## Copied continuation attempt 1 — no new updates

The pretrained model download ended 1,160,338,955 bytes short before training could continue. The T4 was released. The verified step-128 restart remains intact; this attempt provides no new training or validation result.

## Copied continuation attempt 2 — second transfer interruption

A different-sized transfer failed 1,401,786,326 bytes short. The worker never reached model deployment or a new update. The runtime was released. The two transport failures provide no evidence about the effect of longer training.

## Copied continuation attempt 3: the early advantage disappeared

The copied replacement resumed from step 128 without replaying an update. Training, held-out and off-task NLL at 256 were 0.02416, 0.38119 and 2.00694. At 512 they were 0.00242, 0.39372 and 2.34705. Copied began 0.02605 below fresh targeted replacement on held-out NLL at step 64 but ended 0.00149 above it. Copying closely preserved the initial function on the probes, not its behavior after optimization.

## Duration comparison

**All four interventions predicted the held-out references worse after eight passes than after one.** The table averages both wordings per issue; negative change favors longer training. Stock held-out NLL was 0.45289. These are not program pass rates.

| Intervention | Step 64 | Step 512 | Change | Improved / tied / worsened issues |
| --- | ---: | ---: | ---: | ---: |
| Targeted | 0.35941 | 0.39224 | +0.03282 | 3 / 0 / 9 |
| Random | 0.35980 | 0.41133 | +0.05152 | 3 / 0 / 9 |
| LoRA | 0.29663 | 0.60959 | +0.31297 | 0 / 0 / 12 |
| Copied | 0.33336 | 0.39372 | +0.06036 | 1 / 0 / 11 |

The pattern supports overfitting on this small repeated dataset. It does not test more diverse training data, other layers, or a different learning-rate schedule. Executing the fixed endpoints is necessary to tell whether the changes affect actual fixes.
