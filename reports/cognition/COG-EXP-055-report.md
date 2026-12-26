# One-pass specialization of the 0.5B coder

Owner: [COG-EXP-055](../../docs/research/record/COG-EXP-055.md)

Mean negative log likelihood of the reference assistant answer in nats per token, including EOS. Lower is better. Coding averages the two prompts for each of 12 issues. Translation and facts comprise three probes each; English and reasoning six each. These are inspected development measurements, **not** execution scores. All arms start from stock FP32; no pilot weights are reused.

| Arm and step | Coding | English | Reasoning | Portuguese | Japanese | Facts | Translation and facts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 0.67935 | 1.77094 | 1.83783 | 0.37912 | 1.45054 | 3.36187 | 1.73051 |
| Refined 64 | 0.62656 | 1.76760 | 1.82247 | 0.38987 | 1.45683 | 3.36262 | 1.73644 |
| Refined 256 | 0.51690 | 1.67813 | 1.78675 | 0.39588 | 1.46611 | 3.30887 | 1.72362 |

## Refined selection

[Direct updates to 054 selected values](COG-EXP-055-refined.json) lowered coding NLL versus stock by 0.05279 at 64 and 0.16245 at 256 (23.9% below stock). Both comparisons and the 256 versus 64 comparison improved on 12 issues, tied on zero and worsened on zero. All 2,903,040 selected coordinates changed by step 256. English and reasoning reference losses also fell. The slight pooled off-task improvement conceals higher Portuguese and Japanese losses, offset by lower factual loss. This does not show that translation capacity was converted into coding ability. Learning the expected two-file answer format could contribute to the coding change.

The worker took 173.76 seconds including loading, diagnostics and transport. The updates themselves took 14.01 seconds through 64 and 56.33 seconds through 256. Peak allocation was 2.96 GiB. Mean observed training loss through the two boundaries was 0.29541 and 0.27088 respectively; those averages cover different examples.
