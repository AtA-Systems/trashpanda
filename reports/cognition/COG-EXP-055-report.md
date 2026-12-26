# One-pass specialization of the 0.5B coder

Owner: [COG-EXP-055](../../docs/research/record/COG-EXP-055.md)

Mean negative log likelihood of the reference assistant answer in nats per token, including EOS. Lower is better. Coding averages the two prompts for each of 12 issues. Translation and facts comprise three probes each; English and reasoning six each. These are inspected development measurements, **not** execution scores. All arms start from stock FP32; no pilot weights are reused.

| Arm and step | Coding | English | Reasoning | Portuguese | Japanese | Facts | Translation and facts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 0.67935 | 1.77094 | 1.83783 | 0.37912 | 1.45054 | 3.36187 | 1.73051 |
| Refined 64 | 0.62656 | 1.76760 | 1.82247 | 0.38987 | 1.45683 | 3.36262 | 1.73644 |
| Refined 256 | 0.51690 | 1.67813 | 1.78675 | 0.39588 | 1.46611 | 3.30887 | 1.72362 |
| Matched random 64 | 0.60564 | 1.74347 | 1.70132 | 0.38500 | 1.43904 | 3.30341 | 1.70915 |
| Matched random 256 | 0.51774 | 1.66154 | 1.64858 | 0.37792 | 1.39205 | 3.16758 | 1.64585 |
| Original target 64 | 0.53038 | 1.81600 | 1.39423 | 0.37920 | 1.31879 | 2.31303 | 1.33701 |
| Original target 256 | 0.49083 | 2.10204 | 1.73377 | 0.38880 | 1.34486 | 2.20172 | 1.31179 |

## Refined selection

[Direct updates to 054 selected values](COG-EXP-055-refined.json) lowered coding NLL versus stock by 0.05279 at 64 and 0.16245 at 256 (23.9% below stock). Both comparisons and the 256 versus 64 comparison improved on 12 issues, tied on zero and worsened on zero. All 2,903,040 selected coordinates changed by step 256. English and reasoning reference losses also fell. The slight pooled off-task improvement conceals higher Portuguese and Japanese losses, offset by lower factual loss. This does not show that translation capacity was converted into coding ability. Learning the expected two-file answer format could contribute to the coding change.

The worker took 173.76 seconds including loading, diagnostics and transport. The updates themselves took 14.01 seconds through 64 and 56.33 seconds through 256. Peak allocation was 2.96 GiB. Mean observed training loss through the two boundaries was 0.29541 and 0.27088 respectively; those averages cover different examples.

## Layer-matched random control

**The refined selection missed the registered joint criterion.** At 256 it had slightly lower coding loss than [matched random editing](COG-EXP-055-matched.json) (−0.00084, six issues better, none tied, six worse), but higher English (+0.01659) and reasoning (+0.13816) loss. All three translation/fact subgroup means favored the control. At 64, random had lower coding loss by 0.02091 and led on all 12 issues. These comparisons do not establish equivalence or a difference in executable behavior.

Matched random improved all 12 issues versus stock at each boundary and all 12 from 64 to 256. Its final reduction versus stock was 0.16160, compared with 0.16245 for refined. Most of the observed coding loss reduction therefore did not require choosing the particular high-contrast channels. Both arms used the refined layer distribution; this comparison does not isolate the benefit of concentrating the budget late in the decoder.

The control changed 2,903,039 selected coordinates by step 256. Worker time 167.69 seconds, update time 14.12/56.10 seconds through 64/256, peak 2.96 GiB. Cumulative training loss means 0.28868/0.26242.

## Original selection across all 24 layers

[Editing 45 targeted channels per layer](COG-EXP-055-target.json) reduced coding loss versus stock by 0.14897 at 64 and 0.18851 at 256, with all 12 issues improving at each boundary. From 64 to 256, 11 improved and one worsened. At 256 coding loss was 0.02607 lower than refined (11 better, zero tied, one worse). The masks differ in both channel choice and distribution across layers; neither refined nor its matched random draw is the uniform allocation control.

The improvement came with a trade-off. English loss rose from 1.77094 to 2.10204. Reasoning loss remained below stock but rose from 1.39423 at step 64 to 1.73377 at 256. The pooled translation and facts improvement was concentrated in factual answers. No generated program was evaluated here.

2,903,038 coordinates changed by step 256. Worker time 175.10 seconds, update time 14.29/58.17 seconds through 64/256, peak 2.97 GiB. Cumulative training loss means 0.23634/0.22449.
