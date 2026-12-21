# Experiment 13C2 · Native input and output width

**COG-EXP-013C2 · MS2 · Reported** · [Experiments](../experiments.md) · [Reproduce](../reproduce.md) · [Archived evidence](../../../historical/reports/cognition/interface-width/)

> **Later evidence (2026-12-15):** [13B2](COG-EXP-013B2.md) establishes a structured baseline under a different training regime. [Journal 016](COG-J-016.md) updates the next decision, not this study’s findings.

COG-EXP-013C2 · COG-MS-002 · [Issue #94](https://github.com/AtA-Systems/trashpanda/issues/94) · [Motivation](COG-J-014.md) · [Decision](COG-J-015.md) · [Discussion #86](https://github.com/AtA-Systems/trashpanda/discussions/86)

[Frozen protocol](https://github.com/AtA-Systems/trashpanda-research/blob/58a525cba25bb7f7ac9886028d98c99687664ea7/docs/experiments/cognition-interface-width.md) · [Plan](https://github.com/AtA-Systems/trashpanda-research/blob/58a525cba25bb7f7ac9886028d98c99687664ea7/reports/cognition/interface-width/plan.json) · [Predictions and replay](https://github.com/AtA-Systems/trashpanda-research/tree/7de1487985ff84965d727c1569ba926af8a60c77/reports/cognition/interface-width) · [Full results](https://github.com/AtA-Systems/trashpanda-research/blob/7de1487985ff84965d727c1569ba926af8a60c77/reports/cognition/interface-width/summary.json)

**The 256-input, 256-output baseline led every graph group.** Doubling both widths did not restore multi-step reasoning. The most promising variable lookup result used wider input only, but varied substantially across seeds. Keep the current interface provisionally.

## What changed

Each of three seeds supplied two newly trained native anchors and two frozen English symbol decoders. Within each seed the same training stream and the same initial 512-wide recurrent body were used for all four combinations. The core and boundary adapters were trained separately in each combination, 800 updates of eight presentations per fit. There were 32 input, working and answer slots apiece, eight recurrent steps and no language encoder, memory or tool calls. The decoder internal width was 256. A width of 512 was trained from the source fields or answer symbols, not reconstructed from 256-dimensional outputs.

All six endpoint sets recovered every active field in all 384 held-out calibration presentations per set. Every classifier and decoder recovered all 18 ideal answer symbols. This tests the reference readouts, not whether the recurrent model can use those representations. The calibration examples were not used in training or final scoring.

## Paired accuracy (%)

Columns show input–output width. A success requires both English answers correct when only the request changes. Early and late indicate whether the first or second label changes in the two-hop request. Long groups prepend a common hop. Variables request two of three assigned values. Each group has 128 fresh worlds, scored in three matched runs. A change of 1/384 thus represents one world–seed pair, not an independent-world sample size of 384.

| Group | 256-256 | 256-512 | 512-256 | 512-512 | Both wide − baseline (pp, 95% CI) |
|---|---:|---:|---:|---:|---:|
| one | 73.18 | 63.80 | 30.73 | 31.25 | -41.93 [-47.60, -36.26] |
| early | 4.69 | 2.86 | 1.04 | 0.26 | -4.43 [-6.65, -2.21] |
| late | 10.68 | 3.39 | 1.56 | 2.08 | -8.59 [-12.16, -5.03] |
| variables | 4.43 | 1.30 | 14.84 | 3.39 | -1.04 [-3.55, +1.46] |
| long_early | 4.43 | 1.30 | 0.78 | 0.52 | -3.91 [-6.15, -1.66] |
| long_late | 6.51 | 1.56 | 0.52 | 0.52 | -5.99 [-8.54, -3.43] |

## Width effects (percentage points, descriptive 95% intervals)

Input and output effects average the effect of widening that side over both widths on the other side. Interaction is the input effect at 512 output minus its effect at 256 output. Intervals are over paired differences averaged across seeds within each world. They do not capture uncertainty about other training runs. No multiplicity correction. Treat rare successes and secondary contrasts as descriptive.

| Group | Input effect | Output effect | Interaction |
|---|---:|---:|---:|
| one | -37.50 [-42.05, -32.95] | -4.43 [-8.64, -0.21] | +9.90 [+1.07, +18.72] |
| early | -3.12 [-4.56, -1.69] | -1.30 [-2.82, +0.22] | +1.04 [-1.85, +3.93] |
| late | -5.21 [-7.40, -3.01] | -3.39 [-5.38, -1.39] | +7.81 [+4.15, +11.47] |
| variables | +6.25 [+4.27, +8.23] | -7.29 [-9.49, -5.10] | -8.33 [-12.74, -3.93] |
| long_early | -2.21 [-3.63, -0.79] | -1.69 [-2.94, -0.45] | +2.86 [+0.35, +5.38] |
| long_late | -3.52 [-5.04, -1.99] | -2.47 [-3.88, -1.07] | +4.95 [+2.13, +7.76] |

* The primary early and late input effects were both negative. The output effect was negative on late choices and inconclusive on early choices. On late choices, widening just the output changed 10.68% to 3.39% with narrow input but 1.56% to 2.08% with wide input. The interaction does not mean the wide/wide cell won.
* One hop: the 256/256 cell got 281/384 pairs right; 512/512 got 120. On two-hop early choices those counts fell to 18 and 1; on late choices, 41 and 8. The low two-hop scores limit what this comparison can establish about representational capacity.
* Variables: the 512/256 cell got 3, 45 and 9 pairs correct by seed. Its mean of 14.84% is not a reliable lookup capability. The highest mean on this control and the graph results point in different directions.

## Readouts and variation across runs (%)

State columns require the mean-state classifier to recover both correct nodes at the indicated supervised hop. Slot 8 uses the answer classifier at the last step. Output at hop count uses the decoder at the graph's nominal path length; individual at 8 scores questions separately. The last column returns to paired accuracy at step eight. No decoder exhausted its token budget.

| Group | Widths | State 1 | State 2 | State 3 | Slot 8 | Output at hop count | Individual at 8 | Both at 8 by seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| one | 256-256 | 22.40 | — | — | 75.78 | 19.27 | 86.59 | 75.78 / 68.75 / 75.00 |
| one | 256-512 | 17.97 | — | — | 71.09 | 12.76 | 81.90 | 55.47 / 57.03 / 78.91 |
| one | 512-256 | 8.59 | — | — | 36.20 | 8.85 | 64.45 | 35.16 / 19.53 / 37.50 |
| one | 512-512 | 15.62 | — | — | 45.83 | 6.25 | 60.94 | 19.53 / 39.84 / 34.38 |
| early | 256-256 | 3.91 | 2.86 | — | 7.81 | 0.52 | 32.42 | 3.12 / 6.25 / 4.69 |
| early | 256-512 | 5.73 | 2.34 | — | 7.81 | 0.78 | 23.70 | 1.56 / 6.25 / 0.78 |
| early | 512-256 | 0.52 | 0.78 | — | 3.12 | 1.82 | 20.96 | 0.00 / 2.34 / 0.78 |
| early | 512-512 | 5.21 | 1.82 | — | 2.86 | 0.52 | 15.62 | 0.78 / 0.00 / 0.00 |
| late | 256-256 | 23.18 | 8.59 | — | 15.62 | 2.86 | 34.51 | 9.38 / 12.50 / 10.16 |
| late | 256-512 | 29.95 | 7.55 | — | 9.38 | 1.56 | 21.22 | 0.78 / 7.03 / 2.34 |
| late | 512-256 | 23.96 | 1.56 | — | 3.65 | 1.04 | 22.79 | 1.56 / 1.56 / 1.56 |
| late | 512-512 | 26.30 | 4.95 | — | 6.25 | 0.52 | 14.97 | 0.78 / 3.91 / 1.56 |
| variables | 256-256 | — | — | — | 5.73 | — | 30.99 | 3.91 / 4.69 / 4.69 |
| variables | 256-512 | — | — | — | 6.77 | — | 21.35 | 1.56 / 1.56 / 0.78 |
| variables | 512-256 | — | — | — | 18.75 | — | 37.76 | 2.34 / 35.16 / 7.03 |
| variables | 512-512 | — | — | — | 12.76 | — | 22.66 | 0.00 / 8.59 / 1.56 |
| long_early | 256-256 | 24.74 | 4.69 | 1.56 | 5.99 | 2.08 | 24.74 | 3.12 / 4.69 / 5.47 |
| long_early | 256-512 | 22.92 | 3.91 | 4.43 | 4.95 | 0.52 | 14.97 | 0.00 / 3.91 / 0.00 |
| long_early | 512-256 | 23.44 | 1.04 | 2.08 | 0.52 | 0.52 | 20.05 | 0.00 / 0.78 / 1.56 |
| long_early | 512-512 | 19.53 | 1.82 | 3.65 | 2.08 | 0.00 | 12.11 | 0.00 / 1.56 / 0.00 |
| long_late | 256-256 | 22.40 | 12.76 | 6.77 | 6.77 | 4.43 | 23.70 | 0.78 / 10.94 / 7.81 |
| long_late | 256-512 | 22.40 | 13.28 | 6.25 | 6.77 | 1.82 | 14.19 | 2.34 / 2.34 / 0.00 |
| long_late | 512-256 | 20.83 | 8.85 | 1.30 | 2.08 | 1.04 | 17.71 | 0.00 / 0.78 / 0.78 |
| long_late | 512-512 | 23.70 | 10.94 | 2.86 | 4.43 | 1.04 | 12.63 | 0.00 / 1.56 / 0.00 |

At 256/256 on late two-hop requests the final slot classifier got 60/384 pairs right, the decoder 41, and both 29. Disagreement between readouts matters, but neither one reliably solved the requests. No single module can be blamed from these probes alone.

## Resources and scope

| Input–output | Core incl. adapters | Input adapter | Answer adapter | Counted GFLOP/update |
|---|---:|---:|---:|---:|
| 256–256 | 6,027,522 | 131,584 | 131,328 | 48.79 |
| 256–512 | 6,158,850 | 131,584 | 262,656 | 48.99 |
| 512–256 | 6,158,594 | 262,656 | 131,328 | 48.83 |
| 512–512 | 6,289,922 | 262,656 | 262,656 | 49.04 |

Each fit also had a 9,234-parameter auxiliary head. [Calibration and endpoint costs](https://github.com/AtA-Systems/trashpanda-research/blob/7de1487985ff84965d727c1569ba926af8a60c77/reports/cognition/interface-width/calibration.json) and [training curves](https://github.com/AtA-Systems/trashpanda-research/blob/7de1487985ff84965d727c1569ba926af8a60c77/reports/cognition/interface-width/training.json) are published. Twelve sealed fits, 18,432 final answers and 147,456 decoded step outputs including finals. Total 2,922.8 seconds on local CPU with overlapping workers; peak process RSS 1,976,916 KiB. No paid accelerator. Forward/backward operation counts omit optimizer and endpoint training. The memory-free execution omits fully masked positions and unnecessary intermediate answer computation during fitting; the symmetric objective and active gradients were checked against the original implementation. Do not compare raw throughput or accuracy directly with 13C's historical pretrained endpoints. The result is conditional on this training budget and these native anchor/adapter choices, not a universal limit on width.
