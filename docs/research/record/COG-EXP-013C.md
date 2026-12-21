# Experiment 13C · Core width versus training duration

**COG-EXP-013C · MS2 · Reported** · [Experiments](../experiments.md) · [Reproduce](../reproduce.md) · [Archived evidence](../../../historical/reports/cognition/core-capacity/)

> **Later evidence (2026-12-15):** [13B2](COG-EXP-013B2.md) establishes a structured baseline under a different training regime. [Journal 016](COG-J-016.md) updates the next decision, not this study’s findings.

COG-EXP-013C · COG-MS-002 · [Issue #93](https://github.com/AtA-Systems/trashpanda/issues/93) · [Motivation](COG-J-013.md) · [Decision and next hypothesis](COG-J-014.md) · [Discussion #86](https://github.com/AtA-Systems/trashpanda/discussions/86)

[Frozen protocol](https://github.com/AtA-Systems/trashpanda-research/blob/92575ef22b9b9d4a92932afce789e063784989c5/docs/experiments/cognition-core-capacity.md) · [Plan](https://github.com/AtA-Systems/trashpanda-research/blob/92575ef22b9b9d4a92932afce789e063784989c5/reports/cognition/core-capacity/plan.json) · [Predictions and replay](https://github.com/AtA-Systems/trashpanda-research/tree/e10bfb85bda8d6decde0d2cb4e3fa799fc0fc887/reports/cognition/core-capacity) · [Full diagnostics](https://github.com/AtA-Systems/trashpanda-research/blob/e10bfb85bda8d6decde0d2cb4e3fa799fc0fc887/reports/cognition/core-capacity/summary.json)

**A wider core helped one-hop label selection after 800 updates. Neither primary two-hop test showed a clear benefit.** The smaller core trained longer was better on one-hop questions at approximately equal counted training compute. The 256-dimensional external interface did not change.

## Design

Three original M1 endpoint sets, each with two freshly initialized cores. We deliberately discarded both original cores and state classifiers to avoid comparing an experienced small model with a new large one. Each width received the same paired stream within a seed; streams differed between seeds. The frozen structured projection and English decoder were identical within each comparison. No language encoder, retrieval or tools. Mixed fact/query inputs, 32 input slots, 32 working slots, 32 answer slots and eight recurrent applications of the same weights.

| Internal width | FFN | Core including adapters | Trainable including state head | Counted GFLOP/update |
|---|---:|---:|---:|---:|
| 256 | 1,024 | 1,703,426 | 1,708,052 | 27.72 |
| 512 | 2,048 | 6,027,522 | 6,036,756 | 100.52 |

Each update contained four contrasting pairs, one per training task. One-hop requests select different labels. Early and late two-hop pairs change either the first or the second label on a graph with four leaves; evaluation holds out four-label sets. The long groups prepend a common hop. Variables ask for two keys among three assignments. All worlds were fresh. Both requests must be answered correctly by the English decoder after eight steps. Each test group contains 128 independent base worlds, each repeated across three runs.

## Results

Column names are **internal width–updates**. Entries are both-correct percentages. Differences are percentage points with descriptive 95% intervals after averaging matched seed differences within each world. These intervals condition on the three runs, not future training seeds. Rare successes and zero variance deserve caution. No multiplicity adjustment.

| Group | 256-200 | 256-725 | 256-800 | 512-200 | 512-800 | Width at 800 (pp, 95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| one | 0.78 | 28.91 | 41.15 | 0.78 | 61.98 | +20.83 [+14.60, +27.07] |
| early | 0.00 | 1.30 | 2.86 | 0.00 | 2.86 | +0.00 [-2.17, +2.17] |
| late | 0.26 | 1.04 | 3.65 | 0.78 | 4.43 | +0.78 [-1.97, +3.54] |
| variables | 0.52 | 9.11 | 18.23 | 0.52 | 15.89 | -2.34 [-6.64, +1.95] |
| long_early | 0.00 | 0.00 | 1.04 | 0.00 | 2.08 | +1.04 [-0.72, +2.81] |
| long_late | 0.00 | 1.30 | 1.82 | 0.00 | 3.39 | +1.56 [-0.71, +3.84] |

The two primary contrasts at 800 updates were **0.00 points** for early and **+0.78** for late. Both intervals include zero. On the secondary one-hop control all three seed differences favored width, but unevenly. The larger core got 238 of 384 pairs right versus 158, a gain of 80. More parameters did not reliably solve path composition.

## Duration and approximate compute matching

| Group | Width at 200 | Wide 200 − small 725 | Duration, small | Duration, wide |
|---|---:|---:|---:|---:|
| one | +0.00 [-1.26, +1.26] | -28.12 [-32.56, -23.69] | +40.36 [+35.41, +45.31] | +61.20 [+56.74, +65.65] |
| early | +0.00 [+0.00, +0.00] | -1.30 [-2.64, +0.03] | +2.86 [+1.24, +4.49] | +2.86 [+1.24, +4.49] |
| late | +0.52 [-0.50, +1.54] | -0.26 [-1.41, +0.88] | +3.39 [+1.49, +5.28] | +3.65 [+1.44, +5.85] |
| variables | +0.00 [-0.72, +0.72] | -8.59 [-11.69, -5.50] | +17.71 [+14.16, +21.25] | +15.36 [+12.05, +18.68] |
| long_early | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +1.04 [+0.03, +2.05] | +2.08 [+0.68, +3.49] |
| long_late | +0.00 [+0.00, +0.00] | -1.30 [-2.43, -0.18] | +1.82 [+0.50, +3.14] | +3.39 [+1.36, +5.41] |

The compute comparison uses 200 wide updates (20.105 trillion counted operations) versus 725 small updates (20.101 trillion). It matches supported forward/backward operations, not wall time, training examples, optimizer overhead or every hardware instruction. The smaller model saw 5,800 presentations versus 1,600. Longer runs also use more distinct examples. The advantage of width at 800 updates should not be read as an advantage at fixed cost.

## Stepwise checks at 800 updates

State columns require correct state classifier predictions for both requests at the corresponding supervised hop. Slot 8 reads the final answer through the frozen classifier. Output at hop count uses the actual decoder at the step matching path length. Lost and gained are percentages of **all** pairs crossing from correct to incorrect or vice versa between that fixed step and step eight. Variable state supervision describes assignments rather than query choices.

| Group | Width | State 1 | State 2 | State 3 | Slot 8 | Output at hop count | Lost by 8 | Gained by 8 | Both at 8, by seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| one | 256 | 11.46 | — | — | 51.82 | 13.02 | 3.12 | 31.25 | 54.69 / 28.91 / 39.84 |
| one | 512 | 14.32 | — | — | 67.19 | 9.64 | 1.56 | 53.91 | 67.19 / 78.12 / 40.62 |
| early | 256 | 2.34 | 1.82 | — | 4.43 | 1.56 | 1.04 | 2.34 | 6.25 / 0.78 / 1.56 |
| early | 512 | 2.86 | 2.08 | — | 5.99 | 2.60 | 1.82 | 2.08 | 4.69 / 2.34 / 1.56 |
| late | 256 | 34.11 | 4.69 | — | 6.77 | 2.08 | 1.30 | 2.86 | 7.03 / 0.78 / 3.12 |
| late | 512 | 32.55 | 5.73 | — | 11.72 | 3.91 | 2.34 | 2.86 | 6.25 / 5.47 / 1.56 |
| variables | 256 | — | — | — | 22.40 | — | — | — | 28.12 / 22.66 / 3.91 |
| variables | 512 | — | — | — | 21.09 | — | — | — | 5.47 / 3.12 / 39.06 |
| long_early | 256 | 24.74 | 1.30 | 2.34 | 2.60 | 0.78 | 0.52 | 0.78 | 2.34 / 0.00 / 0.78 |
| long_early | 512 | 23.44 | 2.60 | 3.91 | 3.65 | 1.04 | 0.52 | 1.56 | 3.12 / 3.12 / 0.00 |
| long_late | 256 | 20.05 | 9.11 | 4.43 | 6.25 | 1.04 | 0.52 | 1.30 | 1.56 / 0.78 / 3.12 |
| long_late | 512 | 24.74 | 12.76 | 5.99 | 7.81 | 2.60 | 0.26 | 1.04 | 5.47 / 3.12 / 1.56 |

* For one-hop requests the large core's decoder improved from 9.64% at step one to 61.98% at step eight. It gained 207 pairs and lost 6. Stopping at the nominal hop count would have hurt, not helped.
* In late two-hop requests, the wide model's final slot classifier got 45/384 pairs right while the English output got 17/384. There were 33 classifier-only successes and 5 decoder-only successes. This is a disagreement between two readouts, not proof of a decoder bug. Even the slot classifier usually failed.
* In early two-hop requests, the wide model's first supervised state was correct for both questions on just 2.86% of trials. Failure was visible before final decoding. A readout cannot establish which internal algorithm was used.

## Cost and limits

Six uninterrupted CPU fits, 15 sealed snapshots, 23,040 final decoded answers and 184,320 decoded step outputs including the finals. Elapsed 2,283.5 seconds with two workers; peak process RSS 2,159,384 KiB. Small fits took 291–318 seconds each, wide fits 873–896 seconds, with overlap. No paid accelerators or deployed weights. [Training curves](https://github.com/AtA-Systems/trashpanda-research/blob/e10bfb85bda8d6decde0d2cb4e3fa799fc0fc887/reports/cognition/core-capacity/training.json) report 50-update loss means.

13B continued pretrained cores; 13C did not. The variable results are not a retention comparison. The same learning rate may not suit both widths. Neither test establishes a capacity ceiling or whether the external interface is too narrow. [Journal 014](COG-J-014.md) separates those questions.
