# Experiment 12B · What survives the interface, and does the core use it?

**COG-EXP-012B · MS2 · Reported** · [Experiments](../experiments.md) · [Reproduce](../reproduce.md) · [Archived evidence](../../../historical/reports/cognition/slot-fidelity/)

COG-EXP-012B · COG-MS-002 · COG-RQ-006 · [Issue #90](https://github.com/AtA-Systems/trashpanda/issues/90) · [Decision](COG-J-011.md) · [Parent study](COG-EXP-012.md)

[Protocol](https://github.com/AtA-Systems/trashpanda-research/blob/9f7795c9375283ac43656ed2c650c785a6e0caba/docs/experiments/cognition-slot-fidelity.md) · [Plan](https://github.com/AtA-Systems/trashpanda-research/blob/9f7795c9375283ac43656ed2c650c785a6e0caba/reports/cognition/slot-fidelity/plan.json) · [Predictions and replay](https://github.com/AtA-Systems/trashpanda-research/tree/edba940cfaad3d0811f12ddea20807f0c4a3c1d2/reports/cognition/slot-fidelity) · [All 90 cells](https://github.com/AtA-Systems/trashpanda-research/blob/edba940cfaad3d0811f12ddea20807f0c4a3c1d2/reports/cognition/slot-fidelity/summary.json)

**Two distinct failures emerged.** The text encoders often fail to deliver intact facts in the expected slots. Separately, even with structured input, the frozen system usually gives the same answer when the requested destination changes.

## One graph, two questions

We added one extra edge at the last decision. In a convergent graph both labels lead to the same destination. In a fork they lead to different destinations. With structured input, accuracy was **96.88% on convergent graphs and 46.53% on forks**. The stronger test holds the entire fork fixed and changes only the final requested label.

| Input | Answer changed | Both answers correct |
|---|---:|---:|
| Structured | 46/576 (7.99%) | 20/576 (3.47%) |
| English | 38/576 (6.60%) | 1/576 (0.17%) |
| English, correct mask | 35/576 (6.08%) | 2/576 (0.35%) |

These are 96 graphs × 3 checkpoints × 2 wordings, not 576 independent graphs. Structured input is repeated across wordings. In a post-hoc count, 486 of 576 structured pairs returned the same one of the two valid destinations twice. Such behavior scores one correct answer per pair without discriminating the questions. This is consistent with an endpoint shortcut, not proof of the specific algorithm used.

**Post-hoc calibration check.** Counting each graph once per checkpoint rather than twice for identical structured inputs leaves 288 pairs. Both questions had every field recovered in 287 of them. Within those 287, the system gave the same answer 264 times and got both right only 10 times (5, 3 and 2 by seed). This rules out the few reference readout errors as an explanation for the pattern. It does not localize the downstream failure to one module.

## Where the facts break

The structured projection reproduced all active fields in 3,452/3,456 presentations; English in 515 and Spanish in 499. All groups passed the 95% ordered-fact calibration criterion. No decoder exhausted its budget.

On ordinary chains the English readout recovered 80.16% of edge labels somewhere in their column, yet only 39.40% of whole facts anywhere and 31.76% at the expected position. Reordering intact facts cannot explain the whole deficit. At two hops, changing only the wording dropped ordered English facts from 100% to 6.25%. At six hops even familiar wording yielded just 0.17%. These are failures against this interface contract, not a claim that the language models contain no other useful representations.

Correct early rows raised chain accuracy by 11.63 points; correct late rows did not reliably help. For `set`, early rows **hurt** by 6.94 points despite beating the wrong donor; late rows helped by 13.54. For `copy`, early rows helped by 4.69 points. No blanket choice of half fixes the interface. Even fully structured `set` and `copy` achieved only 60.76% and 74.31%.

## What we held fixed

480 new worlds disjoint from M1 and Experiment 12, 96 in each group. At depths 2, 4 and 6 we balanced the eight answers. Both templates, three frozen checkpoints, eight recurrent steps, English output. No training, tools, memory or selection. The CPU run took 413.8 seconds; the three model hashes matched Experiment 12 before and after inference. No paid GPU. These are within-study comparisons, not claims of device parity.

## Field recovery (%)

The same frozen head reads each structured or learned slot at reference-valid positions. A fact is an operation and its operands plus edge label where applicable. Ordered accuracy requires the correct tuple at its intended position; bag recall allows that tuple anywhere, counting duplicates only once per occurrence. These are per-presentation fractions, not a pool weighted by sequence length. Exact requires every field of every active row, including query fields.

| Group | anchor.fact_ordered | en.fact_ordered | en.fact_bag | es.fact_ordered | es.fact_bag | en.all_exact | es.all_exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| chain | 100.00 | 31.76 | 39.40 | 31.51 | 41.45 | 22.40 | 19.97 |
| converge | 100.00 | 20.57 | 30.67 | 21.54 | 33.01 | 0.00 | 0.00 |
| fork | 100.00 | 20.55 | 30.41 | 19.81 | 31.39 | 0.00 | 0.00 |
| set | 100.00 | 49.02 | 69.79 | 50.67 | 68.19 | 33.68 | 33.33 |
| copy | 100.00 | 57.28 | 63.02 | 55.64 | 60.58 | 33.33 | 33.33 |

English field breakdown. Left is source or assigned variable, operand is destination or RHS, query is start or requested variable. Bag scores here test individual symbols rather than complete facts.

| Group | en.op | en.left | en.left_bag | en.operand | en.operand_bag | en.query |
|---|---:|---:|---:|---:|---:|---:|
| chain | 86.11 | 41.55 | 74.19 | 42.03 | 65.78 | 55.09 |
| converge | 77.20 | 32.91 | 62.44 | 29.61 | 53.32 | 46.55 |
| fork | 77.20 | 34.80 | 62.28 | 25.84 | 51.55 | 47.20 |
| set | 86.15 | 70.54 | 83.12 | 55.73 | 79.18 | 78.85 |
| copy | 81.99 | 72.44 | 82.31 | 64.34 | 72.15 | 47.80 |

## English answer accuracy (%)

`anchor` supplies all structured rows. `natural` uses the ordinary English encoder. `matched` gives that encoder the true validity mask. From this last baseline we replaced half the active rows with corresponding structured rows, or with a different world's rows in the same condition. The late half gets one extra row on odd lengths. Graph row order is shuffled; early does not mean the first hop.

| Group | anchor | natural | matched | early | late | wrong_early | wrong_late |
|---|---:|---:|---:|---:|---:|---:|---:|
| chain | 93.40 | 39.93 | 39.93 | 51.56 | 39.76 | 18.58 | 13.89 |
| converge | 96.88 | 24.31 | 26.22 | 42.19 | 59.90 | 17.53 | 13.54 |
| fork | 46.53 | 16.84 | 19.70 | 24.83 | 31.34 | 12.24 | 13.19 |
| set | 60.76 | 45.14 | 45.14 | 38.19 | 58.68 | 29.17 | 14.93 |
| copy | 74.31 | 67.71 | 66.84 | 71.53 | 64.41 | 13.54 | 41.84 |

Gains relative to matched input and differences from wrong donors (percentage points, descriptive world-clustered 95% intervals, conditional on these models; no multiplicity adjustment). Shared donors can couple worlds. A wrong donor damaging an answer alone would not show a rescue.

| Group | Early gain | Late gain | Early vs wrong | Late vs wrong |
|---|---:|---:|---:|---:|
| chain | +11.63 [+6.99, +16.27] | -0.17 [-5.00, +4.65] | +32.99 [+24.91, +41.07] | +25.87 [+19.71, +32.02] |
| converge | +15.97 [+10.40, +21.55] | +33.68 [+25.84, +41.53] | +24.65 [+18.36, +30.94] | +46.35 [+39.22, +53.48] |
| fork | +5.12 [+2.46, +7.79] | +11.63 [+9.21, +14.06] | +12.59 [+8.79, +16.39] | +18.14 [+14.08, +22.20] |
| set | -6.94 [-13.00, -0.89] | +13.54 [+8.04, +19.04] | +9.03 [+1.52, +16.54] | +43.75 [+35.23, +52.27] |
| copy | +4.69 [+1.35, +8.03] | -2.43 [-7.55, +2.69] | +57.99 [+49.64, +66.34] | +22.57 [+15.61, +29.53] |

## Limits

The probe was itself used in language training. Low readout accuracy does not establish that information is irrecoverable by every reader. Structured substitutions change several fields and the representation at once; they do not isolate an individual causal field. Forks and convergent graphs are both unfamiliar. The latter control token and slot counts, not the distribution of destination symbols. Even passing the fork test could mean matching the last label alone. Variable depth counts instructions, not dependency length. Spanish replicates field readout only.

[Illustrated problem](../understand.md) · [Local evidence](../../../historical/reports/cognition/slot-fidelity/README.md) · [Protocol](../../../historical/docs/experiments/cognition-slot-fidelity.md)
