# 13B2 · Can the original-width core serve as a structured control?

**COG-EXP-013B2 · MS2 · Inconclusive convergence** · [Experiments](../experiments.md) · [Reproduce](../reproduce.md) · [Archived evidence](../../../historical/reports/cognition/query-roles-redo/)

COG-MS-002 · COG-RQ-006 · [Publication #95](https://github.com/AtA-Systems/trashpanda/issues/95) · [Research PR #7](https://github.com/AtA-Systems/trashpanda-research/pull/7) · [Original 13B](COG-EXP-013B.md) · [Decision](COG-J-016.md) · [Discussion #86](https://github.com/AtA-Systems/trashpanda/discussions/86)

**Yes, for the one- and two-hop tasks.** This is a structured-input reference for language integration, not evidence that a language encoder or replacement decoder already works. Published retrospectively on 2026-12-15. The two decisions below are distinct.

## Training did not pass the common convergence rule

[Protocol and continuation decisions](https://github.com/AtA-Systems/trashpanda-research/blob/fde3f5af8f25854b9e36e93e03ae5f2522422afc/docs/experiments/cognition-query-roles-redo.md) · [All 40 rounds](https://github.com/AtA-Systems/trashpanda-research/blob/fde3f5af8f25854b9e36e93e03ae5f2522422afc/reports/cognition/query-roles-redo/10000/curve.json)

Original 13B trained for 400 updates with a frozen M1 projection and decoder. Here each of three seeds supplied identical fresh tensors to the two layouts. Both learned their actual input schema, including all evaluated positions. The query was either on the fact rows or in a separate bank; information, masks, capacity, eight iterations, paired stream and objectives matched. The 256-wide core had 1.70M parameters; 2.91M were in the optimizer inventory. The active paths were trained together, not independently. Neither the discarded CPU start nor prior M1 fits supplied weights.

Mixed learned earlier. The T4 runs stopped at 4,500, 7,000 and 10,000 updates; the latter two were separately authorized continuations after validation review. At 10,000 both layouts had 100% on both controls. Four of six fits met the three-check loss stability rule. No window passed all conditions simultaneously. **The training study remains inconclusive.**

![Validation trajectories](https://raw.githubusercontent.com/AtA-Systems/trashpanda-research/fde3f5af8f25854b9e36e93e03ae5f2522422afc/reports/cognition/query-roles-redo/validation-curves.png)

## Separate fixed-budget evaluation

[Evaluation protocol](https://github.com/AtA-Systems/trashpanda-research/blob/fde3f5af8f25854b9e36e93e03ae5f2522422afc/docs/experiments/cognition-query-roles-fixed.md) · [Evidence, budgets and replay](https://github.com/AtA-Systems/trashpanda-research/tree/fde3f5af8f25854b9e36e93e03ae5f2522422afc/reports/cognition/query-roles-redo) · [Summary](https://github.com/AtA-Systems/trashpanda-research/blob/fde3f5af8f25854b9e36e93e03ae5f2522422afc/reports/cognition/query-roles-redo/fixed/summary.json)

After reviewing validation, we separately authorized one evaluation of all six terminal checkpoints. The test had not been scored. Both answers had to be correct on each of 128 new worlds per task. The two primary effects are separate minus mixed in percentage points. Descriptive 95% intervals average the three seeds within each world. They do not capture seed uncertainty or adjust for multiple comparisons.

| Task | Mixed | Separate | Difference [interval] |
|---|---:|---:|---:|
| Lookup | 100% | 100% | 0 [0, 0] |
| One hop | 100% | 100% | 0 [0, 0] |
| Two hops, early | 98.96% | 99.74% | +0.78 [−0.36, +1.92] |
| Two hops, late | 98.18% | 99.74% | +1.56 [+0.14, +2.99] |
| Three hops, early | 40.89% | 39.32% | −1.56 [−8.69, +5.57] |
| Three hops, late | 47.66% | 44.53% | −3.13 [−10.13, +3.88] |

Only the late two-hop interval excludes zero. Requiring correctness on both questions plus relevant and irrelevant fact edits gives 98.70%/96.88% for mixed early/late versus 99.74%/99.74% for separate. Both can bind questions to new fact sets; neither reliably handles the longer graphs. The extra hop also changes graph size, prefix and path-field usage. Intermediate readouts are not causal evidence of traversal. [Next proposal](COG-J-017.md): measure what survives independent language interfaces, not whether this is a universal reasoning algorithm.
