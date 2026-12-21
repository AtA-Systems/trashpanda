# Experiment 13B · Separate query slots at fixed capacity

**COG-EXP-013B · MS2 · Reported** · [Experiments](../experiments.md) · [Reproduce](../reproduce.md) · [Archived evidence](../../../historical/reports/cognition/query-roles/)

> **Looking for the 13B redo? [Read the 13B2 results and learning curves →](COG-EXP-013B2.md)**
>
> This page records the original 400-update experiment. The fresh-start redo reached 10,000 updates. The convergence rule was not met, but a separately authorized fixed-budget test found 98.18–99.74% paired accuracy on two-hop graphs. [Why this changes the next experiment](COG-J-016.md).

COG-EXP-013B · COG-MS-002 · [Issue #92](https://github.com/AtA-Systems/trashpanda/issues/92) · [Motivation](COG-J-012.md) · [Decision and capacity hypothesis](COG-J-013.md) · [Discussion #86](https://github.com/AtA-Systems/trashpanda/discussions/86)

[Frozen protocol](https://github.com/AtA-Systems/trashpanda-research/blob/ceb425abeca29dd91a67f2bb893de7b2c4bdd31c/docs/experiments/cognition-query-roles.md) · [Plan](https://github.com/AtA-Systems/trashpanda-research/blob/ceb425abeca29dd91a67f2bb893de7b2c4bdd31c/reports/cognition/query-roles/plan.json) · [Evidence and replay](https://github.com/AtA-Systems/trashpanda-research/tree/9e4ec2acc24e24c0e6d9a75a0d6a155b5d678755/reports/cognition/query-roles) · [Parameter inventory](https://github.com/AtA-Systems/trashpanda-research/blob/9e4ec2acc24e24c0e6d9a75a0d6a155b5d678755/reports/cognition/query-roles/parameters.json)

**Moving query fields into their own slots did not improve graph performance.** On two-hop worlds with unfamiliar four-label sets, each separated condition solved just 1 of 384 graph–checkpoint pairs. Direct variable lookup was nearly perfect in both arms. This is evidence against this particular rearrangement at the tested budget, not against all explicit query mechanisms.

## What was held fixed

Each original M1 checkpoint supplied two copies, both trained on the same 3,200 worlds and 6,400 presentations over 400 updates. Each active fact at position i was matched with a valid `get` row at i+16. Mixed rows kept the query with the fact and used blank get payloads. Split rows moved only the start/target and requested label into those get slots. Both used identical masks, the frozen projection, eight recurrent steps and the frozen English decoder. Neither used a language encoder, tools or memory. The treatment changed which fields the projection sees together, not the number of parameters or active rows. Both banks were always available; no selector or query-specific attention was added.

A test world supplies two requests A and B with different correct answers. The primary metric is **both correct (%)**. Early and late indicate which of two requested labels changes. Long groups add a shared prefix hop. Variable worlds ask for two of three assignments. Two-hop graphs have four leaves with repeated second-hop labels. Each group contains 128 fresh worlds evaluated at all three seeds, not 384 independent worlds. Differences are separate minus mixed. Intervals average the checkpoint differences within each world first and are descriptive, without multiplicity adjustment. The two primary groups are early and late. Rare successes and seed variability warrant caution with normal intervals.

| Group | Mixed | Separate | Difference (pp, 95% CI) |
|---|---:|---:|---:|
| one | 11.98 | 7.55 | -4.43 [-8.08, -0.78] |
| early | 3.12 | 0.26 | -2.86 [-4.79, -0.94] |
| late | 1.82 | 0.26 | -1.56 [-2.99, -0.14] |
| variables | 99.22 | 100.00 | +0.78 [-0.36, +1.92] |
| long_early | 0.52 | 0.00 | -0.52 [-1.24, +0.20] |
| long_late | 0.78 | 0.52 | -0.26 [-1.15, +0.63] |

## What the supervised state head could read

Each step column requires the state classifier to predict both correct nodes for that hop (%). Divergence is the first hop whose correct node differs between A and B. Terminal is the final requested hop. The last two columns require **both** the indicated readout pair and the final decoded answer pair to be correct. These are joint percentages of all pairs, not conditional rates. Intermediate variable targets describe assignments, not query selections, so are omitted.

| Group | Bank | Step 1 | Step 2 | Step 3 | Divergence | Divergence & answers | Terminal & answers |
|---|---|---:|---:|---:|---:|---:|---:|
| one | mixed | 30.21 | — | — | 30.21 | 4.95 | 4.95 |
| one | separate | 10.68 | — | — | 10.68 | 0.78 | 0.78 |
| early | mixed | 12.76 | 1.82 | — | 12.76 | 0.78 | 0.26 |
| early | separate | 5.47 | 0.78 | — | 5.47 | 0.00 | 0.00 |
| late | mixed | 43.75 | 4.95 | — | 4.95 | 0.26 | 0.26 |
| late | separate | 45.05 | 1.30 | — | 1.30 | 0.00 | 0.00 |
| long_early | mixed | 34.64 | 1.30 | 0.52 | 1.30 | 0.00 | 0.00 |
| long_early | separate | 42.19 | 0.00 | 1.30 | 0.00 | 0.00 | 0.00 |
| long_late | mixed | 39.32 | 9.90 | 2.86 | 2.86 | 0.26 | 0.26 |
| long_late | separate | 42.97 | 7.55 | 1.56 | 1.56 | 0.26 | 0.26 |

On one-hop graphs with mixed slots, the head recovered both destinations at step one in 116/384 cases, but only 19 of those also produced both correct final answers. With separate slots the corresponding counts were 41 and 3. The supervised state head reads the mean working state; the decoder reads answer slots after eight steps. This mismatch cannot identify a causal failure in the decoder, recurrent loop or state representation on its own.

## Changes to facts and queries

Individual is accuracy over A and B; changed means the decoded answers differ. Relevant requires A correct and a correct new answer after swapping requested destinations. Irrelevant requires A correct and its answer still correct after editing unrelated facts. All four also requires B correct. All values are percentages.

| Group | Bank | Individual | Changed | Relevant | Irrelevant | All four | Both by seed (0 / 1 / 2) |
|---|---|---:|---:|---:|---:|---:|---|
| one | mixed | 54.43 | 15.10 | 28.12 | 37.76 | 5.73 | 19.53 / 10.16 / 6.25 |
| one | separate | 53.12 | 8.85 | 19.01 | 36.20 | 2.34 | 7.81 / 13.28 / 1.56 |
| early | mixed | 28.65 | 16.15 | 4.69 | 20.57 | 0.00 | 7.03 / 0.78 / 1.56 |
| early | separate | 26.43 | 5.99 | 6.77 | 22.66 | 0.00 | 0.00 / 0.78 / 0.00 |
| late | mixed | 27.73 | 14.84 | 2.86 | 25.78 | 0.52 | 3.91 / 0.78 / 0.78 |
| late | separate | 26.30 | 2.86 | 2.34 | 27.34 | 0.00 | 0.78 / 0.00 / 0.00 |
| variables | mixed | 99.61 | 99.74 | 99.22 | 99.48 | 98.44 | 99.22 / 99.22 / 99.22 |
| variables | separate | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 / 100.00 / 100.00 |
| long_early | mixed | 21.09 | 11.72 | 3.12 | 16.41 | 0.26 | 0.78 / 0.00 / 0.78 |
| long_early | separate | 20.96 | 3.91 | 3.39 | 15.10 | 0.00 | 0.00 / 0.00 / 0.00 |
| long_late | mixed | 23.83 | 12.24 | 4.17 | 22.66 | 0.52 | 0.00 / 0.78 / 1.56 |
| long_late | separate | 25.26 | 2.86 | 2.34 | 24.48 | 0.26 | 0.78 / 0.78 / 0.00 |

## How big were the models?

Every checkpoint had the same parameter counts. These are module sizes, not estimates of per-example computation. The full file includes unrelated components and is not the size of the reasoning core.

| Component | Parameters |
|---|---:|
| Shared recurrent core | 1,703,426 |
| Auxiliary state classifier | 4,626 |
| English / Spanish encoder, each | 1,163,009 |
| English / Spanish decoder, each | 1,143,852 |
| Reference anchor, including its heads | 102,086 |
| Replacement encoder / decoder | 451,201 / 441,388 |
| Replacement core / auxiliary head | 656,002 / 2,322 |
| Total stored per seed | 7,974,773 |

13B trained 1,708,052 parameters per fit. The structured answer route totals 2,893,614 (46,336 input projection + core + English decoder). One ordinary text route totals 4,010,287. The bilingual text union is 6,317,148. Adding the record projection gives the [historical M1 comparison](https://github.com/AtA-Systems/trashpanda-research/blob/9e4ec2acc24e24c0e6d9a75a0d6a155b5d678755/reports/cognition/comparison/RESULTS.md) counts: 4,056,623 for English and 6,363,484 for both languages, versus 6,312,192 for the causal LM. These totals overlap and should not be added together.

## Scope and cost

Six CPU fits, three original seeds, one shared training stream, 18,432 decoded test answers with no exhaustion. Wall time 1,131.6 seconds, two workers, no paid GPU. All six weights sealed before scoring. The graph distribution and masks differ from 13A. Neither a larger core nor a longer training schedule was tested. A frozen projection originally trained on mixed inputs could favor the mixed arm. These data cannot settle the capacity question or reject other forms of query conditioning.
