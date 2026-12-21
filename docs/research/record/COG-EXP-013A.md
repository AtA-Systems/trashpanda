# Experiment 13A · Does changing the training questions change how the core answers?

**COG-EXP-013A · MS2 · Reported** · [Experiments](../experiments.md) · [Reproduce](../reproduce.md) · [Archived evidence](../../../historical/reports/cognition/query-training/)

COG-EXP-013A · COG-MS-002 · [Issue #91](https://github.com/AtA-Systems/trashpanda/issues/91) · [Motivation](COG-J-011.md) · [Decision](COG-J-012.md) · [Discussion #86](https://github.com/AtA-Systems/trashpanda/discussions/86)

[Frozen protocol](https://github.com/AtA-Systems/trashpanda-research/blob/5e51ed8dc096ced412bf6e5cb7c768f185526ae6/docs/experiments/cognition-query-training.md) · [Plan](https://github.com/AtA-Systems/trashpanda-research/blob/5e51ed8dc096ced412bf6e5cb7c768f185526ae6/reports/cognition/query-training/plan.json) · [Evidence and replay](https://github.com/AtA-Systems/trashpanda-research/tree/13c862bf9490402fa004fc6fb973fbd44be62d69/reports/cognition/query-training) · [Full results](https://github.com/AtA-Systems/trashpanda-research/blob/13c862bf9490402fa004fc6fb973fbd44be62d69/reports/cognition/query-training/summary.json)

**More examples of variable lookup were enough for almost perfect performance. Contrasting questions helped on two-hop graphs but did not produce reliable path following.** The same core architecture, trained on both tasks at once, showed both behaviors.

## What we changed

We kept the original three M1 checkpoints as baselines. From identical copies of each, we continued training the core and its state supervision head, keeping the structured input projection and English output decoder frozen. No text encoder, retrieval, tools or adaptive stopping. Each continuation saw 3,200 fresh worlds with 6,400 presentations in 400 updates. The original core objective includes intermediate state supervision. Only the second question for each world differed:

* **Repeat:** present the same randomly chosen question twice.
* **Paired:** ask a second question requiring a different answer from the same facts.

Example: from A, red leads to B and blue to C. From B and C, the same green label leads to different destinations. The requests are red–green and blue–green. Neither the only endpoint nor the last label alone can solve both. The shifted case inserts a shared initial hop. Variable worlds have three distinct assignments and query two different keys. The shifted case adds another irrelevant assignment. These are simple lookups, not copying or overwriting.

## Results

Primary metric: **both answers correct (%)** on the same test world. Each row uses 256 disjoint worlds evaluated at each of the three original seeds. Paired differences are averaged across checkpoints within a world before computing the descriptive 95% normal intervals. The first two rows are primary; the other two test transfer. No multiplicity correction.

| Task | Frozen | Repeat | Paired | Paired − repeat (pp, 95% CI) |
|---|---:|---:|---:|---:|
| Graph | 3.12 | 2.99 | 8.85 | +5.86 [+3.34, +8.38] |
| Variables | 34.77 | 99.35 | 100.00 | +0.65 [+0.08, +1.22] |
| Extra graph hop | 3.52 | 0.91 | 3.65 | +2.73 [+1.22, +4.25] |
| Extra variable | 32.55 | 100.00 | 100.00 | +0.00 [+0.00, +0.00] |

Individual questions, changes and seed breakdown (%, descriptive):

| Task | Condition | Individual correct | Answer changed | Both correct by original seed (0 / 1 / 2) |
|---|---|---:|---:|---|
| Graph | frozen | 49.41 | 7.29 | 4.30 / 2.73 / 2.34 |
| Graph | repeat | 46.94 | 8.07 | 3.91 / 2.73 / 2.34 |
| Graph | paired | 52.21 | 13.67 | 6.64 / 14.06 / 5.86 |
| Variables | frozen | 62.70 | 52.73 | 42.97 / 24.22 / 37.11 |
| Variables | repeat | 99.67 | 100.00 | 99.22 / 98.83 / 100.00 |
| Variables | paired | 100.00 | 100.00 | 100.00 / 100.00 / 100.00 |
| Extra graph hop | frozen | 50.00 | 5.73 | 4.69 / 3.52 / 2.34 |
| Extra graph hop | repeat | 39.97 | 7.94 | 1.95 / 0.39 / 0.39 |
| Extra graph hop | paired | 47.27 | 12.50 | 5.86 / 3.91 / 1.17 |
| Extra variable | frozen | 58.72 | 60.29 | 42.97 / 20.70 / 33.98 |
| Extra variable | repeat | 100.00 | 100.00 | 100.00 / 100.00 / 100.00 |
| Extra variable | paired | 100.00 | 100.00 | 100.00 / 100.00 / 100.00 |

## What the controls tell us

* **Graph:** paired training solved 68/768 graph–checkpoint pairs versus 23 for repeat and 24 for frozen. It improved over frozen by 5.73 points [3.17, 8.29]. Yet it still returned the same valid destination for both requests in 662/768 cases (post-hoc count). Such an answer earns 50% per question and zero for the pair. All three seeds improved over repeat but remained poor.
* **One more hop:** paired beat repeat, but only solved 28 pairs versus 27 for frozen. The paired-minus-frozen difference was +0.13 points [−1.83, +2.09]. The repeat control itself deteriorated. No clear transfer over the original model.
* **Variables:** paired solved all 768 pairs, repeat 763 and frozen 267. Most of the improvement therefore did not require contrasting questions on each world. Both trained arms also solved all 768 shifted pairs. A zero-width interval on an observed tie at ceiling is not evidence of universal equivalence.

## Scope and cost

Six fits, 1,708,052 trainable parameters each, fixed eight-step execution, all fits sealed before testing. All 18,432 decoded answers completed. The study took 1,136 seconds on local CPU with two concurrent workers and no paid accelerator. The inputs, training summaries, prediction files and replay are linked above. No selected deployment weights.

The repeat control has fewer distinct supervised examples. This study does not compare paired against shuffled presentation of the same distinct questions. Intervals condition on these checkpoints and one training stream. The graph shift moves the distinguishing label as well as extending the path. Failure does not identify the specific internal shortcut. No claim about language transfer, retention on old tasks, unrestricted reasoning or a fundamental limit of this architecture. The tasks differ from [12B](COG-EXP-012B.md); use the within-study baseline.
