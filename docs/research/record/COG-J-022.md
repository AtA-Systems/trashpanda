# Journal 022 · Match what the models see and what the training costs

[COG-J-022 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-15 UTC · Design proposal · COG-MS-002 · COG-RQ-013, 003 · [Follows 021](COG-J-021.md) · [Experiment 14](COG-EXP-014.md) · [Discussion #99](https://github.com/AtA-Systems/trashpanda/discussions/99)

**What changed?** [M1](COG-MS-001-Comparison.md) showed how different access to memory can change the ranking. [13D](https://github.com/AtA-Systems/trashpanda-research/blob/34f889048337d691efb065b554318e4ac76fcdd6/reports/cognition/d13/README.md) gave us a strong recipe on familiar wording, not a cost-matched baseline. Using its trained core for free against a new text model would repeat the fairness problem. The comparison therefore starts fresh; the separate swap check needs the actual installed systems.

**Prediction.** Independent training may be competitive on this grammar when charged for all stages. Joint adaptation could correct residual interface errors, or weaken a good structured core. At equal compute, an answer-only model may instead benefit from seeing more examples. A high score at equal exposure is not enough to distinguish these possibilities.

**Design choice.** Compare separate and joint recipes from the same structured checkpoint. Add a modular answer-only control so that comparing against a causal LM does not automatically credit the architecture for intermediate labels. Even that control changes routing and recurrence; interpret results as system contrasts. A CPU inventory found a candidate bilingual monolith within 0.14% of stored modular parameters. This says nothing yet about training FLOPs, feasibility or accuracy.

**Decision to review.** Compare matched training compute first, then matched exposure. Report the cost and affected tasks if the ranking changes. Keep the single-component replacement result independent of ranking. Full swap reliability remains in [13E](COG-EXP-013E.md), M3. No training, pilot or test scoring authorized.
