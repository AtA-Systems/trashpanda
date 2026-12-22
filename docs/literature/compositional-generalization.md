# Compositional generalization

[Register](README.md) · [18B2 design](../experiments/cognition-18b2.md)

## COGS

[Kim & Linzen](https://arxiv.org/abs/2010.05465) · `kim2020cogs`

**Source:** In [arXiv v1](https://arxiv.org/abs/2010.05465v1), Table 2,
Transformer exact match averaged 96% on the in-distribution test and 35%
on generalization (6 percentage points SD). Across architectures, new
structures scored near zero even when new uses of familiar words sometimes
succeeded (Fig. 2b, §5.2.1).

**Our reading:** Report familiar and unfamiliar wording separately and show
individual starts. [18X](../experiments/cognition-18x.md) changes vocabulary
as well as construction; its unfamiliar split cannot isolate syntax.

**[MS6](../research/milestones/ms06.md) · 2026-12-22:** Hold out names and constructions separately.
If a role error persists with familiar names and matched answer lengths,
unfamiliar spelling alone cannot explain it.

## CFQ

[Keysers et al.](https://arxiv.org/abs/1912.09713) · `keysers2019cfq`

**Source:** [arXiv v2](https://arxiv.org/abs/1912.09713v2), Fig. 2a and
Table 4: the authors varied combinations of derivation rules while keeping
atom divergence at or below 0.02 in their controlled sweep. Transformer
accuracy on CFQ averaged 98.5% on the random split versus 17.9% on maximum
compound divergence splits.

**Our reading:** A new combination of familiar participants differs from a
new word. Our held-edge counts describe concrete exclusions, not a measured
CFQ divergence score. Neither establishes generalization to ordinary prose.

**[MS6](../research/milestones/ms06.md) · 2026-12-22:** Within held-out documents, compare familiar
relations in familiar and novel combinations at similar passage lengths
and entity novelty. A gap confined to new names would weaken the case for
a composition failure.

## HANS

[McCoy, Pavlick & Linzen](https://arxiv.org/abs/1902.01007) · `mccoy2019hans`

**Source:** [arXiv v4](https://arxiv.org/abs/1902.01007v4), Table 15:
MNLI-trained BERT scored 95% on entailed lexical-overlap examples but 16%
on non-entailments. Even after HANS augmentation it scored 0% on entailed
passives when that subcase was withheld (Table 14, experiment 5).

**Our reading:** Compare “Ana gave Ben the cup” with “Ben gave Ana the cup.”
The same words require a different recipient. [18A's paired tests](../experiments/cognition-18-bank.md)
also need stable-answer controls: changing an answer on every reorder is
another shortcut. Passing such pairs does not rule out template memorization.

**[MS6](../research/milestones/ms06.md) · 2026-12-22:** Hold out whole rewrite families. Compare a
role reversal with an active-to-passive rewrite that preserves the answer.
Also remove support but retain the names in a distractor: selecting it
instead of abstaining would expose reliance on overlap.

## Structural parsing

[Petit, Corro & Yvon](https://aclanthology.org/2023.emnlp-main.69/) · `petit2023structural`

**Source:** EMNLP 2023 proceedings, Tables 2–3: on COGS prepositional
modifiers moving from object to subject, joint constraints raised
sentence-level supertag accuracy from 9% to 75% over independent tag
choices. Separately, removing incremental early stopping reduced full
parse exact match from 75% to 51.1% but left both recursion scores at 100%.

**Our reading:** This supports comparing different ways to assemble a graph,
not predicting that any one constraint will help. The [18X](../experiments/cognition-18x.md)
routing comparison does not implement their parser or isolate their changes.

**[MS6](../research/milestones/ms06.md) · 2026-12-22:** Compare independent and constrained role
choices on the same frozen encoder outputs. Score complete bindings as
well as individual roles: more valid assignments without better evidence
selection would not establish a reading benefit.
