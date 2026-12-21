# Compositional generalization

[Register](README.md) · [18B2 design](../experiments/cognition-18b2.md)

## COGS

[Kim & Linzen](https://arxiv.org/abs/2010.05465) · `kim2020cogs`

**Source:** Transformers and LSTMs achieved near-perfect in-distribution
semantic interpretation but much lower accuracy on held-out generalizations,
with substantial seed sensitivity.

**Our reading:** Report familiar and unfamiliar wording separately and show
individual starts. [18X](../experiments/cognition-18x.md) changes vocabulary
as well as construction; its unfamiliar split cannot isolate syntax.

## CFQ

[Keysers et al.](https://arxiv.org/abs/1912.09713) · `keysers2019cfq`

**Source:** Distribution-based compositionality assessment controls the
distribution of individual building blocks while varying combinations.
Greater compound divergence correlated with lower accuracy.

**Our reading:** A new combination of familiar participants differs from a
new word. Our held-edge counts describe concrete exclusions, not a measured
CFQ divergence score. Neither establishes generalization to ordinary prose.

## HANS

[McCoy, Pavlick & Linzen](https://arxiv.org/abs/1902.01007) · `mccoy2019hans`

**Source:** Counterexamples to lexical overlap, subsequence and constituent
heuristics exposed errors in inference models trained on MNLI.

**Our reading:** Compare “Ana gave Ben the cup” with “Ben gave Ana the cup.”
The same words require a different recipient. [18A's paired tests](../experiments/cognition-18-bank.md)
also need stable-answer controls: changing an answer on every reorder is
another shortcut. Passing such pairs does not rule out template memorization.

## Structural parsing

[Petit, Corro & Yvon](https://aclanthology.org/2023.emnlp-main.69/) · `petit2023structural`

**Source:** A graph parser combining constrained supertagging, matching and
an early-stopping strategy improved structural generalization on COGS.

**Our reading:** This supports comparing different ways to assemble a graph,
not predicting that any one constraint will help. The [18X](../experiments/cognition-18x.md)
routing comparison does not implement their parser or isolate their changes.
