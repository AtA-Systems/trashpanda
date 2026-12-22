# Reasoning and grounding

[Register](README.md) · [18-series questions](../experiments/cognition-18.md)

## WiC

[Pilehvar & Camacho-Collados](https://arxiv.org/abs/1808.09121) · `pilehvar2018wic`

**Source:** [arXiv v3](https://arxiv.org/abs/1808.09121v3), §2.2 and
Table 3: on the binary same-sense task, a development-tuned cosine distance
threshold on BERT-large reached 65.5% accuracy versus 57.4% for an MLP on
the same embeddings. The 80% human estimate is for the filtered task;
annotators averaged 57% on a sample of discarded pairs.

**Our reading:** A reader should distinguish a wooden bench from a financial
institution when both are called *banco*. Judging whether two senses match
is different from assigning the correct sense to the right participant
and carrying it through to a bilingual answer.

**[MS6](../research/milestones/ms06.md) · 2026-12-22:** Pair a supporting passage with a distractor
using the same word in another sense. If evidence selection stays correct
but the translated answer uses the wrong sense, inspect expression before
attributing the error to passage selection.

## Scope and binding

[Yang et al.](https://aclanthology.org/2024.emnlp-main.1093/) · `yang2024drt`

**Source:** EMNLP 2024 proceedings, Table 3: the gold-only AMS parser
(scpl+d) produced no ill-formed graphs on either PMB split, yet SMATCH++
F1 fell from 88.9 on Test to 50.8 on TestLong. Its coreference procedure
links all marked nodes, which can conflate distinct chains (§5.2).

**Our reading:** “In the study” and “not in the garage” are compatible
claims about a cup. Negating one location must not cancel all positive
evidence. That tests local polarity; it does not establish reasoning over
nested quantifiers. A valid graph can still attach a negation to the wrong fact.

**[MS6](../research/milestones/ms06.md) · 2026-12-22:** Compare one and two reference chains at
matched length. Move a negation between entities and check which answer
loses support. Failure only with competing referents would implicate
binding rather than a general inability to represent negation.
