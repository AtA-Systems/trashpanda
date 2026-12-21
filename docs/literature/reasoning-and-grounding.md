# Reasoning and grounding

[Register](README.md) · [18-series questions](../experiments/cognition-18.md)

## WiC

[Pilehvar & Camacho-Collados](https://arxiv.org/abs/1808.09121) · `pilehvar2018wic`

**Source:** WiC uses expert-curated pairs of contexts to test whether a
target word has the same meaning in each. The authors identify limitations
in an earlier contextual similarity benchmark.

**Our reading:** A reader should distinguish a wooden bench from a financial
institution when both are called *banco*. Judging whether two senses match
is different from assigning the correct sense to the right participant
and carrying it through to a bilingual answer.

## Scope and binding

[Yang et al.](https://aclanthology.org/2024.emnlp-main.1093/) · `yang2024drt`

**Source:** The AMS parser predicts quantifier scope in nested discourse
representations. The authors report reliable well-formedness and strong
performance on complex sentences.

**Our reading:** “In the study” and “not in the garage” are compatible
claims about a cup. Negating one location must not cancel all positive
evidence. That tests local polarity; it does not establish reasoning over
nested quantifiers. A valid graph can still attach a negation to the wrong fact.
