# Modular neural architectures

[Register](README.md) · [Modular cognition roadmap](../roadmap/modular-cognition.md)

## Modular deep learning

[Pfeiffer et al., TMLR 2023, preprint v2](https://arxiv.org/abs/2302.11529v2) · `pfeiffer2023modular` · encountered 2026-12-22

**Source:** The survey separates computation, routing, aggregation and training
(§2.1). Fixed routing already includes selecting language and task components
in unseen combinations. Shared frozen weights can help align independently
trained adapters (p. 18; §7.1.2).

**Our reading:** In [MS5](../research/milestones/ms05.md) the experimenter
chose the operation. A successful installation tests whether the chosen parts
work together, not whether a model can choose between them. Describe what
partners share (weights, labels, reference representations or examples)
before comparing claims of independence.

## Intermediate representations

[Herzig et al.](https://arxiv.org/abs/2104.07478) · `herzig2021intermediate`

**Source:** Changing the intermediate form used by pretrained sequence models
improved semantic parsing on CFQ and template splits of text-to-SQL datasets.

**Our reading:** How we express a target can change the learning problem
even if we preserve its content. [18B](../experiments/cognition-18b.md)
compares encodings of the same identities. A better target representation
for one model does not establish compatibility with a separately trained core.

**Full-text follow-up, 2026-12-22** ([v1](https://arxiv.org/abs/2104.07478v1),
Fig. 1 and Table 6): supplying the gold lossy representation substantially
improves CFQ development accuracy, but the second model also sees the original
utterance. A receiver restricted to the record alone cannot recover a missing
distinction that way. Specify every input to an oracle comparison.

## Concept learning

[Mao et al.](https://arxiv.org/abs/1904.12584) · `mao2019nscl`

**Source:** The Neuro-Symbolic Concept Learner combines scene perception,
language parsing and program execution, reporting transfer to new visual
compositions and questions.

**Our reading:** Separating perception from execution offers a useful analogy
for diagnosing the reader and reasoning core separately. Our supervised
textual records supply distinctions the visual system must learn. Success
on our records cannot demonstrate acquisition of grounded visual concepts.

**Full-text follow-up, 2026-12-22** ([v1](https://arxiv.org/abs/1904.12584v1),
§4.5 and Table 5): caption retrieval reused learned visual concepts but trained
a parser for a new program language. Distinguish reuse of concepts from reuse
of the complete input path when comparing with the [fixed language partners
in MS5](../research/record/COG-J-053.md).
