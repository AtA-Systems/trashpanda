# Modular neural architectures

[Register](README.md) · [Modular cognition roadmap](../roadmap/modular-cognition.md)

## Intermediate representations

[Herzig et al.](https://arxiv.org/abs/2104.07478) · `herzig2021intermediate`

**Source:** Changing the intermediate form used by pretrained sequence models
improved semantic parsing on CFQ and template splits of text-to-SQL datasets.

**Our reading:** How we express a target can change the learning problem
even if we preserve its content. [18B](../experiments/cognition-18b.md)
compares encodings of the same identities. A better target representation
for one model does not establish compatibility with a separately trained core.

## Concept learning

[Mao et al.](https://arxiv.org/abs/1904.12584) · `mao2019nscl`

**Source:** The Neuro-Symbolic Concept Learner combines scene perception,
language parsing and program execution, reporting transfer to new visual
compositions and questions.

**Our reading:** Separating perception from execution offers a useful analogy
for diagnosing the reader and reasoning core separately. Our supervised
textual records supply distinctions the visual system must learn. Success
on our records cannot demonstrate acquisition of grounded visual concepts.
