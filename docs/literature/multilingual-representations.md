# Multilingual representations

[Register](README.md) · [16D composition](../experiments/cognition-16d.md)

## MAD-X

[Pfeiffer et al.](https://arxiv.org/abs/2005.00052) · `pfeiffer2020madx`

**Source:** MAD-X combines language and task adapters with a multilingual
pretrained model. The authors report strong transfer on named entities and
causal commonsense tasks and competitive question answering.

**Our reading:** Language-specific modules and reusable task behavior are
a useful comparison for our English and Spanish readers. The shared pretrained
backbone is a crucial difference. Swapping adapters on that backbone does not
show that two independent encoders will agree on a message format or that
one reasoning pass can support both output languages.

**Full-text follow-up, 2026-12-22** ([v3](https://arxiv.org/abs/2005.00052v3),
Fig. 1 and Table 4): the task adapter stays in place while the source-language
adapter is replaced. On XQuAD, transfer from English was comparable to XLM-R,
not a clear QA win. For [MS6](../research/milestones/ms06.md), vary input
language while fixing answer language, then reverse the control. Extracting
a Spanish span and expressing its meaning in English are different tests.
