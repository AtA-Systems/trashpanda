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
