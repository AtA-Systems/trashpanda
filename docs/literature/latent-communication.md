# Latent communication

[Register](README.md) · [18B interface](../experiments/cognition-18b.md) · [18Z protocol](../experiments/cognition-18z.md)

## Latent Audit

[Zeng et al., *Lossless but Meaningless*](https://github.com/zqinglin/latent-audit/tree/e8e4b583c143309e72fe63f4dbde493de0de9772)
· `zengLatentAudit` · encountered 2026-12-21, **after** the 18Z freeze.
Repository review only. The authors list AAAI 2027; this entry cites the
software, not independently verified proceedings.

**Source:** The authors audit LatentMAS, SDE, Cipher and C2C. They distinguish
preserving information from improving what a receiver can do with it. Their
[LCU implementation](https://github.com/zqinglin/latent-audit/blob/e8e4b583c143309e72fe63f4dbde493de0de9772/LCU/lcu.py)
combines changes in accuracy, similarity across messages and attention to
channel positions. The [diagnostics](https://github.com/zqinglin/latent-audit/tree/e8e4b583c143309e72fe63f4dbde493de0de9772/diagnostics)
also include retrieval and matched controls. These notes concern the compact
decision rule, not every probe in the project.

**Our reading:** Three counterexamples limit what the rule can establish.

- Messages (1000, 1, 0) and (1000, 0, 1) have almost identical direction,
  yet the last two coordinates distinguish them perfectly. Mean cosine
  similarity alone cannot tell us what a receiver can decode.
- One low-attention position can carry the decisive fact. High attention
  can repeat information the receiver already has.
- If 20 answers improve and 20 deteriorate, net accuracy is unchanged.
  Record both transitions before calling a channel inert. The code's default
  two-point tolerance and 0.90 similarity threshold are heuristics, not
  uncertainty estimates.

**Retrospective connection:** In 18B, replacing predicted facts or queries
with correct ones asks whether a frozen core can use better inputs. That
differs from removing a channel to measure its marginal contribution.
Our supervised semantic records also differ from passing a model's hidden
states directly. A stronger test of interchangeability asks whether a
different, independently trained receiver still acts correctly when just
one relevant fact changes. This is an interpretation, not a change to 18Z.
