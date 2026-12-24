# Journal 104 · Give the Wikipedia core enough text and examples to learn from

[COG-J-104 · Journal](../journal.md) · 2026-12-24 · COG-RQ-026

**Proposed revision:** Keep the [dedicated tool and frozen readers](COG-J-103.md). Replace the first draft’s small scalar-only scorer as the primary candidate with a [roughly five-million-parameter text and action model](../../experiments/COG-EXP-021-protocol.md#what-learns). Retain the scalar model as a cheap control. The aim is to learn whether a passage supports the requested relation, not just count matching words.

After the owner questioned both scale assumptions, Antigravity proposed a roughly 4.15M model from scratch and 40,000–50,000 training questions. In follow-up it preferred initializing from a compact pretrained passage ranker. Compare the unchanged ranker too: a capable existing model plus simple thresholds may be all a developer needs. Neither the training yield nor speed is measured. Count the cost of matching text separately from running the final reader.

Target 40,000 distinct training questions, not 40,000 repeated views. Use the disposable pilot to estimate filtering losses, negative-label noise and resource needs. The [MS5 tool core](../evidence/COG-EXP-019EW3-evidence.md) used repeated categorical transitions; its update count is not a prescription for this task. Prefer GPU fitting if sizing supports it, while keeping CPU deployment the test.

[Study 021](COG-EXP-021.md) remains proposed. No dataset acquisition, implementation, hardware allocation or training is authorized by this revision.
