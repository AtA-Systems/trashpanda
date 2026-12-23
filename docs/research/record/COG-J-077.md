# Journal 077 · Lock a constructed reader diagnostic

[COG-J-077 · Journal](../journal.md) · 2026-12-23 · COG-RQ-025

**Decision:** Supplement the [10M acquisition result](COG-J-076.md) with one CPU-only diagnostic on all six frozen readers and their untrained counterparts. This is not the protocol’s native-speaker assessment. Use only generated teaching examples, no reserved documents, human labels, tuning or writer claims. Do not use the generated patterns for qualification. Preserve them for both later arms.

For each language and task, fit on 64 name pairs and assess 36 disjoint pairs with different names and predicates. Three variants per pair: original, polarity or role/referent reversal, and a stable rewording. Labels are generated, with binary decisions balanced per variant. Agent means the first or second listed person performing an action; negation tests affirmation of an adjective; reference uses a pronoun and assumed name genders. Word order, repeated cues and templates are intentional limitations. Panel SHA-256: `283b84651d354dfd8fb88a4d921aeaf0ef8afe8cef00cda3266e9ffc55b838fe`.

Use [S2 probe settings](../../experiments/COG-EXP-020S2-protocol.md#measurement-and-decisions) on annotated UTF-8 spans. Compare fixed shuffled training labels, span positions, and spelling (byte histograms at the same spans). Primary diagnostic: all three decisions correct per family, macro-averaged over tasks and starts within language. Also report item and original-plus-flip accuracy. Withhold even a preliminary advantage where controls match or beat the trained probe. No inferential claims or change to training gates.
