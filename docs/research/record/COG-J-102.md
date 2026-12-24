# Journal 102 · Close MS6 on interchangeable English readers

[COG-J-102 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

**Decision:** Close [MS6](../milestones/ms06.md) for the practical use case accepted by the project owner in [Decision 100](COG-J-100.md). A developer can replace one independently pretrained whole reader with another by changing a configuration value. The same application returns useful cited answers to unfamiliar English questions about a supplied passage. Developers can choose between the readers using the [paired examples, limitations and costs](../../../reports/cognition/COG-EXP-020S2K-report.md).

**Basis:** [S2K](COG-EXP-020S2K.md) tested MiniLM and DensePhrases on 12 real excerpts. Both gave exact citations on 21 of 24 direct questions, not always the same ones. All 96 responses replayed exactly. MiniLM declined 11 of 12 unsupported questions but also declined one supported question. DensePhrases reused passage states and always returned a quote. A correct source range does not guarantee a correct answer.

**Authorization:** Decision 100 was a proposal. On 24 December the owner separately approved implementation, then approved the 48-question-per-reader evaluation after the fixture review. The [frozen protocol](../../experiments/COG-EXP-020S2K-protocol.md) records the local CPU budget and the [evidence](../evidence/COG-EXP-020S2K-evidence.md) records the run. The owner requested closure conditional on independent agreement; Antigravity agreed for this scope.

**What remains open:** This decision replaces the original four-route prerequisite for closing the milestone; it does not mark that test as passed. The original question, tests, stopped acquisition and unsuccessful interface and verifier studies remain on record. S2K establishes neither bilingual operation nor a separate core over shared hidden states, selection among competing passages, general abstention or generated answers. [MS7](../milestones/ms07.md) is planned, not started. It cannot assume these capabilities or reuse this panel as fresh evidence. No new execution is authorized.
