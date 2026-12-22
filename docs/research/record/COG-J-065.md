# Journal 065 · Start conversation with a clarification exchange

[COG-J-065 · Journal](../journal.md) · 2026-12-22 · COG-RQ-019

**Decision:** Move MS5 to natural back-and-forth conversation. Start by asking what the existing interface can carry, not by fitting a fourth core. Park the [lookup qualification proposal](COG-EXP-019EQ1.md) before its capacity audit. The [bilingual handoff](COG-EXP-019EB1.md) remains a bounded diagnostic; its scope has not changed.

**Why clarification?** An assistant that asks a useful question and then understands a short reply must do something a one-shot reader need not do. It must recognize what is missing, express a request for that information, and use the answer in the context of its own previous question. The [interface assessment](../ms5.md#natural-back-and-forth-conversation) separates those requirements. This is a first test of natural conversational behavior, not a definition of conversation or a claim of general dialogue competence.

**Boundary:** With the present declared meanings there is no typed clarification request or pending dialogue state. This is a source-level observation, not a failed model experiment. Do not silently turn a user fragment into a complete query, substitute a template for the frozen decoder, or call a history supplied by the evaluator a learned conversation. A future proposal must distinguish an unchanged-interface test from one that adds state or changes language components. No run, model change, compute or panel assignment follows from this decision.
