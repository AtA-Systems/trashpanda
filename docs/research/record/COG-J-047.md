# Journal 047 · Keep the language components fixed for the reader proposal

[COG-J-047 · Journal](../journal.md) · 2026-12-21 · COG-RQ-019

**Question.** Can the [selected language components](COG-J-046.md) support a conflict-aware direct reader without another language refit?

**Evidence.** [MS5C.0](../../../reports/cognition/ms5c-preflight.md) found perfect paired extraction, deterministic lookup and decoding of supplied meanings on the bounded diagnostic. No core was called. This does not establish learned conflict detection. A model might distinguish these pairs using repeated argument positions rather than the meaning of the predicate.

**Decision.** Keep the encoders, decoders, tokenizer and codec fixed. Retire the diagnostic. Preserve the separate unscored validation and confirmation splits. The [reader proposal](../../experiments/cognition-ms5c1.md) must control for shortcuts and distinguish supported answers, missing evidence and conflicts. Do not use protected two-person groups to enlarge the training pool. No training or GPU allocation yet.
