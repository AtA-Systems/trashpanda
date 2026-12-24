# Journal 100 · Test whole-reader composition separately from accuracy

[COG-J-100 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

**Decision:** Propose [S2K](COG-EXP-020S2K.md) as a use-case demonstration. The owner's question is whether independently trained language components can carry unfamiliar questions, prose and answers. Count each complete pretrained reader as one component. English is sufficient for this demonstration. [MiniLM](COG-EXP-020S2D.md) and [DensePhrases](COG-EXP-020S2I.md) exercise different internals. Use a single application that turns their answers into cited quotes, not two unrelated benchmark scripts.

Following two Antigravity design reviews, judge the configuration-only swap separately from what each reader answers correctly. Declare refusal capability up front. Document limitations so a user can choose a reader for a use case. Do not impose a common accuracy floor, require shared successes, introduce another verifier or treat a valid offset as evidence of understanding.

This proposal does not rewrite [MS6](../milestones/ms06.md), change historical outcomes or claim the broader bilingual or latent-interface tests have passed. No implementation or compute is authorized by the record.
