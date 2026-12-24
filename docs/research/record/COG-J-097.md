# Journal 097 · Retain an English phrase extraction reference, not a verifier

[COG-J-097 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

[S2I](COG-EXP-020S2I.md) recovered competing values within an already relevant passage but often ranked unsupported evidence first. See the [report](../../../reports/cognition/COG-EXP-020S2I-report.md).

**Decision:** Keep the matched DensePhrases encoders as a single-passage reference. Do not infer answer support from exact strings, qualify bilingual transfer or treat these encoders as independent partners. Rejection of an unsupported value remains open.
