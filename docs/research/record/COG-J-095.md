# Journal 095 · Keep evidence ranking separate from answer extraction

[COG-J-095 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

[S2H](COG-EXP-020S2H.md) found perfect single-fact ranking for E5-small on this panel. Neither bilingual retrieval system handled consistent assignment changes with identical words. See the [report](../../../reports/cognition/COG-EXP-020S2H-report.md).

**Decision:** Retain E5 as a sentence-ranking reference only. No qualification, scaling or inference that the representations themselves lack relational information. A separate span-retrieval comparison remains untested.
