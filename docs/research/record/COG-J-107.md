# Journal 107 · Separate trusted development examples from weak training labels

[COG-J-107 · Journal](../journal.md) · 2026-12-24 · COG-RQ-026

**Decision:** Retain the [prepared 021 splits](../../../reports/cognition/COG-EXP-021-prepare.json). The offline data path met the question and passage targets. This is a weakly supervised experiment, not a clean 40,000-example benchmark. Select checkpoints on 128 development groups judged unambiguous across all six candidate texts by independent model reviewers before fitting. Retain exclusions and counts. The other 1,800 unreviewed development groups are descriptive only.

Within the previously approved two-hour T4 budget, check sizing, training stability and recovery before continuing to three concurrent fits. No additional allocation or use of the future assessment panel.
