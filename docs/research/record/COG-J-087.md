# Journal 087 · Separate frozen features from native answer extraction

[COG-J-087 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

**Decision:** The [pretrained screen](COG-EXP-020S2D.md) supports mDeBERTa as a bilingual frozen-feature candidate and MiniLM as the compact English control. Do not rely on mDeBERTa's native span answers for reference resolution or BNE's default abstention. Compare passage-only reading without supplied marks against direct QA on adjudicated unfamiliar evidence before drawing interface conclusions. No further runs authorized. [Evidence](../evidence/COG-EXP-020S2D-evidence.md).
