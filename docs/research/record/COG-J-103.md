# Journal 103 · Specialize the core, not the tool interface

[COG-J-103 · Journal](../journal.md) · 2026-12-24 · COG-RQ-026

**Design decision:** Propose [a Wikipedia specialist](COG-EXP-021.md) for [MS7](../milestones/ms07.md). A developer who needs one capability on limited hardware should not have to deploy a general tool router. Keep tool calls typed and versioned so a different core can bind other skills. Registration does not confer competence. Compare the cost of the complete application with a simpler alternative that has no learned controller.

Reuse the [MS5 conditional lookup design](COG-J-063.md), not its categorical weights. Reuse [MS6’s English readers](COG-J-102.md) without exposing model-specific scores. Learn how to obtain and select evidence, not how to reproduce Wikipedia facts. With no local source, a cited answer requires retrieval. With a passage already in hand, the core can learn whether another source is needed.

The initial use case is one English short answer, at most one logical search and one reader call. The broader bilingual example remains a possible extension. Repeated calls, arbitrary tool mastery and generation are not prerequisites. Record where each configuration helps, fails and costs more. A local snapshot cannot stand in for a live demonstration.

**Antigravity design review:** Start with full-question lexical search as a serious baseline. The second review identified the cost of manually labelling every training candidate, the risk of tuning on development topics during feasibility work and differing search semantics between SQLite and Wikipedia. Use a retired training-only pilot, audit weak training labels, separate local search and post-search decline decisions, and make learned query shortening conditional. A scorer-only result is not evidence of learned query composition.

This is planning only. No implementation, data collection, compute or live demonstration is authorized here.
