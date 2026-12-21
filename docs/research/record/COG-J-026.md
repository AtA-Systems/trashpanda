# Journal 026 · Budget for generated validation answers

[COG-J-026 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-15 UTC · Pilot result · COG-MS-002 · COG-RQ-013 · [Follows 025](COG-J-025.md) · [Experiment 14](COG-EXP-014.md) · [#100](https://github.com/AtA-Systems/trashpanda/issues/100) · [T4 evidence and scenarios](https://github.com/AtA-Systems/trashpanda-research/blob/2510978ce16f9c6667c35f3036c84121ace69354/reports/cognition/e14a/p1.md)

**What ran:** 156 synthetic updates on one Tesla T4. All 24 direction/stage counts matched the CPU traces; six in-memory next-update replays passed. Released after about 66 seconds under a one-hour ceiling. No tuning or scoring, no historical weights. This does not measure quality or durable recovery.

**What changes:** The proposed sweep and five blocks at both endpoints project to 30.27 T4-hours of updates alone. Full validation every 250 steps plus terminal checks would generate over 65 million answers before additional milestones. Validation could rival or exceed update time. The short, fixed-order pilot cannot determine that cost. The largest synthetic checkpoint was 92.1 MiB.

**Next:** cost generated validation and durable checkpoint recovery before freezing a sweep. Require separate compute approval. No evidence yet for an M3 reference or a replacement decision.
