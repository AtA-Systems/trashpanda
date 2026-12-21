# Journal 024 · Lookup runs out of compatible edits

[COG-J-024 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-15 UTC · Offline feasibility result · COG-MS-002 · COG-RQ-013 · [Follows 023](COG-J-023.md) · [Experiment 14](COG-EXP-014.md) · [#100](https://github.com/AtA-Systems/trashpanda/issues/100) · [Research evidence](https://github.com/AtA-Systems/trashpanda-research/blob/e0ce3b400bb8177e86a39aaa5a26bec29e34f04e/reports/cognition/e14a/README.md)

**Decision: return 14A to design review before profiling on a GPU.** The v2 target is 256 test plus 128 validation lookup quartets. The historical exclusions leave 1,888 assignments, apparently more than the 1,152 facts needed. But they cannot be grouped arbitrarily: each base needs both a value swap and an irrelevant replacement allowed by the 13D generator. Exhaustive enumeration gives only 244 eligible triples of facts before conflicts, at most **106 disjoint quartets** after conflicts. Even the test target alone is impossible. A longer sampling run would not fix it.

All other task quotas filled in the diagnostic replay. The CPU synthetic graphs meet the proposed stored-parameter and arithmetic matching tolerances. That does not establish runtime feasibility, learning or a preferred recipe. No scored test, GPU allocation or tuning. No reduction or relaxation adopted.

**Next:** review the lookup control. One option protects all bases but allows historical training-only exposure on edits, reporting overlap separately; another changes the generator and requires fresh comparability checks. Reaudit the chosen design before requesting a synthetic pilot. The branching decision and replacement question remain open.
