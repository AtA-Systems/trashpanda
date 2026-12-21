# Journal 028 · Reuse inference work, not validation answers

[COG-J-028 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-16 UTC · Progress report · COG-MS-002 · COG-RQ-013 · [Follows 027](COG-J-027.md) · [Experiment 14](COG-EXP-014.md) · [#100](https://github.com/AtA-Systems/trashpanda/issues/100) · [P3 evidence](https://github.com/AtA-Systems/trashpanda-research/blob/4bf92ece2f6d92a5b4b3f375a086291d933cf482/reports/cognition/e14a/p3.md)

P2 identified generated validation as the dominant projected cost. Sharing a modular source pass across destinations sped up synthetic generation 1.76–1.80×. Caching prior LM positions yielded 8.11–8.29× on the same T4. All 81,920 optimized comparisons matched. Holding the earlier workload fixed projects roughly seven hours of generated validation instead of 32.40 h. These are not fitted-model results.

A 96.9 MB checkpoint was published and restored from off-device storage; a fresh process reproduced the fifth optimizer update exactly. This is not evidence that a whole T4 replacement has already occurred. The original deadline applies even after a replacement.

**Next:** the [frozen 14A plan](https://github.com/AtA-Systems/trashpanda-research/blob/a9ecb6433b4872874d6a3a9eb6fb43d312fa7c13/docs/experiments/cognition-e14a-run.md) is in progress. Compare batches 16 and 64 using validation only; run symmetric tuning only if the chosen schedule fits the remaining budget. Do not duplicate active work. Separate review and authorization still required before confirmation.
