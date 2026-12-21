# Journal 029 · Calibration separated the recipes, but two seeds changed the ordering

[COG-J-029 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-16 UTC · Result and decision · COG-MS-002 · COG-RQ-013, 003, 002, 006 · [Follows 028](COG-J-028.md) · [Experiment 14](COG-EXP-014.md) · [Calibration #100](https://github.com/AtA-Systems/trashpanda/issues/100) · [Next #101](https://github.com/AtA-Systems/trashpanda/issues/101)

**Why compare?** Earlier comparisons mixed tasks and memory access. The five-arm design asks whether training components separately remains competitive at matched resources. Calibration was intended to set recipes and assess feasibility, not pick the M3 reference.

**What ran.** [Frozen 14A plan](https://github.com/AtA-Systems/trashpanda-research/blob/a9ecb6433b4872874d6a3a9eb6fb43d312fa7c13/docs/experiments/cognition-e14a-run.md) · [Report, ledger and reproducible calculations](https://github.com/AtA-Systems/trashpanda-research/blob/25bbcb68b1c1f2c1ac4e9eb04d5a879d67617841/reports/cognition/e14a/calibration.md). Batch 64 cleared the relative quality screen. All 30 trials finished across two sequential T4s in 10h 44m 43s including the screen, P3 and recovery. A checkpoint transport timeout required replaying 1,415 updates from a verified external checkpoint. All six overlapping validation observations matched. No test access or scoring.

**What changed.** Selected S had 98.93% paired and 98.73% all-four branching validation accuracy; M+ had 94.38% and 91.99%. S led on one tuning seed and trailed on the other. J, J0 and M each stayed below 4% paired despite canonical output. Supervision, optimization and the number of post-fork steps differ; this does not isolate gradient connectivity. Do not infer superiority, competitiveness or replacement reliability.

**Decision.** M+ minus S varied by 7.66/10.50 percentage points (sample SD across just two selected seeds). The proposed five-block procedure cannot be assumed precise. The measured-cost forecast with explicit non-fit allowances and reserves is 13.78 h for P+C versus 13.25 h remaining at release, excluding D. No partial comparison. Keep the test sealed. Revisit with a defensible interval rule, an explicit tolerance for inconclusiveness, a locked protocol and a feasible budget. Defer D until fresh C/S parents exist. The full scientific question remains open.
