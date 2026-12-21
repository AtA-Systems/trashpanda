# Journal 025 · Preserve lookup bases and report edit exposure

[COG-J-025 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-15 UTC · Offline feasibility amendment · COG-MS-002 · COG-RQ-013 · [Follows 024](COG-J-024.md) · [Experiment 14](COG-EXP-014.md) · [#100](https://github.com/AtA-Systems/trashpanda/issues/100) · [Evidence](https://github.com/AtA-Systems/trashpanda-research/blob/f6ebb95916816578ee21c71880260b0e56c2b1e0/reports/cognition/e14a/README.md)

**Why change the control?** Strict v2 allowed at most 106 lookup quartets. The approved offline v2.1 amendment keeps lookup bases unseen and permits pre-13D training-only overlap on lookup edits. No historical scored, calibration, validation or 13D pool exception. No changes to the branching comparison or target counts.

**Evidence:** all quotas filled in deterministic reservation replay. Zero previously trained bases among 256 candidate test and 128 validation lookup worlds. Previously trained edits occurred in 255 and 127 quartets respectively. Report exposure separately: paired lookup still uses unseen bases, but all-four lookup is a mixed-exposure control. One wholly unseen quartet per split cannot establish performance on unseen edits. Held-out one-hop and branching identities matched v2. No panel scored, no historical model rerun, no GPU allocation.

**Next:** request separate approval for the synthetic 14A-P1 pilot. The feasibility check does not authorize a pilot, tuning or confirmation. No model ranking or milestone change.
