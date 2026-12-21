# 010 — Diagnose the input representation before expanding the POC

[COG-J-010 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

Recorded 2026-12-14 UTC · Result and recommendation · [COG-RQ-006](Cognition-Questions.md) · [Design](COG-J-009.md) · [Experiment 12 findings](COG-EXP-012.md) · [Predictions](https://github.com/AtA-Systems/trashpanda-research/tree/36f40ade2e3cce645018f0ee6a1bffb4763fd5b3/reports/cognition/interface-fidelity)

The M1 gap might have disappeared once we removed memory and separated wording from depth. It did not. English input lost 57.73 points on graphs and 12.97 on variables relative to structured input. Both paired intervals cleared the threshold for investigating the input boundary. Correct validity masks recovered less than one point on each task, and both decoders read ideal answer slots perfectly.

**What we still cannot distinguish:** the encoder might omit a role, put good information in the wrong slot, or encode the right fact in a form the frozen core cannot use. Structured inputs also supply privileged role assignments. Even structured variable performance degrades with length. Do not call the entire gap an encoder defect.

**Proposed next diagnostic (12B, not an execution commitment):** use fresh worlds and the frozen anchor's existing field readout to compare operand, label, query and position recovery. Measure the readout's own error on reference slots first. Then substitute matched reference slots at controlled positions and measure which changes restore the answer. Include wrong-world substitutions, matched length controls and paths with distractors where a unique sink cannot give away the answer. Keep weights fixed. Do not tune against Experiment 12 test results.

Do not start by retraining mask prediction alone, scaling the core or training a new decoder. Reconsider those choices if an isolated intervention implicates them. Revisit the downstream variable limit separately if it persists with correct fields. Experiment 13 remains the integrated target, not an automatic next run. The question is now which facts survive the interface, not just whether accuracy changes.
