# Journal 019 · Independent integration survives a language switch, not a wording change

[COG-J-019 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-15 UTC · Result / decision · COG-MS-002 · COG-RQ-002, 003, 006 · [Follows 018](COG-J-018.md) · [13D](COG-EXP-013D.md) · [M2 issue #97](https://github.com/AtA-Systems/trashpanda/issues/97) · [Frozen protocol](https://github.com/AtA-Systems/trashpanda-research/blob/79619a2e654c1f583ffd21843974a356fcb21bc4/docs/experiments/cognition-d13.md) · [Report and replay](https://github.com/AtA-Systems/trashpanda-research/blob/34f889048337d691efb065b554318e4ac76fcdd6/reports/cognition/d13/README.md) · [Discussion #96](https://github.com/AtA-Systems/trashpanda/discussions/96)

**Expectation.** A decoder could memorize all ideal answers and still fail on the core’s real slots. Alternatively, the learned encoders might not reproduce the two banks or the partners might fail only in composition. We separated these outcomes from unfamiliar wording before training.

**Observation.** On familiar wording the weakest structured → fresh paired result was 99.22%. Late EN → original scored 97.79% versus 97.66% for EN → ES: most of the gap from the 99.48% reference was present before switching the output language. The 1.82-point maximum composed loss passed the five-point margin, although one fit alone lost 5.47 points. This is a result for three fixed systems, not a population estimate for future replacements.

**Limit.** Reordered wording broke the input side even with the original decoder. A correct mask did not imply correct slot content. Template 1 also removed a task noun, so order alone is not identified. Grammar-specific position shortcuts and too little wording diversity remain plausible. Do not infer that more core capacity is needed. One-hop edits are less novel than their base worlds; see the finite-support audit.

**Decision.** Propose 13E on the familiar grammar with genuinely new components and verified unchanged partners. Keep wording transfer separate; distinguish noun removal from position changes before making any broader language claim. Defer 14 until replacement is tested, and retain existing deferrals on depth, scaling, memory and tools. No new run authorized.
