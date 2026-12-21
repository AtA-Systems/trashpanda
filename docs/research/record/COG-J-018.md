# Journal 018 · Separate interface integration from wording generalization

[COG-J-018 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-15 UTC · Revised proposal only · COG-MS-002 · COG-RQ-002, 003, 006 · [Follows 017](COG-J-017.md) · [13D design and handoff](COG-EXP-013D.md) · [Discussion #96](https://github.com/AtA-Systems/trashpanda/discussions/96)

The milestone decision is whether independent replacement is worth testing next. We could mistake a training mismatch for a bad interface: 13B2 never trained the field recovery head, and the default language objective compares the wrong layout. Target ordinary banked slots and their validity directly. Keep unseen clause order diagnostic so that a wording failure does not decide familiar-template integration.

Separate ideal answer calibration from actual core output. A decoder that handles every gold answer but fails on structured → fresh exposes a distribution shift. Use language-specific phrases, not identical IDs as proof of bilingual generation. Report consistency across all four interventions, not just individual answers.

The proposed primary endpoint is the declared terminal budget, not a common loss plateau. An incomplete run is not a substitute. This is a design choice before any 13D data, not a change to [13B2](COG-EXP-013B2.md). No implementation or compute decision has been made.
