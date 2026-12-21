# Can a new input interface inherit a frozen system’s skills?

**COG-EXP-015 · MS3 · Retrospective**

[Evidence index](../evidence/15.md) · [Aggregate report](../../../reports/cognition/15.md) · [Findings](../findings.md) · [Journal 033: separate sizing decision](COG-J-033.md)

[MS2](COG-J-032.md) showed that some replacements worked with fixed partners. E15 asked a narrower question: if an interface works with one solver, can another solver use it without further training? English, Spanish and French here label synthetic representations, not natural-language proficiency.

- **Observatory:** alignment did not improve joint source accuracy over ordinary cross-entropy in any matched cell. This comparison did not test French.
- **Recovered French demonstration:** after an interrupted calibration, a separate reconstruction found strong source performance. The French interface answered 252/252 primitive items at each start but achieved 0/1,296 joint two-hop cases at every start. The direct control also failed, so the result does not isolate composition.
- **Mixed evidence:** the follow-up changed the task. Its training record stops before a reported comparison. It contributes neither a success nor a negative result.

Do not infer compatibility from primitive accuracy alone. A comparison that first establishes direct use by the receiving solver would help distinguish interface failure from a composition-specific deficit. Reliable inheritance and retention remain open.

This is a non-replayable historical summary, not a prospective protocol or a qualification of the recovered models.
