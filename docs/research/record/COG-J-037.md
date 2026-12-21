# Journal 037 · Width helped at selection; the smaller reader led at equal work

[COG-J-037 · Journal](../journal.md) · 2026-12-21 · COG-RQ-006, COG-RQ-008

**Question.** After [036](COG-J-036.md), would a larger reader help without changing the reasoning core? We used independent graph streams after the [throughput test](COG-EXP-018ZB.md) and integrated replay checks. Scheduling did not give any reader extra updates when another stopped.

**Evidence.** [18Z](COG-EXP-018Z.md) favored Wide at individually selected checkpoints across both languages. Deep's mean gain came entirely from English. With a single equal budget of counted matrix operations, Small reached 32.14%, Wide 23.65%, Deep 28.02%. [Measurements](../evidence/18z.md) · [Findings](../findings.md).

**Decision.** Retain Small as the cost reference and Wide as a larger comparison. Do not promote Deep on its pooled mean or infer a capacity threshold from two sizes. All fits hit the plateau rule; that does not prove optimal training. A repeatable depth advantage across languages at matched resources would reopen this choice. The interrupted CPU readout was completed from the same frozen selection, not a new training attempt.

**Next question.** [038](COG-J-038.md) separates experience with words from experience with constructions. MS4 and the independent human evaluation remain open.
