# Journal 046 · Keep the selected language encoders and separate the reader failure

[COG-J-046 · Journal](../journal.md) · 2026-12-21 · COG-RQ-019

**Question.** Were the [wording failures](COG-J-045.md) persistent, or did we stop training too early? Earlier work already distinguished [fixed work from convergence](COG-J-016.md) and [selection from equal work](COG-J-037.md). MS5B.2 compared curricula at fixed work, not at demonstrated convergence.

**Evidence.** [MS5B.2B](../../../reports/cognition/ms5b2b.md) reproduced all six C encoders exactly at 5k. Repeating the same training stream with uninterrupted optimizer state lifted mean joint extraction from 94.84% to 99.58% at 50k. Both the 50k and predeclared validation-selected policies passed every gate. All fits met the plateau rule but only two met the separate stability rule. A first plateau can precede renewed improvement, and a high average can hide a family collapse.

**Review.** Validation accuracy tied at 100% for multiple checkpoints in five fits, so the loss tie-break mattered. The Spanish 18001 wording collapse at 40k preceded the 41k–50k stability window. Even with correct fields, the installed system generated both answers correctly on only 158/384 direct reversal pairs and 202/384 independent edits. The retained logs showed no abstentions on 2,304 individual indirect readings. Test supported answers as well as missing evidence; these results do not diagnose core undertraining or capacity.

**Decision.** Retain the selected weights: 18001 EN/ES 46k/43k, 18002 46k/50k, 18003 44k/42k. Bind to `evaluation.metadata.weights` in the [aggregate](../../../reports/cognition/ms5b2b.json), the unchanged tokenizer, whole-passage interface and matching original decoders. Do not mix checkpoints after confirmation. This qualifies extraction and familiar-task retention under the protocol, not arbitrary prose, stable convergence of every fit, or the original learned reader. Keep separate duration, selection, plateau and stability measurements in future comparisons. Budget exhaustion is not a capacity result.

**Next proposal only.** With the selected encoders frozen, establish an independently trained direct-evidence reader on supplied fields, including missing and conflicting evidence. Check supplied versus predicted fields, all four bilingual routes and familiar tasks on new worlds. The current reader still fails indirect abstention despite correct fields. Do not start learned reasoning before a complete reading reference qualifies. No further allocation or training authorized here.
