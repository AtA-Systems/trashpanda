# How does independent language acquisition scale with natural text?

**COG-EXP-020S2 · MS6 · Open**

[COG-RQ-025](Cognition-Questions.md) · [Real-world language acquisition](../milestones/ms06.md)

Start here. Does a reader trained on fresh prose preserve more meaning than one that sees the same short corpus repeatedly for the same number of updates? Compare English and Spanish separately before choosing an interface. Lower language-model loss alone does not qualify a partner.

Protocol: [HPLT sampling and independent models](../../experiments/COG-EXP-020S2-protocol.md) · [Compute limits](../../experiments/COG-EXP-020S2-protocol.md#acquisition-curve-and-compute-ceiling) · [Publication requirements](../../experiments/COG-EXP-020S2-protocol.md#hugging-face-publication-contract)

Evidence: [Verification](../evidence/COG-EXP-020S2-evidence.md) · [Coverage stop](../../../reports/cognition/COG-EXP-020S2-report.md#preparation-screen) · [Decision](COG-J-070.md) · [Calibration reuse](COG-J-069.md). Both languages missed the usable-prose threshold before training. Neither tier ran during that screen. The [second screen](../../../reports/cognition/COG-EXP-020S2-report.md#full-document-curation-screen) also stopped before training. [Replay](../evidence/COG-EXP-020S2-evidence-amendment-02.md) · [Decision](COG-J-072.md). The protocol records scope at design time.

Data preparation: [Automatic 10M](../evidence/COG-EXP-020S2-evidence-amendment-03.md) · [Luna 10M and automatic 100M](../evidence/COG-EXP-020S2-evidence-amendment-04.md) · [Which files go together](COG-J-074.md). [Exploratory 10M decision and recovery rules](COG-J-075.md).

[10M acquisition](../../../reports/cognition/COG-EXP-020S2-report.md#exploratory-acquisition) · [Verification](../evidence/COG-EXP-020S2-evidence-amendment-05.md) · [Decision](COG-J-076.md). The matched 100M comparison is on hold. [S2C](COG-EXP-020S2C.md) continues only the original 10M data with adaptive rates.

[Constructed reader diagnostic](../../../reports/cognition/COG-EXP-020S2-report.md#constructed-reader-diagnostic) · [Verification](../evidence/COG-EXP-020S2-evidence-amendment-06.md) · [Decision](COG-J-078.md). No consistent gain over initialization on these templates.

## Experiment sequence

| Order | Study | Decision |
| --- | --- | --- |
| 1 | S2 · Corpus learning | Which exposure checkpoints justify alignment? |
| 2 | [S2A · Message formats](COG-EXP-020S2A.md) | Which representations preserve meaning under compression? |
| 3 | [S2B · Mechanisms](COG-EXP-020S2B.md) | Do shared anchors, adaptive length or copying explain the result? |
| 4 | [S3 · Writers](COG-EXP-020S3.md) | Which output partners can express meaning independently? |
| 5 | [S4 · Frozen core](COG-EXP-020S4.md) | Does bilingual grounding work? Does English-only training transfer? |
| 6 | [S4A · Replacement](COG-EXP-020S4A.md) | Can a fresh partner be installed without refitting? |
| 7 | [S5 · Confirmation](COG-EXP-020S5.md) | Which claims survive unseen sources at what cost? |

[S1 · Award records](COG-EXP-020S1.md) is a deferred diagnostic outside this sequence. The hybrid is a candidate, not a prerequisite. S4A is required for a replacement claim, not for the base milestone.
