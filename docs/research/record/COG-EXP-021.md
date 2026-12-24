# Can a small Wikipedia specialist find useful evidence for a frozen reader?

**COG-EXP-021 · MS7 · Complete**

[COG-RQ-026](Cognition-Questions.md) · [MS7](../milestones/ms07.md) · [Design decision](COG-J-103.md) · [Revised core and training scale](COG-J-104.md)

**Public release:** [MS7 models](https://huggingface.co/trashpanda-ata/ms7-wiki-core) · [MS7 dataset](https://huggingface.co/datasets/trashpanda-ata/ms7-wiki-data) · [Checksums](../../../reports/cognition/COG-EXP-021-hub.json). [Decision 112](COG-J-112.md) supersedes the original distribution limits. The frozen protocol documents the experiment, not current storage policy.

Protocol: [A small core for Wikipedia questions](../../experiments/COG-EXP-021-protocol.md)

Train only the decisions needed for one English tool. Compare with searching the whole question and reading the first result: the index and frozen reader may already do most of the work. Separate controlled snapshot retrieval from live service behavior.

[Calibration evidence](../evidence/COG-EXP-021-evidence.md) · [Throughput report](../../../reports/cognition/COG-EXP-021-report.md) · [Scheduling decision](COG-J-105.md)

The [data pilot](COG-J-106.md) follows the [one-T4 synthetic concurrency calibration](../../experiments/COG-EXP-021-protocol.md#t4-concurrency-calibration). [Preparation](COG-J-107.md) met its size targets. [The first attempt stopped before transfer](COG-J-108.md). [All three offline fits completed after authorized recovery](COG-J-109.md). [Offline comparison lock](COG-J-110.md) · [Observed outcomes](../../../reports/cognition/COG-EXP-021-report.md) · [Decision 111](COG-J-111.md). The offline experiment is complete. No live search was performed.
