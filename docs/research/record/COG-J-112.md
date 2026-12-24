# Journal 112 · Close MS7 and release the Wikipedia cores and data

[COG-J-112 · Journal](../journal.md) · 24 December 2026 · COG-RQ-026

**Decision:** Close [MS7](../milestones/ms07.md) on the owner's stated goal: a small core can find evidence through Wikipedia on a fixed English snapshot. This does not require it to beat lexical search. Keep [the negative routing result](COG-J-111.md), the limitations of the readers and the untested live path explicit. No subsequent milestone is defined.

The owner confirmed public Hugging Face distribution. There is no private-storage requirement for the project's published experiment repositories. This decision supersedes the earlier MS7 local-only or non-distribution instructions for the released models, training views and assessment data, including the storage language in the frozen protocol and [tutorial plan](COG-J-110.md). It does not alter measurement rules, source licenses or the frozen records. Keep secrets and machine-specific operational files out of releases.

[MS7 models](https://huggingface.co/trashpanda-ata/ms7-wiki-core) · [MS7 dataset](https://huggingface.co/datasets/trashpanda-ata/ms7-wiki-data) · [Release pins and download verification](../reproduce.md#ms7-public-artifacts). The Hub includes the selected inference weights, validation checkpoints, scalar controls, prepared arrays and attributed evaluation excerpts. Verify immutable revisions and digests rather than relying on mutable repository heads.
