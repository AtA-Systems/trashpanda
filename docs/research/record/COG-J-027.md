# Journal 027 · Batch size helps; validation still dominates

[COG-J-027 · Journal](../journal.md) · [Research questions](Cognition-Questions.md)

2026-12-16 UTC · Synthetic pilot · COG-MS-002 · COG-RQ-013 · [Follows 026](COG-J-026.md) · [Experiment 14](COG-EXP-014.md) · [#100](https://github.com/AtA-Systems/trashpanda/issues/100) · [Raw evidence and forecast](https://github.com/AtA-Systems/trashpanda-research/blob/3e996a68166b2b11ad634dd02156c0d115485a5a/reports/cognition/e14a/p2.md)

P1 used little memory, but free memory alone does not tell us which batch is fastest. On one T4 we compared 16, 64, 128, 256 and 512. All 67 cases finished in one allocation of about 13 minutes 19 seconds. No real training stream, quality scores or test access.

**Observation:** at fixed rows, projected update time across the proposed sweep and five blocks of both endpoints drops from 29.78 h at 16 to 10.84 h at 64 and 9.70 h at 128. Moving to 256 saves only another ten minutes. Two concurrent fits preserved model and optimizer fingerprints but speedups ranged from 0.93× to 1.18×. All larger validation sizes matched batch 16 on synthetic outputs. Even at batch 512, generating 7,969 projected panels takes an estimated 32.40 h. Random weights often exhausted all eight tokens; learned lengths and throughput may differ.

**Decision:** prioritize a validation batch of 512 with learned-weight parity checks. Review training 64 against the 16 reference before changing schedules. Larger batches reduce optimizer opportunities, and 128 no longer preserves exact complete direction blocks at the original fork. Consider cached LM decoding; verify durable recovery separately. No approval for training, new allocation or change of outcome rules.
