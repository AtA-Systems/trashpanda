# Journal 080 · Recover S2C after a checkpoint replication failure

[COG-J-080 · Journal](../journal.md) · 2026-12-24 · COG-RQ-025

**Decision:** Resume [S2C](COG-EXP-020S2C.md) from the twelve [verified off-instance states](../evidence/COG-EXP-020S2C-evidence.md). Preserve the original absolute 05:16:40 UTC deadline on 24 December, including downtime. No change to the training data, optimizer, patience, confirmation rule or concurrency. No new six-hour allowance or 100M work.

The [first attempt](../../../reports/cognition/COG-EXP-020S2C-report.md) stopped on a storage exception. Acknowledgement now requires an atomic, synchronized controller checkpoint with verified read-back outside the VM. Preserve best and latest separately. Replicate rolling copies to private Drive independently. Report replication failures, retain verified files and fail closed on controller integrity errors. A remote acknowledgement is distinct from a controller acknowledgement.
