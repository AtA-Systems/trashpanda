# Journal 069 · Reuse the S2 T4 calibration

[COG-J-069 · Journal](../journal.md) · 2026-12-23 · COG-RQ-025

**Decision:** Use the [recorded T4 rates](../../../reports/cognition/COG-EXP-020S2-report.md) to plan matching reader and writer workloads. Consult the [calibration index](../reproduce.md#before-requesting-another-gpu-benchmark) first. A new experiment ID, seed or longer schedule does not justify another standalone benchmark. Check for drift inside an already authorized run.

The [S2 diagnostic](../evidence/COG-EXP-020S2-evidence.md) passed its synthetic numerical and same-VM restart checks. A fresh process is not a replacement VM. Verify durable storage separately before training. Keep the large semantic annotation panel out of the initial feasibility decision, reserving evaluation sources before acquisition.

[MS6](../milestones/ms06.md) remains in design. No language capability was tested. Corpus acquisition, further compute and artifact release require separate approval.
