# Journal 105 · Size concurrency by completed updates, not GPU activity

[COG-J-105 · Journal](../journal.md) · 2026-12-24 · COG-RQ-026

**Decision:** For [MS7](COG-EXP-021.md) prefer three independent streams at microbatch 32 and effective batch 64 per core for the mixed 256-token workload. Use one or two when five long passages dominate. The [one-T4 calibration](../../../reports/cognition/COG-EXP-021-report.md) shows that fitting many more states does not deliver proportional progress. Recheck the actual data path before fixing the training budget.

The owner accepts training a roughly 5M core from scratch as an alternative to pretrained initialization. Keep both options open; this synthetic timing run did not compare quality. The one-hour authorization applied only to this completed calibration. No further allocation, corpus preparation or task training is authorized here.
